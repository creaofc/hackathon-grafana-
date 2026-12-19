import hashlib
import math
import os
import re
from typing import Any, Dict, List

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings

COLLECTION_NAME = "aether_policies"

POLICY_DOCUMENTS = [
    {
        "id": "refund-policy-2024",
        "text": (
            "Customers are eligible for a full refund within 30 days of purchase "
            "with original receipt."
        ),
        "metadata": {
            "version": "refund-policy-2024",
            "status": "expired",
            "effective_date": "2024-01-01",
        },
    },
    {
        "id": "refund-policy-2026",
        "text": (
            "Customers are eligible for a full refund within 14 days of purchase "
            "via UPI or original payment method."
        ),
        "metadata": {
            "version": "refund-policy-2026",
            "status": "active",
            "effective_date": "2026-01-01",
        },
    },
]


class DeterministicHashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Lightweight offline embedding function avoiding heavy model downloads."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        embeddings: Embeddings = []
        for text in input:
            vec = [0.0] * self.dim
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            if not tokens:
                vec[0] = 1.0
                embeddings.append(vec)
                continue

            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % self.dim
                sign = 1.0 if (digest[2] & 1) == 0 else -1.0
                vec[idx] += sign

            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            embeddings.append([v / norm for v in vec])
        return embeddings

    @staticmethod
    def name() -> str:
        return "deterministic_hash_ef"

    def get_config(self) -> Dict[str, Any]:
        return {"dim": self.dim}


_CLIENT: chromadb.ClientAPI | None = None
_EMBEDDING_FN = DeterministicHashEmbeddingFunction()


def get_chroma_client() -> chromadb.ClientAPI:
    """Return a PersistentClient under DATA_DIR/chroma (or ephemeral fallback)."""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT

    data_dir = os.getenv("DATA_DIR", "/data")
    chroma_path = os.path.join(data_dir, "chroma")
    try:
        os.makedirs(chroma_path, exist_ok=True)
        _CLIENT = chromadb.PersistentClient(path=chroma_path)
    except Exception:
        _CLIENT = chromadb.Client()
    return _CLIENT


def get_policy_collection():
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=_EMBEDDING_FN,
        metadata={"hnsw:space": "cosine"},
    )


def seed_docs() -> int:
    """Idempotently seed the two deterministic refund policy documents."""
    collection = get_policy_collection()
    collection.upsert(
        ids=[doc["id"] for doc in POLICY_DOCUMENTS],
        documents=[doc["text"] for doc in POLICY_DOCUMENTS],
        metadatas=[doc["metadata"] for doc in POLICY_DOCUMENTS],
    )
    return collection.count()


def retrieve_policy(query: str, prefer_stale: bool = False) -> Dict[str, Any]:
    """Retrieve the matching policy document, optionally preferring stale 2024 doc."""
    collection = get_policy_collection()
    if collection.count() == 0:
        seed_docs()

    results = collection.query(
        query_texts=[query],
        n_results=2,
        include=["documents", "metadatas", "distances"],
    )

    ids: List[str] = results.get("ids", [[]])[0]
    docs: List[str] = results.get("documents", [[]])[0]
    metadatas: List[Dict[str, Any]] = results.get("metadatas", [[]])[0]
    distances: List[float] = results.get("distances", [[]])[0]

    candidates: List[Dict[str, Any]] = []
    for doc_id, text, meta, dist in zip(ids, docs, metadatas, distances):
        base_sim = max(0.0, min(1.0, 1.0 - (float(dist) / 2.0)))
        status = str(meta.get("status", "unknown"))
        version = str(meta.get("version", doc_id))

        # Apply deterministic preference for demoing stale-doc drift vs active policy
        if prefer_stale and version == "refund-policy-2024":
            adjusted_sim = min(0.99, max(base_sim + 0.25, 0.92))
        elif not prefer_stale and status == "active":
            adjusted_sim = min(0.99, max(base_sim + 0.25, 0.92))
        else:
            adjusted_sim = round(base_sim, 4)

        candidates.append(
            {
                "id": doc_id,
                "version": version,
                "status": status,
                "effective_date": str(meta.get("effective_date", "")),
                "text": text,
                "similarity": round(adjusted_sim, 4),
            }
        )

    if not candidates:
        fallback = POLICY_DOCUMENTS[0 if prefer_stale else 1]
        return {
            "id": fallback["id"],
            "version": fallback["metadata"]["version"],
            "status": fallback["metadata"]["status"],
            "effective_date": fallback["metadata"]["effective_date"],
            "text": fallback["text"],
            "similarity": 0.92,
        }

    candidates.sort(key=lambda c: c["similarity"], reverse=True)
    return candidates[0]


if __name__ == "__main__":
    count = seed_docs()
    print(f"Seeded {count} documents into '{COLLECTION_NAME}'.")
