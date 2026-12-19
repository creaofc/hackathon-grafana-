import math
import re
from typing import Any, Dict, List, Optional

_SENTENCE_MODEL: Any = None
_SENTENCE_MODEL_TRIED = False


def _get_sentence_model() -> Any:
    """Lazily load sentence-transformers if installed; return None otherwise."""
    global _SENTENCE_MODEL, _SENTENCE_MODEL_TRIED
    if _SENTENCE_MODEL_TRIED:
        return _SENTENCE_MODEL
    _SENTENCE_MODEL_TRIED = True
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        _SENTENCE_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        _SENTENCE_MODEL = None
    return _SENTENCE_MODEL


def _token_jaccard_grounding(answer_text: str, retrieved_text: str) -> float:
    """Fast zero-download token-overlap Jaccard similarity for grounding."""
    if not answer_text.strip() or not retrieved_text.strip():
        return 0.0
    ans_tokens = set(re.findall(r"[a-z0-9]{2,}", answer_text.lower()))
    ret_tokens = set(re.findall(r"[a-z0-9]{2,}", retrieved_text.lower()))
    if not ans_tokens or not ret_tokens:
        return 0.0
    union = ans_tokens | ret_tokens
    return len(ans_tokens & ret_tokens) / len(union) if union else 0.0


def _compute_grounding_ratio(answer_text: str, retrieved_text: str) -> float:
    if not answer_text.strip() or not retrieved_text.strip():
        return 0.0

    model = _get_sentence_model()
    if model is not None:
        try:
            embs = model.encode([answer_text, retrieved_text], convert_to_numpy=True)
            v1, v2 = embs[0], embs[1]
            denom = (math.sqrt(float((v1 * v1).sum())) * math.sqrt(float((v2 * v2).sum()))) or 1.0
            cos = float((v1 * v2).sum()) / denom
            return max(0.0, min(1.0, cos))
        except Exception:
            pass

    return max(0.0, min(1.0, _token_jaccard_grounding(answer_text, retrieved_text)))


def compute_trust_score(
    similarity: float,
    is_latest: bool,
    answer_text: str,
    retrieved_text: str,
    loop_repeats: int,
    pii_found: bool,
    budget_pct: float,
    doc_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute the 0-100 Live Answer Trust Score with explainable breakdown."""
    clamped_sim = max(0.0, min(1.0, float(similarity)))
    grounded_ratio = _compute_grounding_ratio(answer_text, retrieved_text)

    similarity_pts = round(25.0 * clamped_sim, 2)
    freshness_pts = 25.0 if is_latest else 0.0
    grounding_pts = round(20.0 * grounded_ratio, 2)
    loops_pts = float(max(0, 10 - 5 * max(0, int(loop_repeats))))
    pii_pts = 0.0 if pii_found else 10.0

    ratio = max(0.0, float(budget_pct))
    if ratio < 0.8:
        budget_pts = 10.0
    elif ratio < 1.0:
        budget_pts = 5.0
    else:
        budget_pts = 0.0

    raw_total = (
        similarity_pts
        + freshness_pts
        + grounding_pts
        + loops_pts
        + pii_pts
        + budget_pts
    )
    score = int(round(max(0.0, min(100.0, raw_total))))

    reasons: List[str] = []
    if not is_latest:
        ver = doc_version or "refund-policy-2024"
        reasons.append(f"Outdated policy document ({ver})")
    if clamped_sim < 0.5:
        reasons.append(f"Low retrieval similarity ({clamped_sim:.2f})")
    if grounded_ratio < 0.4:
        reasons.append(f"Weak answer grounding ({grounded_ratio:.2f})")
    if loop_repeats > 0:
        reasons.append(f"Tool loop/retry count ({loop_repeats})")
    if pii_found:
        reasons.append("PII detected and redacted in prompt")
    if ratio >= 1.0:
        reasons.append("Session budget exhausted (>=100%)")
    elif ratio >= 0.8:
        reasons.append("High session budget pressure (>=80%)")

    if score >= 80:
        band = "green"
        label = "Trusted"
    elif score >= 50:
        band = "amber"
        label = "Review"
    else:
        band = "red"
        label = "Low trust, route to human"

    return {
        "score": score,
        "band": band,
        "label": label,
        "reasons": reasons,
        "breakdown": {
            "similarity": similarity_pts,
            "freshness": freshness_pts,
            "grounding": grounding_pts,
            "loops": loops_pts,
            "pii": pii_pts,
            "budget": budget_pts,
        },
    }
