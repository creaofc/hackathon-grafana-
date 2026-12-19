import glob
import json
import logging
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional

from opentelemetry import trace

from guardrails import redact_pii_text
from seed_docs import POLICY_DOCUMENTS, retrieve_policy
from telemetry import (
    AETHER_COST_INR,
    AETHER_DOC_ID,
    AETHER_DOC_SIMILARITY,
    AETHER_DOC_STATUS,
    AETHER_DOC_VERSION,
    AETHER_REPLAY_OF,
    AETHER_STALE_POLICY,
    AETHER_TRUST_BAND,
    AETHER_TRUST_SCORE,
    OP_CHAT,
    OP_EXECUTE_TOOL,
    OP_INVOKE_AGENT,
    OP_RETRIEVAL,
    aether_regression_fail_total,
    aether_replay_pass_total,
    calculate_cost_inr,
    get_current_trace_id,
    set_gen_ai_span_attributes,
)
from trust_score import compute_trust_score

logger = logging.getLogger("aether-ai.replay")


def get_data_dir() -> str:
    return os.getenv("DATA_DIR", "/data")


def get_db_path() -> str:
    return os.path.join(get_data_dir(), "aether.db")


def get_regression_dir() -> str:
    return os.path.join(get_data_dir(), "regression")


def _connect() -> sqlite3.Connection:
    db_path = get_db_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize SQLite snapshot & replay tables and regression directory."""
    os.makedirs(get_regression_dir(), exist_ok=True)
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS incident_snapshots (
                trace_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                redacted_input TEXT NOT NULL,
                retrieved_doc_id TEXT,
                retrieved_doc_version TEXT,
                retrieved_doc_status TEXT,
                tool_name TEXT,
                tool_args_json TEXT,
                recorded_tool_output_json TEXT,
                model TEXT NOT NULL,
                tokens_total INTEGER NOT NULL,
                cost_inr REAL NOT NULL,
                latency_ms REAL NOT NULL,
                trust_score INTEGER NOT NULL,
                trust_band TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS replay_results (
                replay_trace_id TEXT PRIMARY KEY,
                original_trace_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                overrides_json TEXT NOT NULL,
                tokens_total INTEGER NOT NULL,
                cost_inr REAL NOT NULL,
                latency_ms REAL NOT NULL,
                trust_score INTEGER NOT NULL,
                trust_band TEXT NOT NULL,
                status TEXT NOT NULL,
                passed INTEGER NOT NULL
            )
            """
        )
        conn.commit()


def save_snapshot(
    *,
    trace_id: str,
    conversation_id: str,
    raw_input: str,
    retrieved_doc: Optional[Dict[str, Any]],
    tool_name: Optional[str],
    tool_args: Optional[Dict[str, Any]],
    recorded_tool_output: Optional[Dict[str, Any]],
    model: str,
    tokens_total: int,
    cost_inr: float,
    latency_ms: float,
    trust_score: int,
    trust_band: str,
    status: str,
    reason: str,
) -> None:
    """Persist a PII-redacted incident snapshot to SQLite."""
    if not trace_id:
        return
    init_db()
    redacted_input, _ = redact_pii_text(raw_input or "")
    redacted_reason, _ = redact_pii_text(reason or "")
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    doc = retrieved_doc or {}
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO incident_snapshots (
                trace_id, created_at, conversation_id, redacted_input,
                retrieved_doc_id, retrieved_doc_version, retrieved_doc_status,
                tool_name, tool_args_json, recorded_tool_output_json,
                model, tokens_total, cost_inr, latency_ms,
                trust_score, trust_band, status, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace_id,
                created_at,
                conversation_id,
                redacted_input,
                doc.get("id", ""),
                doc.get("version", ""),
                doc.get("status", ""),
                tool_name or "",
                json.dumps(tool_args or {}, sort_keys=True),
                json.dumps(recorded_tool_output, sort_keys=True)
                if recorded_tool_output is not None
                else "",
                model,
                int(tokens_total),
                float(cost_inr),
                float(latency_ms),
                int(trust_score),
                trust_band,
                status,
                redacted_reason,
            ),
        )
        conn.commit()


def get_snapshot(trace_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM incident_snapshots WHERE trace_id = ?", (trace_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def get_latest_replay(original_trace_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT * FROM replay_results
            WHERE original_trace_id = ?
            ORDER BY created_at DESC, rowid DESC
            LIMIT 1
            """,
            (original_trace_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def _estimate_tokens(text: str) -> int:
    return max(1, int(round(len(text.split()) * 1.35)))


def _resolve_doc_for_replay(
    query: str, target_version: Optional[str]
) -> Dict[str, Any]:
    if target_version:
        for doc in POLICY_DOCUMENTS:
            if (
                doc["id"] == target_version
                or doc["metadata"]["version"] == target_version
            ):
                return {
                    "id": doc["id"],
                    "version": doc["metadata"]["version"],
                    "status": doc["metadata"]["status"],
                    "effective_date": doc["metadata"]["effective_date"],
                    "text": doc["text"],
                    "similarity": 0.92,
                }
    return retrieve_policy(query, prefer_stale=False)


def run_replay(
    trace_id: str,
    overrides: Optional[Dict[str, Any]] = None,
    tracer: Optional[trace.Tracer] = None,
) -> Optional[Dict[str, Any]]:
    """Deterministically replay a stored incident snapshot with optional overrides."""
    snapshot = get_snapshot(trace_id)
    if snapshot is None:
        return None

    start_time = time.perf_counter()
    ov = overrides or {}
    target_version = ov.get("doc_version")
    target_model = str(ov.get("model") or snapshot["model"] or "aether-primary-mock")
    max_repeats = int(ov.get("max_repeats", 2))

    active_tracer = tracer or trace.get_tracer("aether-ai")
    replay_trace_id = ""

    with active_tracer.start_as_current_span(
        f"{OP_INVOKE_AGENT} aether-replay"
    ) as replay_span:
        replay_trace_id = get_current_trace_id()
        set_gen_ai_span_attributes(
            replay_span,
            operation_name=OP_INVOKE_AGENT,
            provider_name="aether-replay",
            conversation_id=snapshot["conversation_id"],
            model=target_model,
            extra={AETHER_REPLAY_OF: trace_id},
        )

        # 1. Deterministic Retrieval
        with active_tracer.start_as_current_span(
            f"{OP_RETRIEVAL} chromadb"
        ) as ret_span:
            retrieved = _resolve_doc_for_replay(
                snapshot["redacted_input"], target_version
            )
            is_stale = (
                retrieved["status"] == "expired"
                or retrieved["version"] == "refund-policy-2024"
            )
            set_gen_ai_span_attributes(
                ret_span,
                operation_name=OP_RETRIEVAL,
                provider_name="chromadb",
                conversation_id=snapshot["conversation_id"],
                extra={
                    AETHER_DOC_ID: retrieved["id"],
                    AETHER_DOC_VERSION: retrieved["version"],
                    AETHER_DOC_STATUS: retrieved["status"],
                    AETHER_DOC_SIMILARITY: retrieved["similarity"],
                    AETHER_STALE_POLICY: is_stale,
                    AETHER_REPLAY_OF: trace_id,
                },
            )

        # 2. Deterministic Tool Replay using recorded tool output
        recorded_tool_output: Optional[Dict[str, Any]] = None
        if snapshot.get("recorded_tool_output_json"):
            try:
                recorded_tool_output = json.loads(snapshot["recorded_tool_output_json"])
            except Exception:
                recorded_tool_output = None

        tool_name = snapshot.get("tool_name") or ""
        loop_repeats = 0
        if tool_name:
            with active_tracer.start_as_current_span(
                f"{OP_EXECUTE_TOOL} {tool_name}"
            ) as tool_span:
                # Replaying with max_repeats cap prevents runaway retry loops
                loop_repeats = 1 if max_repeats >= 1 else 0
                set_gen_ai_span_attributes(
                    tool_span,
                    operation_name=OP_EXECUTE_TOOL,
                    provider_name="aether-replay-tools",
                    conversation_id=snapshot["conversation_id"],
                    extra={
                        "gen_ai.tool.name": tool_name,
                        AETHER_REPLAY_OF: trace_id,
                    },
                )

        # 3. Deterministic Answer + Cost + Trust Score
        with active_tracer.start_as_current_span(
            f"{OP_CHAT} {target_model}"
        ) as chat_span:
            tool_note = ""
            if recorded_tool_output is not None:
                tool_note = (
                    f" (Recorded tool {tool_name} status: "
                    f"{recorded_tool_output.get('status', 'ok')})"
                )
            answer = (
                f"According to policy {retrieved['version']} ({retrieved['status']}): "
                f"{retrieved['text']}{tool_note}"
            )
            input_tokens = _estimate_tokens(
                snapshot["redacted_input"] + " " + retrieved["text"]
            )
            output_tokens = _estimate_tokens(answer)
            tokens_total = input_tokens + output_tokens
            cost_inr = calculate_cost_inr(target_model, input_tokens, output_tokens)

            set_gen_ai_span_attributes(
                chat_span,
                operation_name=OP_CHAT,
                provider_name="aether-replay",
                conversation_id=snapshot["conversation_id"],
                model=target_model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                extra={
                    AETHER_COST_INR: cost_inr,
                    AETHER_DOC_VERSION: retrieved["version"],
                    AETHER_REPLAY_OF: trace_id,
                },
            )

        trust = compute_trust_score(
            similarity=retrieved["similarity"],
            is_latest=not is_stale,
            answer_text=answer,
            retrieved_text=retrieved["text"],
            loop_repeats=loop_repeats,
            pii_found=False,
            budget_pct=0.1,
            doc_version=retrieved["version"],
        )
        passed = (not is_stale) and (trust["score"] >= 80)
        replay_status = "PASS" if passed else "FAIL"

        replay_span.set_attribute(AETHER_TRUST_SCORE, trust["score"])
        replay_span.set_attribute(AETHER_TRUST_BAND, trust["band"])
        replay_span.set_attribute(AETHER_STALE_POLICY, is_stale)

    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    if passed:
        aether_replay_pass_total.inc()

    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO replay_results (
                replay_trace_id, original_trace_id, created_at, overrides_json,
                tokens_total, cost_inr, latency_ms, trust_score, trust_band,
                status, passed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                replay_trace_id or f"replay-{int(time.time() * 1000)}",
                trace_id,
                created_at,
                json.dumps(ov, sort_keys=True),
                tokens_total,
                cost_inr,
                latency_ms,
                trust["score"],
                trust["band"],
                replay_status,
                1 if passed else 0,
            ),
        )
        conn.commit()

    return {
        "original": {
            "trace_id": snapshot["trace_id"],
            "model": snapshot["model"],
            "doc_version": snapshot["retrieved_doc_version"],
            "tokens": snapshot["tokens_total"],
            "cost_inr": snapshot["cost_inr"],
            "latency_ms": snapshot["latency_ms"],
            "trust": snapshot["trust_score"],
            "trust_band": snapshot["trust_band"],
            "status": snapshot["status"],
        },
        "replay": {
            "trace_id": replay_trace_id,
            "model": target_model,
            "doc_version": retrieved["version"],
            "tokens": tokens_total,
            "cost_inr": cost_inr,
            "latency_ms": latency_ms,
            "trust": trust["score"],
            "trust_band": trust["band"],
            "status": replay_status,
            "answer": answer,
        },
        "replay_trace_id": replay_trace_id,
        "passed": passed,
    }


def promote_to_test(trace_id: str) -> Optional[Dict[str, Any]]:
    """Export an incident snapshot as a deterministic regression JSON test case."""
    snapshot = get_snapshot(trace_id)
    if snapshot is None:
        return None

    reg_dir = get_regression_dir()
    os.makedirs(reg_dir, exist_ok=True)
    file_path = os.path.join(reg_dir, f"{trace_id}.json")

    tool_args = {}
    if snapshot.get("tool_args_json"):
        try:
            tool_args = json.loads(snapshot["tool_args_json"])
        except Exception:
            tool_args = {}

    recorded_outputs: List[Any] = []
    if snapshot.get("recorded_tool_output_json"):
        try:
            recorded_outputs = [json.loads(snapshot["recorded_tool_output_json"])]
        except Exception:
            recorded_outputs = []

    expect = {
        "must_retrieve_version": "refund-policy-2026",
        "min_trust_score": 80,
        "max_tool_repeats": 2,
    }

    payload = {
        "trace_id": trace_id,
        "input": snapshot["redacted_input"],
        "tool_name": snapshot.get("tool_name") or None,
        "tool_args": tool_args,
        "recorded_tool_outputs": recorded_outputs,
        "failing_condition": snapshot.get("reason") or "trust_below_threshold",
        "expect": expect,
    }

    with open(file_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return {
        "status": "promoted",
        "trace_id": trace_id,
        "file_path": file_path,
        "expect": expect,
    }


def evaluate_regression_case(case_data: Dict[str, Any]) -> Dict[str, Any]:
    """Run one regression JSON case deterministically against current agent logic."""
    query = str(case_data.get("input", "What is the refund policy?"))
    expect = case_data.get("expect", {})
    must_version = expect.get("must_retrieve_version", "refund-policy-2026")
    min_trust = int(expect.get("min_trust_score", 80))
    max_repeats = int(expect.get("max_tool_repeats", 2))

    retrieved = retrieve_policy(query, prefer_stale=False)
    is_stale = (
        retrieved["status"] == "expired"
        or retrieved["version"] == "refund-policy-2024"
    )
    answer = (
        f"According to policy {retrieved['version']} ({retrieved['status']}): "
        f"{retrieved['text']}"
    )
    recorded_outputs = case_data.get("recorded_tool_outputs") or []
    tool_repeats = min(len(recorded_outputs), 1) if case_data.get("tool_name") else 0

    trust = compute_trust_score(
        similarity=retrieved["similarity"],
        is_latest=not is_stale,
        answer_text=answer,
        retrieved_text=retrieved["text"],
        loop_repeats=tool_repeats,
        pii_found=False,
        budget_pct=0.1,
        doc_version=retrieved["version"],
    )

    version_ok = retrieved["version"] == must_version
    trust_ok = trust["score"] >= min_trust
    repeats_ok = tool_repeats <= max_repeats
    passed = version_ok and trust_ok and repeats_ok

    return {
        "trace_id": case_data.get("trace_id", ""),
        "passed": passed,
        "retrieved_version": retrieved["version"],
        "expected_version": must_version,
        "trust_score": trust["score"],
        "min_trust_score": min_trust,
        "tool_repeats": tool_repeats,
        "max_tool_repeats": max_repeats,
    }


def run_regression_suite(increment_metrics: bool = True) -> Dict[str, Any]:
    """Run all /data/regression/*.json test cases and return summary."""
    reg_dir = get_regression_dir()
    os.makedirs(reg_dir, exist_ok=True)
    case_files = sorted(glob.glob(os.path.join(reg_dir, "*.json")))

    results: List[Dict[str, Any]] = []
    passed_count = 0
    failed_count = 0

    for path in case_files:
        with open(path, "r", encoding="utf-8") as fh:
            case_data = json.load(fh)
        res = evaluate_regression_case(case_data)
        res["file"] = os.path.basename(path)
        results.append(res)
        if res["passed"]:
            passed_count += 1
        else:
            failed_count += 1
            if increment_metrics:
                aether_regression_fail_total.inc()

    return {
        "total": len(results),
        "passed": passed_count,
        "failed": failed_count,
        "cases": results,
    }
