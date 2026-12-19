import json
import logging
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union

from opentelemetry import trace

from telemetry import (
    INCIDENT_LOG,
    aether_budget_events_total,
    aether_loops_blocked_total,
    aether_stale_policy_total,
    record_incident,
)

logger = logging.getLogger("aether-ai.guardrails")

# Per-conversation in-memory state
_TOOL_CALL_COUNTS: Dict[str, Dict[Tuple[str, str], int]] = defaultdict(
    lambda: defaultdict(int)
)
_SESSION_USAGE: Dict[str, Dict[str, float]] = defaultdict(
    lambda: {"cost_inr": 0.0, "tokens": 0.0}
)

# Indian PII patterns matching Alloy redaction processor
_PAN_RE = re.compile(r"[A-Z]{5}[0-9]{4}[A-Z]{1}")
_AADHAAR_RE = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
_UPI_RE = re.compile(r"[a-zA-Z0-9.\-_]{2,}@[a-zA-Z]{2,}")


def redact_pii_text(text: str) -> Tuple[str, List[str]]:
    """Redact Indian PAN, Aadhaar, and UPI patterns before storing or reporting."""
    detected: List[str] = []
    redacted = text

    if _PAN_RE.search(redacted):
        detected.append("PAN")
        redacted = _PAN_RE.sub("[REDACTED_PAN]", redacted)
    if _AADHAAR_RE.search(redacted):
        detected.append("AADHAAR")
        redacted = _AADHAAR_RE.sub("[REDACTED_AADHAAR]", redacted)
    if _UPI_RE.search(redacted):
        detected.append("UPI")
        redacted = _UPI_RE.sub("[REDACTED_UPI]", redacted)

    return redacted, detected


def check_pii(
    text: str,
    *,
    trace_id: str = "",
    conversation_id: str = "",
    model: str = "",
) -> Dict[str, Any]:
    """Detect and redact Indian PII, recording an incident entry if found."""
    redacted_text, pii_types = redact_pii_text(text)
    if pii_types:
        record_incident(
            trace_id=trace_id,
            guardrail="pii_redaction",
            conversation_id=conversation_id,
            model=model,
            details={"pii_types": pii_types, "redacted_preview": redacted_text[:160]},
        )
    return {
        "pii_detected": bool(pii_types),
        "pii_types": pii_types,
        "redacted_text": redacted_text,
    }


def check_loop(
    conversation_id: str,
    tool_name: str,
    tool_args: Optional[Dict[str, Any]] = None,
    *,
    trace_id: str = "",
    model: str = "",
) -> Dict[str, Any]:
    """Allow 1st and 2nd identical tool calls; block on the 3rd duplicate call."""
    args_sig = json.dumps(tool_args or {}, sort_keys=True)
    sig = (tool_name, args_sig)
    _TOOL_CALL_COUNTS[conversation_id][sig] += 1
    repeats = _TOOL_CALL_COUNTS[conversation_id][sig]

    blocked = repeats >= 3
    if blocked:
        aether_loops_blocked_total.labels(
            tool_name=tool_name, conversation_id=conversation_id
        ).inc()
        span = trace.get_current_span()
        if span is not None and span.is_recording():
            span.set_attribute("aether.loop_blocked", True)
        record_incident(
            trace_id=trace_id,
            guardrail="loop_blocked",
            conversation_id=conversation_id,
            model=model,
            details={"tool_name": tool_name, "repeats": repeats},
        )
        logger.warning(
            "loop_blocked conversation_id=%s tool=%s repeats=%d",
            conversation_id,
            tool_name,
            repeats,
        )

    return {
        "blocked": blocked,
        "repeats": repeats,
        "tool_name": tool_name,
    }


def _get_budget_limits(
    max_budget_inr: Optional[float], max_tokens: Optional[int]
) -> Tuple[float, int]:
    budget_limit = (
        float(max_budget_inr)
        if max_budget_inr is not None
        else float(os.getenv("SESSION_MAX_BUDGET_INR", "0.20"))
    )
    token_limit = (
        int(max_tokens)
        if max_tokens is not None
        else int(os.getenv("SESSION_MAX_TOKENS", "500"))
    )
    return max(budget_limit, 0.0001), max(token_limit, 1)


def check_budget(
    conversation_id: str,
    max_budget_inr: Optional[float] = None,
    max_tokens: Optional[int] = None,
    *,
    trace_id: str = "",
    model: str = "",
) -> Dict[str, Any]:
    """Check session INR and token budget (80% warning, 100% hard stop)."""
    budget_limit, token_limit = _get_budget_limits(max_budget_inr, max_tokens)
    usage = _SESSION_USAGE[conversation_id]
    used_cost = float(usage["cost_inr"])
    used_tokens = int(usage["tokens"])

    cost_pct = (used_cost / budget_limit) * 100.0
    token_pct = (used_tokens / token_limit) * 100.0
    budget_pct = round(max(cost_pct, token_pct), 2)

    system_note: Optional[str] = None
    if budget_pct >= 100.0:
        action = "hard_stop"
        aether_budget_events_total.labels(level="hard_stop_100").inc()
        record_incident(
            trace_id=trace_id,
            guardrail="budget_exceeded",
            conversation_id=conversation_id,
            model=model,
            details={
                "budget_pct": budget_pct,
                "used_cost_inr": round(used_cost, 6),
                "max_budget_inr": budget_limit,
                "used_tokens": used_tokens,
                "max_tokens": token_limit,
            },
        )
        logger.warning(
            "budget_hard_stop conversation_id=%s budget_pct=%.2f used_tokens=%d used_cost_inr=%.6f",
            conversation_id,
            budget_pct,
            used_tokens,
            used_cost,
        )
    elif budget_pct >= 80.0:
        action = "warn"
        aether_budget_events_total.labels(level="warning_80").inc()
        system_note = "Session budget is >=80% consumed. Wrap up concisely now."
        logger.warning(
            "budget_warning_80 conversation_id=%s budget_pct=%.2f",
            conversation_id,
            budget_pct,
        )
    else:
        action = "ok"

    return {
        "budget_pct": budget_pct,
        "action": action,
        "used_cost_inr": round(used_cost, 6),
        "max_budget_inr": budget_limit,
        "used_tokens": used_tokens,
        "max_tokens": token_limit,
        "system_note": system_note,
    }


def record_session_usage(
    conversation_id: str,
    tokens: int,
    cost_inr: float,
    max_budget_inr: Optional[float] = None,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Update cumulative session token & INR usage and return updated percentages."""
    usage = _SESSION_USAGE[conversation_id]
    usage["tokens"] += max(int(tokens), 0)
    usage["cost_inr"] += max(float(cost_inr), 0.0)

    budget_limit, token_limit = _get_budget_limits(max_budget_inr, max_tokens)
    used_cost = float(usage["cost_inr"])
    used_tokens = int(usage["tokens"])
    budget_pct = round(
        max((used_cost / budget_limit) * 100.0, (used_tokens / token_limit) * 100.0), 2
    )
    action = "hard_stop" if budget_pct >= 100.0 else ("warn" if budget_pct >= 80.0 else "ok")
    return {
        "budget_pct": budget_pct,
        "action": action,
        "used_cost_inr": round(used_cost, 6),
        "used_tokens": used_tokens,
    }


def check_stale_policy(
    retrieved_doc: Dict[str, Any],
    *,
    trace_id: str = "",
    conversation_id: str = "",
    model: str = "",
) -> Dict[str, Any]:
    """Flag expired or stale policy documents and emit evaluation telemetry."""
    version = str(retrieved_doc.get("version", ""))
    status = str(retrieved_doc.get("status", ""))
    stale = status == "expired" or version == "refund-policy-2024"

    if stale:
        aether_stale_policy_total.labels(doc_version=version or "unknown").inc()
        span = trace.get_current_span()
        if span is not None and span.is_recording():
            span.set_attribute("aether.stale_policy", True)
            span.add_event(
                "gen_ai.evaluation.result",
                attributes={
                    "value": "fail",
                    "reason": "stale_policy_detected",
                    "aether.doc.version": version,
                    "aether.doc.status": status,
                },
            )
        logger.warning(
            "gen_ai.evaluation.result value=fail reason=stale_policy_detected "
            "doc_version=%s doc_status=%s",
            version,
            status,
        )
        record_incident(
            trace_id=trace_id,
            guardrail="stale_policy",
            conversation_id=conversation_id,
            model=model,
            doc_version=version,
            details={"doc_status": status, "reason": "stale_policy_detected"},
        )

    return {
        "stale": stale,
        "doc_version": version,
        "doc_status": status,
    }


def build_incident_report(
    trace_id: str, format: str = "json"
) -> Optional[Union[Dict[str, Any], str]]:
    """Build a PII-redacted compliance incident report (DPDP_72H / CERT_IN_6H)."""
    entry = INCIDENT_LOG.get(trace_id)
    if entry is None:
        return None

    # Defensive redaction pass on serialized details
    raw_details = json.dumps(entry.get("details", {}), sort_keys=True)
    redacted_details_str, _ = redact_pii_text(raw_details)
    safe_details = json.loads(redacted_details_str)

    report = {
        "trace_id": entry["trace_id"],
        "timestamp": entry["timestamp"],
        "conversation_id": entry.get("conversation_id", ""),
        "triggered_guardrails": list(entry.get("guardrails", [])),
        "affected_model": entry.get("affected_model", ""),
        "retrieved_doc_version": entry.get("retrieved_doc_version", ""),
        "reporting_workflows": ["DPDP_72H", "CERT_IN_6H"],
        "pii_redacted": True,
        "details": safe_details,
    }

    if format.lower() in ("md", "markdown"):
        guardrails_md = (
            ", ".join(f"`{g}`" for g in report["triggered_guardrails"])
            or "None"
        )
        workflows_md = ", ".join(f"`{w}`" for w in report["reporting_workflows"])
        return (
            f"# AETHER AI Compliance Incident Brief\n\n"
            f"- **Trace ID:** `{report['trace_id']}`\n"
            f"- **Timestamp (UTC):** `{report['timestamp']}`\n"
            f"- **Conversation ID:** `{report['conversation_id'] or 'N/A'}`\n"
            f"- **Affected Model:** `{report['affected_model'] or 'N/A'}`\n"
            f"- **Retrieved Doc Version:** `{report['retrieved_doc_version'] or 'N/A'}`\n"
            f"- **Triggered Guardrails:** {guardrails_md}\n"
            f"- **Reporting Workflows:** {workflows_md}\n"
            f"- **PII Redacted:** `true`\n\n"
            f"## Redacted Details\n\n"
            f"```json\n{json.dumps(safe_details, indent=2)}\n```\n"
        )

    return report
