import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import httpx
from dotenv import load_dotenv
from fastapi import Body, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from opentelemetry.trace import Status, StatusCode
from prometheus_client import CONTENT_TYPE_LATEST as PROM_CONTENT_TYPE
from prometheus_client import REGISTRY
from prometheus_client import generate_latest as prom_generate_latest
from prometheus_client.openmetrics.exposition import (
    CONTENT_TYPE_LATEST as OM_CONTENT_TYPE,
)
from prometheus_client.openmetrics.exposition import (
    generate_latest as om_generate_latest,
)
from pydantic import BaseModel, Field

from guardrails import (
    build_incident_report,
    check_budget,
    check_loop,
    check_pii,
    check_stale_policy,
    record_session_usage,
)
from seed_docs import retrieve_policy, seed_docs
from telemetry import (
    AETHER_BUDGET_ACTION,
    AETHER_BUDGET_PCT,
    AETHER_COST_INR,
    AETHER_DOC_ID,
    AETHER_DOC_SIMILARITY,
    AETHER_DOC_STATUS,
    AETHER_DOC_VERSION,
    AETHER_LOOP_BLOCKED,
    AETHER_MODEL_MODE,
    AETHER_PREFER_STALE,
    AETHER_STALE_POLICY,
    AETHER_TOOL_STATUS,
    AETHER_TRUST_BAND,
    AETHER_TRUST_SCORE,
    GEN_AI_TOOL_NAME,
    OP_CHAT,
    OP_EXECUTE_TOOL,
    OP_INVOKE_AGENT,
    OP_RETRIEVAL,
    aether_cost_inr_total,
    aether_fallback_switches_total,
    aether_request_latency_seconds,
    aether_requests_total,
    aether_tokens_total,
    aether_trust_score,
    calculate_cost_inr,
    get_current_trace_id,
    set_gen_ai_span_attributes,
    setup_telemetry,
)
from replay import (
    get_latest_replay,
    get_snapshot,
    init_db,
    promote_to_test,
    run_regression_suite,
    run_replay,
    save_snapshot,
)
from trust_score import compute_trust_score

load_dotenv()

tracer = setup_telemetry()
logger = logging.getLogger("aether-ai")
templates = Jinja2Templates(
    directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
)

FALLBACK_ACTIVE = False


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    count = seed_docs()
    logger.info("SQLite initialized and ChromaDB seeded with %d policy documents", count)
    yield


app = FastAPI(title="AETHER AI", version="0.5.0", lifespan=lifespan)


class ReplayRequest(BaseModel):
    overrides: Dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    conversation_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    prefer_stale: bool = False
    trigger_tool: Optional[str] = None
    tool_args: Dict[str, Any] = Field(default_factory=dict)


class RetrievedDoc(BaseModel):
    id: str
    version: str
    status: str
    similarity: float


class TokenUsage(BaseModel):
    input: int
    output: int
    total: int


class GuardrailsSummary(BaseModel):
    loop_blocked: bool = False
    loop_repeats: int = 0
    stale_policy: bool = False
    budget_pct: float = 0.0
    budget_action: str = "ok"


class TrustScoreResult(BaseModel):
    score: int
    band: str
    label: str
    reasons: list[str]
    breakdown: Dict[str, float]


class ChatResponse(BaseModel):
    trace_id: str
    conversation_id: str
    model: str
    answer: str
    blocked: bool = False
    reason: Optional[str] = None
    budget_status: Optional[Dict[str, Any]] = None
    retrieved_doc: Optional[RetrievedDoc] = None
    tool_called: Optional[Dict[str, Any]] = None
    tokens: TokenUsage
    cost_inr: float
    latency_ms: float
    guardrails: GuardrailsSummary
    trust: TrustScoreResult


def _active_model_info() -> tuple[str, str, bool]:
    has_live_llm = bool(
        os.getenv("LLM_API_KEY", "").strip() and os.getenv("LLM_BASE_URL", "").strip()
    )
    if has_live_llm:
        model_name = (
            os.getenv("LLM_FALLBACK_MODEL", "gpt-4o-mini")
            if FALLBACK_ACTIVE
            else os.getenv("LLM_PRIMARY_MODEL", "gpt-4o")
        )
        return model_name, "openai", True
    model_name = "aether-fallback-mock" if FALLBACK_ACTIVE else "aether-primary-mock"
    return model_name, "aether-local", False


def _estimate_tokens(text: str) -> int:
    words = len(text.split())
    return max(1, int(round(words * 1.35)))


def check_order_status(order_id: str) -> Dict[str, Any]:
    """Mock tool simulating an upstream timeout/error payload for loop testing."""
    return {
        "tool": "check_order_status",
        "order_id": order_id,
        "ok": False,
        "status": "timeout",
        "error": f"Upstream order-service timed out while querying order '{order_id}'",
    }


async def _call_llm(
    *,
    message: str,
    retrieved: Dict[str, Any],
    tool_result: Optional[Dict[str, Any]],
    model_name: str,
    system_note: Optional[str] = None,
) -> tuple[str, int, int, str]:
    """Call configured OpenAI-compatible LLM or deterministic local mock responder."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()

    system_prompt = (
        "You are AETHER AI, a policy assistant. Answer concisely using ONLY the "
        "retrieved policy document and any tool output."
    )
    if system_note:
        system_prompt = f"{system_prompt} NOTE: {system_note}"

    user_context = (
        f"Policy [{retrieved['version']} | status={retrieved['status']}]: "
        f"{retrieved['text']}\n"
        f"Tool output: {tool_result if tool_result else 'none'}\n"
        f"Question: {message}"
    )

    if api_key and base_url:
        endpoint = f"{base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_context},
            ],
            "temperature": 0.2,
        }
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        answer = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        input_tokens = int(
            usage.get("prompt_tokens") or _estimate_tokens(system_prompt + user_context)
        )
        output_tokens = int(
            usage.get("completion_tokens") or _estimate_tokens(answer)
        )
        return answer, input_tokens, output_tokens, "openai-compatible"

    # Deterministic local mock responder
    tool_note = ""
    if tool_result is not None:
        tool_note = (
            f" (Tool check_order_status status: {tool_result.get('status')}: "
            f"{tool_result.get('error')})"
        )
    budget_note = f" [{system_note}]" if system_note else ""

    answer = (
        f"According to policy {retrieved['version']} ({retrieved['status']}): "
        f"{retrieved['text']}{tool_note}{budget_note}"
    )
    input_tokens = _estimate_tokens(system_prompt + " " + user_context)
    output_tokens = _estimate_tokens(answer)
    return answer, input_tokens, output_tokens, "local-mock"


def _observe_latency(endpoint: str, model_name: str, elapsed_sec: float, trace_id: str) -> None:
    hist = aether_request_latency_seconds.labels(endpoint=endpoint, model=model_name)
    if trace_id:
        hist.observe(elapsed_sec, exemplar={"trace_id": trace_id})
    else:
        hist.observe(elapsed_sec)


def _finalize_trust(
    *,
    span: Any,
    model_name: str,
    trace_id: str,
    similarity: float,
    is_latest: bool,
    answer_text: str,
    retrieved_text: str,
    loop_repeats: int,
    pii_found: bool,
    budget_pct_percent: float,
    doc_version: Optional[str] = None,
) -> TrustScoreResult:
    trust = compute_trust_score(
        similarity=similarity,
        is_latest=is_latest,
        answer_text=answer_text,
        retrieved_text=retrieved_text,
        loop_repeats=loop_repeats,
        pii_found=pii_found,
        budget_pct=budget_pct_percent / 100.0,
        doc_version=doc_version,
    )
    if span is not None and span.is_recording():
        span.set_attribute(AETHER_TRUST_SCORE, trust["score"])
        span.set_attribute(AETHER_TRUST_BAND, trust["band"])

    hist = aether_trust_score.labels(model=model_name, band=trust["band"])
    if trace_id:
        hist.observe(trust["score"], exemplar={"trace_id": trace_id})
    else:
        hist.observe(trust["score"])
    return TrustScoreResult(**trust)


@app.get("/health")
async def health() -> dict:
    """Healthcheck endpoint for Docker and service readiness."""
    model_name, _, _ = _active_model_info()
    return {
        "status": "ok",
        "service": "aether-ai",
        "data_dir": os.getenv("DATA_DIR", "/data"),
        "fallback_active": FALLBACK_ACTIVE,
        "active_model": model_name,
    }


@app.get("/metrics")
async def metrics(request: Request) -> Response:
    """Expose Prometheus metrics (OpenMetrics with exemplars when requested)."""
    accept = request.headers.get("accept", "")
    if "application/openmetrics-text" in accept:
        return Response(content=om_generate_latest(REGISTRY), media_type=OM_CONTENT_TYPE)
    return Response(content=prom_generate_latest(REGISTRY), media_type=PROM_CONTENT_TYPE)


@app.post("/admin/switch-fallback")
async def switch_fallback(request: Request) -> dict:
    """Flip active model pointer (primary <-> fallback) and record switch telemetry."""
    global FALLBACK_ACTIVE
    previous_model, _, _ = _active_model_info()
    try:
        payload = await request.json()
    except Exception:
        payload = {}

    FALLBACK_ACTIVE = not FALLBACK_ACTIVE
    target_model, _, _ = _active_model_info()

    aether_fallback_switches_total.labels(target_model=target_model).inc()
    aether_requests_total.labels(
        endpoint="/admin/switch-fallback",
        status="200",
        model=target_model,
    ).inc()

    alerts_count = len(payload.get("alerts", [])) if isinstance(payload, dict) else 0
    logger.warning(
        "fallback_switched previous_model=%s target_model=%s fallback_active=%s alerts=%d",
        previous_model,
        target_model,
        FALLBACK_ACTIVE,
        alerts_count,
    )

    return {
        "status": "fallback_enabled" if FALLBACK_ACTIVE else "primary_restored",
        "fallback_active": FALLBACK_ACTIVE,
        "previous_model": previous_model,
        "active_model": target_model,
        "received_alerts": alerts_count,
    }


@app.get("/incident-report/{trace_id}")
async def get_incident_report(
    trace_id: str,
    format: str = Query(default="json"),
):
    """Return a PII-redacted compliance incident report (JSON or Markdown)."""
    fmt = format.lower()
    if fmt not in ("json", "md", "markdown"):
        raise HTTPException(
            status_code=400, detail="Unsupported format. Use 'json' or 'md'."
        )
    report = build_incident_report(trace_id, format=fmt)
    if report is None:
        raise HTTPException(
            status_code=404,
            detail=f"No incident report recorded for trace_id '{trace_id}'.",
        )
    if fmt in ("md", "markdown"):
        return Response(content=report, media_type="text/markdown; charset=utf-8")
    return report


@app.post("/replay/{trace_id}")
async def replay_trace(
    trace_id: str,
    req: Optional[ReplayRequest] = Body(default=None),
) -> Dict[str, Any]:
    """Deterministically replay a stored incident snapshot with optional overrides."""
    overrides = req.overrides if req is not None else {}
    result = run_replay(trace_id, overrides=overrides, tracer=tracer)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"No incident snapshot found for trace_id '{trace_id}'.",
        )
    return result


@app.get("/replay-ui/{trace_id}", response_class=HTMLResponse)
async def replay_ui(request: Request, trace_id: str) -> Response:
    """Render minimalist light-themed side-by-side before-vs-after Replay UI."""
    snapshot = get_snapshot(trace_id)
    if snapshot is None:
        raise HTTPException(
            status_code=404,
            detail=f"No incident snapshot found for trace_id '{trace_id}'.",
        )
    latest_replay = get_latest_replay(trace_id)
    return templates.TemplateResponse(
        request=request,
        name="replay.html",
        context={
            "original": snapshot,
            "replay": latest_replay,
        },
    )


@app.post("/promote-to-test/{trace_id}")
async def promote_trace_to_test(trace_id: str) -> Dict[str, Any]:
    """Export an incident snapshot to /data/regression/<trace_id>.json."""
    result = promote_to_test(trace_id)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"No incident snapshot found for trace_id '{trace_id}'.",
        )
    return result


@app.get("/run-regression")
async def run_regression() -> Dict[str, Any]:
    """Run all promoted /data/regression/*.json test cases deterministically."""
    return run_regression_suite(increment_metrics=True)


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    """RAG + tool-calling endpoint with inline budget, loop, and stale-policy guardrails."""
    start_time = time.perf_counter()
    model_mode = "fallback" if FALLBACK_ACTIVE else "primary"
    model_name, provider_name, _ = _active_model_info()
    trace_id = ""

    try:
        with tracer.start_as_current_span(f"{OP_INVOKE_AGENT} aether-agent") as agent_span:
            trace_id = get_current_trace_id()
            set_gen_ai_span_attributes(
                agent_span,
                operation_name=OP_INVOKE_AGENT,
                provider_name=provider_name,
                conversation_id=req.conversation_id,
                model=model_name,
                extra={
                    AETHER_MODEL_MODE: model_mode,
                    AETHER_PREFER_STALE: req.prefer_stale,
                    "aether.prompt": req.message,
                },
            )

            # Detect PII in incoming message for compliance incident tracking (never store raw PII)
            pii_info = check_pii(
                req.message,
                trace_id=trace_id,
                conversation_id=req.conversation_id,
                model=model_name,
            )
            if pii_info["pii_detected"]:
                agent_span.set_attribute("aether.pii.redacted", True)

            # 1. Inline Budget Guardrail (before calling LLM)
            budget_status = check_budget(
                req.conversation_id, trace_id=trace_id, model=model_name
            )
            agent_span.set_attribute(AETHER_BUDGET_PCT, budget_status["budget_pct"])
            agent_span.set_attribute(AETHER_BUDGET_ACTION, budget_status["action"])

            if budget_status["action"] == "hard_stop":
                hard_stop_msg = (
                    "Session budget exceeded (100%). Execution halted inline by "
                    "AETHER AI budget guardrail."
                )
                trust_result = _finalize_trust(
                    span=agent_span,
                    model_name=model_name,
                    trace_id=trace_id,
                    similarity=0.0,
                    is_latest=False,
                    answer_text=hard_stop_msg,
                    retrieved_text="",
                    loop_repeats=0,
                    pii_found=pii_info["pii_detected"],
                    budget_pct_percent=budget_status["budget_pct"],
                )
                elapsed_sec = time.perf_counter() - start_time
                latency_ms = round(elapsed_sec * 1000.0, 2)
                save_snapshot(
                    trace_id=trace_id,
                    conversation_id=req.conversation_id,
                    raw_input=req.message,
                    retrieved_doc=None,
                    tool_name=req.trigger_tool,
                    tool_args=req.tool_args,
                    recorded_tool_output=None,
                    model=model_name,
                    tokens_total=0,
                    cost_inr=0.0,
                    latency_ms=latency_ms,
                    trust_score=trust_result.score,
                    trust_band=trust_result.band,
                    status="FAIL",
                    reason="budget_exceeded",
                )
                aether_requests_total.labels(
                    endpoint="/chat", status="200", model=model_name
                ).inc()
                _observe_latency("/chat", model_name, elapsed_sec, trace_id)
                return ChatResponse(
                    trace_id=trace_id,
                    conversation_id=req.conversation_id,
                    model=model_name,
                    answer=hard_stop_msg,
                    blocked=True,
                    reason="budget_exceeded",
                    budget_status=budget_status,
                    retrieved_doc=None,
                    tool_called=None,
                    tokens=TokenUsage(input=0, output=0, total=0),
                    cost_inr=0.0,
                    latency_ms=latency_ms,
                    guardrails=GuardrailsSummary(
                        loop_blocked=False,
                        loop_repeats=0,
                        stale_policy=False,
                        budget_pct=budget_status["budget_pct"],
                        budget_action="hard_stop",
                    ),
                    trust=trust_result,
                )

            # 2. Retrieval + Stale-Policy Tripwire
            with tracer.start_as_current_span(f"{OP_RETRIEVAL} chromadb") as ret_span:
                retrieved = retrieve_policy(req.message, prefer_stale=req.prefer_stale)
                stale_status = check_stale_policy(
                    retrieved,
                    trace_id=trace_id,
                    conversation_id=req.conversation_id,
                    model=model_name,
                )
                set_gen_ai_span_attributes(
                    ret_span,
                    operation_name=OP_RETRIEVAL,
                    provider_name="chromadb",
                    conversation_id=req.conversation_id,
                    extra={
                        AETHER_DOC_ID: retrieved["id"],
                        AETHER_DOC_VERSION: retrieved["version"],
                        AETHER_DOC_STATUS: retrieved["status"],
                        AETHER_DOC_SIMILARITY: retrieved["similarity"],
                        AETHER_PREFER_STALE: req.prefer_stale,
                        AETHER_STALE_POLICY: stale_status["stale"],
                    },
                )
            agent_span.set_attribute(AETHER_STALE_POLICY, stale_status["stale"])

            # 3. Optional Tool Execution + Inline Loop Blocker
            tool_result: Optional[Dict[str, Any]] = None
            loop_blocked = False
            loop_repeats = 0

            if req.trigger_tool:
                loop_status = check_loop(
                    req.conversation_id,
                    req.trigger_tool,
                    req.tool_args,
                    trace_id=trace_id,
                    model=model_name,
                )
                loop_blocked = bool(loop_status["blocked"])
                loop_repeats = int(loop_status["repeats"])
                agent_span.set_attribute(AETHER_LOOP_BLOCKED, loop_blocked)

                if loop_blocked:
                    with tracer.start_as_current_span(
                        f"{OP_EXECUTE_TOOL} {req.trigger_tool}"
                    ) as tool_span:
                        set_gen_ai_span_attributes(
                            tool_span,
                            operation_name=OP_EXECUTE_TOOL,
                            provider_name="aether-tools",
                            conversation_id=req.conversation_id,
                            extra={
                                GEN_AI_TOOL_NAME: req.trigger_tool,
                                AETHER_LOOP_BLOCKED: True,
                                AETHER_TOOL_STATUS: "blocked_loop",
                            },
                        )
                        tool_span.set_status(
                            Status(StatusCode.ERROR, "Loop blocked on 3rd repeat")
                        )

                    loop_msg = (
                        f"Tool '{req.trigger_tool}' blocked inline after "
                        f"{loop_repeats} duplicate calls. Please check service "
                        "status or try a different order ID."
                    )
                    trust_result = _finalize_trust(
                        span=agent_span,
                        model_name=model_name,
                        trace_id=trace_id,
                        similarity=retrieved["similarity"],
                        is_latest=not stale_status["stale"],
                        answer_text=loop_msg,
                        retrieved_text=retrieved["text"],
                        loop_repeats=loop_repeats,
                        pii_found=pii_info["pii_detected"],
                        budget_pct_percent=budget_status["budget_pct"],
                        doc_version=retrieved["version"],
                    )
                    elapsed_sec = time.perf_counter() - start_time
                    latency_ms = round(elapsed_sec * 1000.0, 2)
                    blocked_tool_payload = {
                        "tool": req.trigger_tool,
                        "blocked": True,
                        "repeats": loop_repeats,
                        "reason": "loop_blocked",
                    }
                    save_snapshot(
                        trace_id=trace_id,
                        conversation_id=req.conversation_id,
                        raw_input=req.message,
                        retrieved_doc=retrieved,
                        tool_name=req.trigger_tool,
                        tool_args=req.tool_args,
                        recorded_tool_output=blocked_tool_payload,
                        model=model_name,
                        tokens_total=0,
                        cost_inr=0.0,
                        latency_ms=latency_ms,
                        trust_score=trust_result.score,
                        trust_band=trust_result.band,
                        status="FAIL",
                        reason="loop_blocked",
                    )
                    aether_requests_total.labels(
                        endpoint="/chat", status="200", model=model_name
                    ).inc()
                    _observe_latency("/chat", model_name, elapsed_sec, trace_id)
                    return ChatResponse(
                        trace_id=trace_id,
                        conversation_id=req.conversation_id,
                        model=model_name,
                        answer=loop_msg,
                        blocked=True,
                        reason="loop_blocked",
                        budget_status=budget_status,
                        retrieved_doc=RetrievedDoc(
                            id=retrieved["id"],
                            version=retrieved["version"],
                            status=retrieved["status"],
                            similarity=retrieved["similarity"],
                        ),
                        tool_called=blocked_tool_payload,
                        tokens=TokenUsage(input=0, output=0, total=0),
                        cost_inr=0.0,
                        latency_ms=latency_ms,
                        guardrails=GuardrailsSummary(
                            loop_blocked=True,
                            loop_repeats=loop_repeats,
                            stale_policy=stale_status["stale"],
                            budget_pct=budget_status["budget_pct"],
                            budget_action=budget_status["action"],
                        ),
                        trust=trust_result,
                    )

                with tracer.start_as_current_span(
                    f"{OP_EXECUTE_TOOL} {req.trigger_tool}"
                ) as tool_span:
                    if req.trigger_tool == "check_order_status":
                        order_id = str(req.tool_args.get("order_id", "ORD-000"))
                        tool_result = check_order_status(order_id)
                    else:
                        tool_result = {
                            "tool": req.trigger_tool,
                            "ok": False,
                            "status": "unknown_tool",
                            "error": f"Tool '{req.trigger_tool}' is not registered",
                        }
                    set_gen_ai_span_attributes(
                        tool_span,
                        operation_name=OP_EXECUTE_TOOL,
                        provider_name="aether-tools",
                        conversation_id=req.conversation_id,
                        extra={
                            GEN_AI_TOOL_NAME: req.trigger_tool,
                            AETHER_TOOL_STATUS: tool_result["status"],
                            AETHER_LOOP_BLOCKED: False,
                        },
                    )
                    tool_span.set_status(
                        Status(StatusCode.ERROR, tool_result["error"])
                    )
            else:
                agent_span.set_attribute(AETHER_LOOP_BLOCKED, False)

            # 4. LLM Chat Span (respecting 80% budget wrap-up system note)
            with tracer.start_as_current_span(f"{OP_CHAT} {model_name}") as chat_span:
                answer, input_tokens, output_tokens, exec_mode = await _call_llm(
                    message=req.message,
                    retrieved=retrieved,
                    tool_result=tool_result,
                    model_name=model_name,
                    system_note=budget_status.get("system_note"),
                )
                cost_inr = calculate_cost_inr(model_name, input_tokens, output_tokens)
                set_gen_ai_span_attributes(
                    chat_span,
                    operation_name=OP_CHAT,
                    provider_name=provider_name,
                    conversation_id=req.conversation_id,
                    model=model_name,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    extra={
                        AETHER_MODEL_MODE: f"{model_mode}:{exec_mode}",
                        AETHER_COST_INR: cost_inr,
                        AETHER_DOC_VERSION: retrieved["version"],
                    },
                )

            updated_budget = record_session_usage(
                req.conversation_id, input_tokens + output_tokens, cost_inr
            )
            trust_result = _finalize_trust(
                span=agent_span,
                model_name=model_name,
                trace_id=trace_id,
                similarity=retrieved["similarity"],
                is_latest=not stale_status["stale"],
                answer_text=answer,
                retrieved_text=retrieved["text"],
                loop_repeats=loop_repeats,
                pii_found=pii_info["pii_detected"],
                budget_pct_percent=updated_budget["budget_pct"],
                doc_version=retrieved["version"],
            )
            set_gen_ai_span_attributes(
                agent_span,
                operation_name=OP_INVOKE_AGENT,
                provider_name=provider_name,
                conversation_id=req.conversation_id,
                model=model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                extra={
                    AETHER_DOC_VERSION: retrieved["version"],
                    AETHER_DOC_STATUS: retrieved["status"],
                    AETHER_COST_INR: cost_inr,
                    AETHER_BUDGET_PCT: updated_budget["budget_pct"],
                },
            )

        elapsed_sec = time.perf_counter() - start_time
        latency_ms = round(elapsed_sec * 1000.0, 2)

        if stale_status["stale"] or pii_info["pii_detected"] or trust_result.score < 80:
            incident_reasons = []
            if stale_status["stale"]:
                incident_reasons.append("stale_policy_detected")
            if pii_info["pii_detected"]:
                incident_reasons.append("pii_redacted")
            if trust_result.score < 80 and not stale_status["stale"]:
                incident_reasons.append("low_trust_score")
            save_snapshot(
                trace_id=trace_id,
                conversation_id=req.conversation_id,
                raw_input=req.message,
                retrieved_doc=retrieved,
                tool_name=req.trigger_tool,
                tool_args=req.tool_args,
                recorded_tool_output=tool_result,
                model=model_name,
                tokens_total=input_tokens + output_tokens,
                cost_inr=cost_inr,
                latency_ms=latency_ms,
                trust_score=trust_result.score,
                trust_band=trust_result.band,
                status="FAIL",
                reason=",".join(incident_reasons),
            )

        aether_requests_total.labels(
            endpoint="/chat", status="200", model=model_name
        ).inc()
        aether_tokens_total.labels(type="input", model=model_name).inc(input_tokens)
        aether_tokens_total.labels(type="output", model=model_name).inc(output_tokens)
        aether_cost_inr_total.labels(model=model_name).inc(cost_inr)
        _observe_latency("/chat", model_name, elapsed_sec, trace_id)

        logger.info(
            "chat completed conversation_id=%s model=%s doc=%s status=%s stale=%s "
            "pii_detected=%s trust=%d band=%s budget_pct=%.2f cost_inr=%.6f prompt_preview=%s",
            req.conversation_id,
            model_name,
            retrieved["version"],
            retrieved["status"],
            stale_status["stale"],
            pii_info["pii_detected"],
            trust_result.score,
            trust_result.band,
            updated_budget["budget_pct"],
            cost_inr,
            pii_info["redacted_text"][:80],
        )

        return ChatResponse(
            trace_id=trace_id,
            conversation_id=req.conversation_id,
            model=model_name,
            answer=answer,
            blocked=False,
            reason=None,
            budget_status=updated_budget,
            retrieved_doc=RetrievedDoc(
                id=retrieved["id"],
                version=retrieved["version"],
                status=retrieved["status"],
                similarity=retrieved["similarity"],
            ),
            tool_called=tool_result,
            tokens=TokenUsage(
                input=input_tokens,
                output=output_tokens,
                total=input_tokens + output_tokens,
            ),
            cost_inr=cost_inr,
            latency_ms=latency_ms,
            guardrails=GuardrailsSummary(
                loop_blocked=loop_blocked,
                loop_repeats=loop_repeats,
                stale_policy=stale_status["stale"],
                budget_pct=updated_budget["budget_pct"],
                budget_action=budget_status["action"],
            ),
            trust=trust_result,
        )
    except Exception as exc:
        aether_requests_total.labels(
            endpoint="/chat", status="500", model=model_name
        ).inc()
        logger.exception("chat failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
