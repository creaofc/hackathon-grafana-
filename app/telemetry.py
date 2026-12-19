import json
import logging
import os
import time
from functools import lru_cache
from typing import Any, Dict, Optional

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import Counter, Histogram

SERVICE_NAME = "aether-ai"
PRICING_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pricing.json")

# Standard gen_ai.* operations
OP_INVOKE_AGENT = "invoke_agent"
OP_RETRIEVAL = "retrieval"
OP_EXECUTE_TOOL = "execute_tool"
OP_CHAT = "chat"

# Standard gen_ai.* attributes
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_CONVERSATION_ID = "gen_ai.conversation.id"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"

# Custom aether.* attributes
AETHER_DOC_ID = "aether.doc.id"
AETHER_DOC_VERSION = "aether.doc.version"
AETHER_DOC_STATUS = "aether.doc.status"
AETHER_DOC_SIMILARITY = "aether.doc.similarity"
AETHER_MODEL_MODE = "aether.model.mode"
AETHER_COST_INR = "aether.cost_inr"
AETHER_PREFER_STALE = "aether.prefer_stale"
AETHER_TOOL_STATUS = "aether.tool.status"
AETHER_LOOP_BLOCKED = "aether.loop_blocked"
AETHER_STALE_POLICY = "aether.stale_policy"
AETHER_BUDGET_PCT = "aether.budget_pct"
AETHER_BUDGET_ACTION = "aether.budget_action"
AETHER_TRUST_SCORE = "aether.trust_score"
AETHER_TRUST_BAND = "aether.trust_band"
AETHER_REPLAY_OF = "aether.replay_of"
GEN_AI_EVALUATION_RESULT = "gen_ai.evaluation.result"

# In-memory incident store keyed by trace_id (ring-bounded)
INCIDENT_LOG: Dict[str, Dict[str, Any]] = {}
MAX_INCIDENT_ENTRIES = 1000

# Stage 2 Prometheus metrics
aether_requests_total = Counter(
    "aether_requests_total",
    "Total AETHER AI requests",
    ["endpoint", "status", "model"],
)
aether_tokens_total = Counter(
    "aether_tokens_total",
    "Total tokens processed by AETHER AI",
    ["type", "model"],
)
aether_cost_inr_total = Counter(
    "aether_cost_inr_total",
    "Cumulative LLM inference cost in INR",
    ["model"],
)
aether_request_latency_seconds = Histogram(
    "aether_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint", "model"],
)

# Stage 3 Prometheus guardrail metrics
aether_loops_blocked_total = Counter(
    "aether_loops_blocked_total",
    "Total tool-call loops blocked inline",
    ["tool_name", "conversation_id"],
)
aether_budget_events_total = Counter(
    "aether_budget_events_total",
    "Total session budget guardrail events",
    ["level"],
)
aether_stale_policy_total = Counter(
    "aether_stale_policy_total",
    "Total stale or expired policy retrievals detected",
    ["doc_version"],
)
aether_fallback_switches_total = Counter(
    "aether_fallback_switches_total",
    "Total fallback model switches triggered",
    ["target_model"],
)

# Stage 4 Trust Score histogram (with exemplar support)
aether_trust_score = Histogram(
    "aether_trust_score",
    "Live Answer Trust Score (0-100)",
    ["model", "band"],
    buckets=[20, 40, 50, 60, 80, 100],
)

# Stage 5 Replay & Regression counters
aether_replay_pass_total = Counter(
    "aether_replay_pass_total",
    "Total deterministic replays that passed guardrails",
)
aether_regression_fail_total = Counter(
    "aether_regression_fail_total",
    "Total regression test cases that failed",
)


def record_incident(
    *,
    trace_id: str,
    guardrail: str,
    conversation_id: Optional[str] = None,
    model: Optional[str] = None,
    doc_version: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    """Record or append a redacted compliance incident entry keyed by trace_id."""
    if not trace_id:
        return
    if trace_id not in INCIDENT_LOG and len(INCIDENT_LOG) >= MAX_INCIDENT_ENTRIES:
        oldest_key = next(iter(INCIDENT_LOG))
        INCIDENT_LOG.pop(oldest_key, None)

    entry = INCIDENT_LOG.setdefault(
        trace_id,
        {
            "trace_id": trace_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "conversation_id": conversation_id or "",
            "affected_model": model or "",
            "retrieved_doc_version": doc_version or "",
            "guardrails": [],
            "details": {},
        },
    )
    if conversation_id and not entry["conversation_id"]:
        entry["conversation_id"] = conversation_id
    if model:
        entry["affected_model"] = model
    if doc_version:
        entry["retrieved_doc_version"] = doc_version
    if guardrail not in entry["guardrails"]:
        entry["guardrails"].append(guardrail)
    if details:
        entry["details"].update(details)


class TraceContextLogFilter(logging.Filter):
    """Inject active OpenTelemetry trace_id and span_id into log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        span = trace.get_current_span()
        ctx = span.get_span_context() if span is not None else None
        if ctx is not None and ctx.is_valid:
            record.trace_id = format(ctx.trace_id, "032x")
            record.span_id = format(ctx.span_id, "016x")
        else:
            record.trace_id = "0" * 32
            record.span_id = "0" * 16
        return True


def setup_telemetry() -> trace.Tracer:
    """Configure OTel TracerProvider, MeterProvider, LoggerProvider, and OpenLIT."""
    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://alloy:4317")
    resource = Resource.create(
        {
            "service.name": SERVICE_NAME,
            "service.version": "0.2.0",
        }
    )

    # Traces
    tracer_provider = TracerProvider(resource=resource)
    span_exporter = OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True)
    tracer_provider.add_span_processor(BatchSpanProcessor(span_exporter))
    trace.set_tracer_provider(tracer_provider)

    # Metrics
    metric_exporter = OTLPMetricExporter(endpoint=otlp_endpoint, insecure=True)
    metric_reader = PeriodicExportingMetricReader(
        metric_exporter, export_interval_millis=10000
    )
    meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
    metrics.set_meter_provider(meter_provider)

    # Structured logging + OTLP log export
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    trace_filter = TraceContextLogFilter()

    if not any(isinstance(h, logging.StreamHandler) for h in root_logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s level=%(levelname)s trace_id=%(trace_id)s "
                "span_id=%(span_id)s logger=%(name)s msg=%(message)s"
            )
        )
        stream_handler.addFilter(trace_filter)
        root_logger.addHandler(stream_handler)

    try:
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
        from opentelemetry.logs import LogRecord, SeverityNumber, set_logger_provider
        from opentelemetry.sdk.logs import LoggerProvider
        from opentelemetry.sdk.logs.export import BatchLogRecordProcessor

        logger_provider = LoggerProvider(resource=resource)
        log_exporter = OTLPLogExporter(endpoint=otlp_endpoint, insecure=True)
        logger_provider.add_log_record_processor(BatchLogRecordProcessor(log_exporter))
        set_logger_provider(logger_provider)

        _severity_map = {
            logging.DEBUG: SeverityNumber.DEBUG,
            logging.INFO: SeverityNumber.INFO,
            logging.WARNING: SeverityNumber.WARN,
            logging.ERROR: SeverityNumber.ERROR,
            logging.CRITICAL: SeverityNumber.FATAL,
        }

        class _OTelLogHandler(logging.Handler):
            def __init__(self, provider: LoggerProvider) -> None:
                super().__init__(level=logging.INFO)
                self._otel_logger = provider.get_logger(SERVICE_NAME)

            def emit(self, record: logging.LogRecord) -> None:
                if record.name.startswith("opentelemetry"):
                    return
                try:
                    self._otel_logger.emit(
                        LogRecord(
                            timestamp=int(record.created * 1e9),
                            observed_timestamp=time.time_ns(),
                            severity_text=record.levelname,
                            severity_number=_severity_map.get(
                                record.levelno, SeverityNumber.INFO
                            ),
                            body=self.format(record),
                            attributes={
                                "service.name": SERVICE_NAME,
                                "trace_id": getattr(record, "trace_id", ""),
                                "span_id": getattr(record, "span_id", ""),
                            },
                        )
                    )
                except Exception:
                    pass

        otel_log_handler = _OTelLogHandler(logger_provider)
        otel_log_handler.setFormatter(
            logging.Formatter("%(levelname)s %(name)s: %(message)s")
        )
        otel_log_handler.addFilter(trace_filter)
        root_logger.addHandler(otel_log_handler)
    except Exception as exc:
        logging.getLogger(SERVICE_NAME).warning(
            "OTLP LoggerProvider setup skipped: %s", exc
        )

    # OpenLIT (reuses global TracerProvider set above)
    try:
        import openlit

        openlit.init(
            pricing_json=PRICING_FILE,
            disable_metrics=True,
            disable_events=True,
        )
    except Exception as exc:
        logging.getLogger(SERVICE_NAME).warning(
            "OpenLIT init skipped cleanly: %s", exc
        )

    return trace.get_tracer(SERVICE_NAME)


def get_current_trace_id() -> str:
    """Return the active 32-hex-char OpenTelemetry trace_id, or empty string."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span is not None else None
    if ctx is not None and ctx.is_valid:
        return format(ctx.trace_id, "032x")
    return ""


def set_gen_ai_span_attributes(
    span: trace.Span,
    *,
    operation_name: str,
    provider_name: str,
    conversation_id: Optional[str] = None,
    model: Optional[str] = None,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Attach standard gen_ai.* and optional aether.* attributes to a span."""
    span.set_attribute(GEN_AI_OPERATION_NAME, operation_name)
    span.set_attribute(GEN_AI_PROVIDER_NAME, provider_name)
    if conversation_id is not None:
        span.set_attribute(GEN_AI_CONVERSATION_ID, conversation_id)
    if model is not None:
        span.set_attribute(GEN_AI_REQUEST_MODEL, model)
        span.set_attribute(GEN_AI_RESPONSE_MODEL, model)
    if input_tokens is not None:
        span.set_attribute(GEN_AI_USAGE_INPUT_TOKENS, int(input_tokens))
    if output_tokens is not None:
        span.set_attribute(GEN_AI_USAGE_OUTPUT_TOKENS, int(output_tokens))
    if extra:
        for key, value in extra.items():
            if value is not None:
                span.set_attribute(key, value)


@lru_cache(maxsize=1)
def load_pricing() -> Dict[str, Any]:
    with open(PRICING_FILE, "r", encoding="utf-8") as fh:
        return json.load(fh)


def calculate_cost_inr(model: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate non-zero INR inference cost from pricing.json."""
    pricing = load_pricing()
    usd_to_inr = float(pricing.get("usd_to_inr", 85.0))
    chat_rates = pricing.get("chat", {})
    rates = chat_rates.get(model) or chat_rates.get("default", {})
    prompt_price = float(rates.get("promptPrice", 0.001))
    completion_price = float(rates.get("completionPrice", 0.003))

    cost_usd = (
        (max(input_tokens, 0) / 1000.0) * prompt_price
        + (max(output_tokens, 0) / 1000.0) * completion_price
    )
    cost_inr = round(cost_usd * usd_to_inr, 6)
    if (input_tokens > 0 or output_tokens > 0) and cost_inr <= 0:
        cost_inr = 0.000001
    return cost_inr
