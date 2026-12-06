"""
Production Observability Module for AlphaAgent.
Combines:
1. OpenTelemetry (OTel) distributed tracing with parent-child LangGraph/LLM/Tool spans
2. OTLP gRPC export (New Relic, Grafana Tempo, Datadog, Jaeger, Honeycomb)
3. Zero-config local JSONL span persistence (`data/traces.jsonl`) for offline auditing
4. Structured JSON logging (`data/alpha_agent.log`) with trace_id/span_id correlation
5. LangChain BaseCallbackHandler tracking per-node latency and LLM token usage
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.outputs import LLMResult
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Status, StatusCode, Tracer

DEFAULT_TRACE_LOG_PATH = os.path.join("data", "traces.jsonl")
DEFAULT_LOG_PATH = os.path.join("data", "alpha_agent.log")


def _parse_otlp_headers(raw_headers: Optional[str]) -> Optional[Dict[str, str]]:
    """Parses comma-separated `key=value` OTLP header strings."""
    if not raw_headers:
        return None
    parsed: Dict[str, str] = {}
    for item in raw_headers.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            key = k.strip()
            val = v.strip()
            if key:
                parsed[key] = val
    return parsed or None


def _sanitize_attr(value: Any) -> Any:
    """Normalizes span attribute values for JSON / OTel serialization."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_sanitize_attr(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_attr(v) for k, v in value.items()}
    return str(value)


class JsonlFileSpanExporter(SpanExporter):
    """
    Lightweight OpenTelemetry SpanExporter that appends spans as JSON lines
    to a local file (`data/traces.jsonl`) for offline audit & debugging.
    """

    def __init__(self, file_path: str = DEFAULT_TRACE_LOG_PATH) -> None:
        self.file_path = file_path
        parent = os.path.dirname(os.path.abspath(file_path))
        os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._shutdown = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if self._shutdown or not spans:
            return SpanExportResult.SUCCESS

        lines: List[str] = []
        for span in spans:
            ctx = span.context
            parent_ctx = span.parent
            start_ns = span.start_time or 0
            end_ns = span.end_time or start_ns
            duration_ms = round((end_ns - start_ns) / 1_000_000.0, 3)

            record = {
                "trace_id": format(ctx.trace_id, "032x") if ctx else None,
                "span_id": format(ctx.span_id, "016x") if ctx else None,
                "parent_span_id": (
                    format(parent_ctx.span_id, "016x")
                    if parent_ctx and parent_ctx.span_id
                    else None
                ),
                "name": span.name,
                "kind": str(span.kind.name) if span.kind else "INTERNAL",
                "start_time_ns": start_ns,
                "end_time_ns": end_ns,
                "duration_ms": duration_ms,
                "status": span.status.status_code.name if span.status else "UNSET",
                "status_description": span.status.description if span.status else None,
                "attributes": {
                    str(k): _sanitize_attr(v) for k, v in (span.attributes or {}).items()
                },
                "events": [
                    {
                        "name": ev.name,
                        "timestamp_ns": ev.timestamp,
                        "attributes": {
                            str(k): _sanitize_attr(v)
                            for k, v in (ev.attributes or {}).items()
                        },
                    }
                    for ev in (span.events or [])
                ],
                "service_name": (
                    span.resource.attributes.get("service.name")
                    if span.resource
                    else "alpha-agent"
                ),
            }
            lines.append(json.dumps(record, ensure_ascii=False))

        try:
            with self._lock:
                with open(self.file_path, "a", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
            return SpanExportResult.SUCCESS
        except Exception:
            return SpanExportResult.FAILURE

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    def shutdown(self) -> None:
        self._shutdown = True


class _JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON correlated with OTel trace/span IDs."""

    def format(self, record: logging.LogRecord) -> str:
        span = trace.get_current_span()
        ctx = span.get_span_context() if span else None
        trace_id = (
            format(ctx.trace_id, "032x") if ctx and ctx.is_valid else None
        )
        span_id = (
            format(ctx.span_id, "016x") if ctx and ctx.is_valid else None
        )

        payload: Dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "trace_id": trace_id,
            "span_id": span_id,
            "message": record.getMessage(),
        }
        for key in ("thread_id", "node", "ticker", "intent", "duration_ms", "tokens"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


_OBS_LOCK = threading.Lock()
_TRACER_PROVIDER: Optional[TracerProvider] = None
_TRACE_LOG_PATH: str = DEFAULT_TRACE_LOG_PATH
_LOGGER_INITIALIZED = False
_CURRENT_LANGGRAPH_SPAN: ContextVar[Optional[Span]] = ContextVar(
    "alpha_agent_current_lg_span", default=None
)


def init_observability(
    trace_log_path: Optional[str] = None,
    log_path: Optional[str] = None,
    force_reinit: bool = False,
) -> TracerProvider:
    """
    Initializes OpenTelemetry TracerProvider and structured JSON logging once.
    Exports spans to:
    - Local JSONL file (`data/traces.jsonl`) unless ALPHA_DISABLE_FILE_TRACES=true
    - OTLP gRPC endpoint when `OTEL_EXPORTER_OTLP_ENDPOINT` is configured
    - Console when `ALPHA_OTEL_CONSOLE=true`
    """
    global _TRACER_PROVIDER, _TRACE_LOG_PATH, _LOGGER_INITIALIZED

    with _OBS_LOCK:
        if _TRACER_PROVIDER is not None and not force_reinit:
            return _TRACER_PROVIDER

        resolved_trace_path = (
            trace_log_path
            or os.getenv("ALPHA_TRACE_LOG_PATH")
            or DEFAULT_TRACE_LOG_PATH
        )
        _TRACE_LOG_PATH = resolved_trace_path

        service_name = os.getenv("OTEL_SERVICE_NAME", "alpha-agent")
        env_name = os.getenv("ALPHA_ENV") or os.getenv("DEPLOYMENT_ENVIRONMENT", "development")
        resource = Resource.create(
            {
                "service.name": service_name,
                "service.version": "1.0.0",
                "deployment.environment": env_name,
            }
        )

        provider = TracerProvider(resource=resource)

        if os.getenv("ALPHA_DISABLE_FILE_TRACES", "0").lower() not in ("1", "true"):
            provider.add_span_processor(
                SimpleSpanProcessor(JsonlFileSpanExporter(resolved_trace_path))
            )

        otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        if otlp_endpoint:
            headers = _parse_otlp_headers(os.getenv("OTEL_EXPORTER_OTLP_HEADERS"))
            insecure_env = os.getenv("OTEL_EXPORTER_OTLP_INSECURE")
            insecure = (
                insecure_env.lower() in ("1", "true")
                if insecure_env is not None
                else otlp_endpoint.startswith("http://")
            )
            otlp_exporter = OTLPSpanExporter(
                endpoint=otlp_endpoint,
                headers=headers,
                insecure=insecure,
            )
            provider.add_span_processor(BatchSpanProcessor(otlp_exporter))

        if os.getenv("ALPHA_OTEL_CONSOLE", "0").lower() in ("1", "true"):
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

        # Register globally only if no SDK provider is active yet
        existing = trace.get_tracer_provider()
        if not isinstance(existing, TracerProvider):
            trace.set_tracer_provider(provider)

        _TRACER_PROVIDER = provider

        if not _LOGGER_INITIALIZED:
            resolved_log_path = log_path or os.getenv("ALPHA_LOG_PATH") or DEFAULT_LOG_PATH
            log_dir = os.path.dirname(os.path.abspath(resolved_log_path))
            os.makedirs(log_dir, exist_ok=True)
            root_logger = logging.getLogger("alpha_agent")
            root_logger.setLevel(
                getattr(logging, os.getenv("ALPHA_LOG_LEVEL", "INFO").upper(), logging.INFO)
            )
            root_logger.propagate = False
            if not root_logger.handlers:
                fh = logging.FileHandler(resolved_log_path, encoding="utf-8")
                fh.setFormatter(_JsonLogFormatter())
                root_logger.addHandler(fh)
            _LOGGER_INITIALIZED = True

        return provider


def get_tracer(name: str = "alpha-agent") -> Tracer:
    """Returns an OpenTelemetry tracer backed by AlphaAgent's TracerProvider."""
    provider = init_observability()
    return provider.get_tracer(name, "1.0.0")


def get_logger(name: str = "alpha_agent") -> logging.Logger:
    """Returns a structured JSON logger under the `alpha_agent` hierarchy."""
    init_observability()
    if name.startswith("alpha_agent"):
        return logging.getLogger(name)
    return logging.getLogger(f"alpha_agent.{name}")


def flush_traces(timeout_millis: int = 2000) -> bool:
    """Forces pending OTel spans to flush to exporters (file + OTLP)."""
    if _TRACER_PROVIDER is None:
        return True
    try:
        return bool(_TRACER_PROVIDER.force_flush(timeout_millis=timeout_millis))
    except Exception:
        return False


def get_observability_status() -> Dict[str, Any]:
    """Reports active telemetry backends (LangSmith, OTLP, local JSONL)."""
    langsmith_tracing = (
        os.getenv("LANGSMITH_TRACING", "").lower() == "true"
        or os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
    )
    langsmith_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    file_traces_enabled = os.getenv("ALPHA_DISABLE_FILE_TRACES", "0").lower() not in ("1", "true")

    return {
        "otel_service_name": os.getenv("OTEL_SERVICE_NAME", "alpha-agent"),
        "local_jsonl_traces": _TRACE_LOG_PATH if file_traces_enabled else None,
        "otlp_endpoint": otlp_endpoint,
        "otlp_enabled": bool(otlp_endpoint),
        "langsmith_enabled": bool(langsmith_tracing and langsmith_key),
        "langsmith_project": os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "default",
    }


@contextmanager
def trace_span(
    name: str,
    attributes: Optional[Dict[str, Any]] = None,
) -> Iterator[Span]:
    """Context manager wrapping a code block in an OpenTelemetry span."""
    tracer = get_tracer()
    current_otel_span = trace.get_current_span()
    ctx = None
    if not current_otel_span or not current_otel_span.get_span_context().is_valid:
        parent_lg_span = _CURRENT_LANGGRAPH_SPAN.get()
        if parent_lg_span is not None and parent_lg_span.get_span_context().is_valid:
            ctx = trace.set_span_in_context(parent_lg_span)

    with tracer.start_as_current_span(name, context=ctx) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(k, _sanitize_attr(v))
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise


class AlphaObservabilityCallbackHandler(BaseCallbackHandler):
    """
    LangChain / LangGraph callback handler bridging graph supersteps, LLM calls,
    retrievers, and tools into OpenTelemetry parent-child spans while collecting
    per-run token usage, latency, and error metrics.
    """

    def __init__(
        self,
        thread_id: Optional[str] = None,
        base_attributes: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.thread_id = thread_id
        self.base_attributes = base_attributes or {}
        self._tracer = get_tracer("alpha-agent.langgraph")
        self._logger = get_logger("callbacks")
        self._lock = threading.Lock()
        # run_id -> (span, start_perf_counter, span_name, kind, langgraph_node, ctx_token)
        self._active_spans: Dict[
            UUID, Tuple[Span, float, str, str, Optional[str], Optional[Token[Optional[Span]]]]
        ] = {}
        self.trace_id: Optional[str] = None
        self.llm_calls: int = 0
        self.tool_calls: int = 0
        self.retriever_calls: int = 0
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.total_tokens: int = 0
        self.node_timings_ms: Dict[str, float] = {}
        self.errors: List[Dict[str, str]] = []
        self._run_started_at: Optional[float] = None
        self._run_ended_at: Optional[float] = None

    def _start_child_span(
        self,
        run_id: UUID,
        parent_run_id: Optional[UUID],
        span_name: str,
        kind: str,
        attributes: Optional[Dict[str, Any]] = None,
        langgraph_node: Optional[str] = None,
    ) -> Span:
        parent_ctx = None
        with self._lock:
            if parent_run_id and parent_run_id in self._active_spans:
                parent_span = self._active_spans[parent_run_id][0]
                parent_ctx = trace.set_span_in_context(parent_span)

        span = self._tracer.start_span(span_name, context=parent_ctx)
        if self.trace_id is None:
            ctx = span.get_span_context()
            if ctx and ctx.is_valid:
                self.trace_id = format(ctx.trace_id, "032x")

        if self._run_started_at is None:
            self._run_started_at = time.perf_counter()

        merged_attrs = dict(self.base_attributes)
        if self.thread_id:
            merged_attrs["alpha_agent.thread_id"] = self.thread_id
        if langgraph_node:
            merged_attrs["alpha_agent.node"] = langgraph_node
        if attributes:
            merged_attrs.update(attributes)

        for k, v in merged_attrs.items():
            if v is not None:
                span.set_attribute(k, _sanitize_attr(v))

        ctx_token: Optional[Token[Optional[Span]]] = None
        if kind == "chain":
            ctx_token = _CURRENT_LANGGRAPH_SPAN.set(span)

        with self._lock:
            self._active_spans[run_id] = (
                span,
                time.perf_counter(),
                span_name,
                kind,
                langgraph_node,
                ctx_token,
            )
        return span

    def _end_child_span(
        self,
        run_id: UUID,
        error: Optional[BaseException] = None,
        extra_attributes: Optional[Dict[str, Any]] = None,
    ) -> Optional[float]:
        with self._lock:
            entry = self._active_spans.pop(run_id, None)

        if entry is None:
            return None

        span, started_at, span_name, kind, lg_node, ctx_token = entry
        if ctx_token is not None:
            try:
                _CURRENT_LANGGRAPH_SPAN.reset(ctx_token)
            except ValueError:
                pass
        duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        self._run_ended_at = time.perf_counter()

        span.set_attribute("alpha_agent.duration_ms", duration_ms)
        if extra_attributes:
            for k, v in extra_attributes.items():
                if v is not None:
                    span.set_attribute(k, _sanitize_attr(v))

        if lg_node:
            with self._lock:
                self.node_timings_ms[lg_node] = round(
                    self.node_timings_ms.get(lg_node, 0.0) + duration_ms, 2
                )

        if error is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
            with self._lock:
                self.errors.append({"span": span_name, "error": str(error)})
        else:
            span.set_status(Status(StatusCode.OK))

        span.end()
        return duration_ms

    # ---- Chain / LangGraph Node Callbacks ----

    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        meta = metadata or {}
        lg_node = meta.get("langgraph_node")
        raw_name = kwargs.get("name") or (serialized or {}).get("name")
        if not raw_name and isinstance((serialized or {}).get("id"), list):
            raw_name = serialized["id"][-1]
        span_name = f"node.{lg_node}" if lg_node else f"graph.{raw_name or 'chain'}"

        attrs: Dict[str, Any] = {
            "langgraph.step": meta.get("langgraph_step"),
            "langgraph.triggers": meta.get("langgraph_triggers"),
        }
        if isinstance(inputs, dict):
            if inputs.get("ticker"):
                attrs["alpha_agent.ticker"] = inputs.get("ticker")
            if inputs.get("intent"):
                attrs["alpha_agent.intent"] = inputs.get("intent")

        self._start_child_span(
            run_id=run_id,
            parent_run_id=parent_run_id,
            span_name=span_name,
            kind="chain",
            attributes=attrs,
            langgraph_node=lg_node,
        )

    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        extra: Dict[str, Any] = {}
        if isinstance(outputs, dict):
            if outputs.get("intent"):
                extra["alpha_agent.intent"] = outputs.get("intent")
            if outputs.get("ticker"):
                extra["alpha_agent.ticker"] = outputs.get("ticker")
            if isinstance(outputs.get("risk_review"), dict):
                extra["alpha_agent.risk_status"] = outputs["risk_review"].get("status")
        self._end_child_span(run_id, extra_attributes=extra)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        self._end_child_span(run_id, error=error)

    # ---- LLM Callbacks ----

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        invocation_params: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self.llm_calls += 1

        meta = metadata or {}
        inv = invocation_params or {}
        model_name = (
            inv.get("model")
            or inv.get("model_name")
            or meta.get("ls_model_name")
            or (serialized or {}).get("name")
            or "unknown"
        )
        provider = meta.get("ls_provider") or "llm"

        self._start_child_span(
            run_id=run_id,
            parent_run_id=parent_run_id,
            span_name=f"llm.{model_name}",
            kind="llm",
            attributes={
                "gen_ai.system": provider,
                "gen_ai.request.model": model_name,
                "gen_ai.request.temperature": inv.get("temperature"),
                "llm.prompt_count": len(prompts),
            },
        )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        in_tok = 0
        out_tok = 0
        tot_tok = 0

        llm_output = response.llm_output or {}
        token_usage = llm_output.get("token_usage") or llm_output.get("usage_metadata") or {}
        if isinstance(token_usage, dict):
            in_tok = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
            out_tok = int(token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0)
            tot_tok = int(token_usage.get("total_tokens") or (in_tok + out_tok))

        # LangChain Google GenAI >= 2.x attaches usage_metadata on AIMessage
        if tot_tok == 0 and response.generations:
            for gen_list in response.generations:
                for gen in gen_list:
                    msg = getattr(gen, "message", None)
                    usage = getattr(msg, "usage_metadata", None) if msg else None
                    if isinstance(usage, dict):
                        in_tok += int(usage.get("input_tokens") or 0)
                        out_tok += int(usage.get("output_tokens") or 0)
                        tot_tok += int(usage.get("total_tokens") or 0)

        if tot_tok == 0 and (in_tok or out_tok):
            tot_tok = in_tok + out_tok

        with self._lock:
            self.input_tokens += in_tok
            self.output_tokens += out_tok
            self.total_tokens += tot_tok

        self._end_child_span(
            run_id,
            extra_attributes={
                "gen_ai.usage.input_tokens": in_tok,
                "gen_ai.usage.output_tokens": out_tok,
                "gen_ai.usage.total_tokens": tot_tok,
            },
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        self._end_child_span(run_id, error=error)

    # ---- Tool & Retriever Callbacks ----

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self.tool_calls += 1
        tool_name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        self._start_child_span(
            run_id=run_id,
            parent_run_id=parent_run_id,
            span_name=f"tool.{tool_name}",
            kind="tool",
            attributes={"tool.name": tool_name, "tool.input_length": len(input_str or "")},
        )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        self._end_child_span(run_id)

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        self._end_child_span(run_id, error=error)

    def on_retriever_start(
        self,
        serialized: Dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self.retriever_calls += 1
        self._start_child_span(
            run_id=run_id,
            parent_run_id=parent_run_id,
            span_name="retriever.query",
            kind="retriever",
            attributes={"retriever.query_length": len(query or "")},
        )

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        self._end_child_span(
            run_id,
            extra_attributes={"retriever.documents_returned": len(documents)},
        )

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> None:
        self._end_child_span(run_id, error=error)

    def get_summary(self) -> Dict[str, Any]:
        """Returns aggregated trace, token, and latency telemetry for the run."""
        total_ms = 0.0
        if self._run_started_at is not None:
            end_t = self._run_ended_at or time.perf_counter()
            total_ms = round((end_t - self._run_started_at) * 1000.0, 2)

        return {
            "trace_id": self.trace_id,
            "thread_id": self.thread_id,
            "total_duration_ms": total_ms,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "retriever_calls": self.retriever_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "node_timings_ms": dict(self.node_timings_ms),
            "errors": list(self.errors),
        }
