"""FastAPI + SSE web layer for AlphaAgent (zero duplicated business logic)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from src.api.schemas import (
    AgentRunRequest,
    FilingSearchRequest,
    RiskAnalyzeRequest,
    StatusResponse,
)
from src.checkpoint import get_checkpointer
from src.graph import build_alpha_graph, build_run_config
from src.observability import (
    DEFAULT_TRACE_LOG_PATH,
    flush_traces,
    get_logger,
    get_observability_status,
)
from src.rag.vectorstore import (
    DEFAULT_FILINGS_DIR,
    extract_ticker_from_path,
    ingest_filings,
    query_filings,
)
from src.risk_engine.formatting import build_slot_table, render_deterministic_tables
from src.risk_engine.market_data import DataError
from src.risk_engine.policy import evaluate_policy, load_limits
from src.risk_engine.schemas import PortfolioSpec, format_validation_error, validate_ticker_symbol
from src.risk_engine.serialize import to_jsonable
from src.tools.executor import is_docker_available
from src.tools.financial_data import fetch_financial_metrics
from src.tools.portfolio_risk import run_portfolio_risk

_logger = get_logger("api")

STATIC_DIR = Path(__file__).resolve().parent / "static"
OUTPUTS_DIR = Path("outputs")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_FILING_EXTS = {".md", ".txt", ".pdf"}
ALLOWED_ARTIFACT_EXTS = {".png", ".jpg", ".jpeg", ".svg", ".csv", ".txt", ".json"}
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]")


def _is_llm_configured() -> bool:
    gemini = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    openai = (os.getenv("OPENAI_API_KEY") or "").strip()
    return bool(
        (gemini and gemini != "your_gemini_api_key_here")
        or (openai and openai != "your_openai_api_key_here")
    )


def _list_filing_files(filings_dir: str = DEFAULT_FILINGS_DIR) -> list[dict[str, Any]]:
    root = Path(filings_dir)
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.suffix.lower() not in ALLOWED_FILING_EXTS:
            continue
        stat = p.stat()
        items.append(
            {
                "filename": p.name,
                "ticker": extract_ticker_from_path(str(p)),
                "size_bytes": stat.st_size,
                "extension": p.suffix.lower(),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    return items


def _safe_artifact_url(raw_path: Optional[str]) -> Optional[str]:
    """Converts a local outputs/... path to a safe `/api/v1/artifacts/...` URL."""
    if not raw_path:
        return None
    try:
        out_root = OUTPUTS_DIR.resolve()
        candidate = Path(raw_path).resolve()
        rel = candidate.relative_to(out_root)
        return "/api/v1/artifacts/" + rel.as_posix()
    except Exception:
        return None


def _safe_json(obj: Any) -> Any:
    """Converts LangGraph state/deltas into strict JSON-safe plain values."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(v) for v in obj]
    try:
        return to_jsonable(obj)
    except Exception:
        return str(obj)


def _serialize_state_for_ui(state: dict[str, Any]) -> dict[str, Any]:
    out = _safe_json({k: v for k, v in state.items() if k != "messages"})
    if out.get("chart_path"):
        out["chart_url"] = _safe_artifact_url(out["chart_path"])
    pf_res = out.get("portfolio_result")
    if isinstance(pf_res, dict) and isinstance(pf_res.get("artifacts"), dict):
        pf_res["artifact_urls"] = {
            k: _safe_artifact_url(v) for k, v in pf_res["artifacts"].items() if _safe_artifact_url(v)
        }
    return out


def _sse_line(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


def _summarize_node_update(node_name: str, update: dict[str, Any]) -> str:
    if node_name == "classify_intent":
        return f"Intent: {update.get('intent')} ({update.get('ticker')})"
    if node_name == "parse_portfolio":
        if update.get("portfolio_error"):
            return "Portfolio validation needs clarification"
        spec = update.get("portfolio_spec") or {}
        return f"Parsed {', '.join(spec.get('tickers') or [])}"
    if node_name == "portfolio_risk_engine":
        if update.get("portfolio_error"):
            return "Risk engine reported a data error"
        meta = (update.get("portfolio_result") or {}).get("meta") or {}
        return f"Computed VaR/ES & backtest ({meta.get('n_returns', 0)} returns)"
    if node_name == "portfolio_risk_officer":
        rev = update.get("portfolio_review") or {}
        return f"CRO Verdict: {rev.get('limit_status', 'N/A')}"
    if node_name == "synthesize_portfolio_report":
        return "Grounded portfolio risk memo ready"
    if node_name == "financial_health":
        return "Fetched fundamentals & Altman Z-Score"
    if node_name == "filing_rag":
        srcs = update.get("sources") or []
        return f"Retrieved {len(srcs)} SEC 10-K excerpt(s)"
    if node_name == "generate_code":
        return "Generated Python backtest script"
    if node_name == "execute_code":
        return "Execution error — self-healing" if update.get("error_log") else "Backtest executed cleanly"
    if node_name == "fix_code":
        return f"Self-healing retry #{update.get('retry_count', 0)}"
    if node_name == "adversarial_risk_officer":
        rr = update.get("risk_review") or {}
        return f"Risk Officer Verdict: {rr.get('status', 'N/A')}"
    if node_name == "rehedge_code":
        return "Re-hedged strategy per CRO directive"
    if node_name == "synthesize_report":
        return "Executive report finalized"
    return f"Completed {node_name}"


def _read_recent_traces(trace_id: Optional[str] = None, limit: int = 120) -> dict[str, Any]:
    trace_path = Path(os.getenv("ALPHA_TRACE_LOG_PATH", DEFAULT_TRACE_LOG_PATH))
    if not trace_path.exists():
        return {"trace_path": str(trace_path), "spans": [], "traces": []}

    spans: list[dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if trace_id and rec.get("trace_id") != trace_id:
                continue
            spans.append(rec)

    # Keep the most recent spans (preserving order for waterfall display)
    spans = spans[-max(1, min(limit, 500)) :]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for sp in spans:
        tid = sp.get("trace_id") or "unknown"
        grouped.setdefault(tid, []).append(sp)

    trace_summaries = []
    for tid, tspans in reversed(list(grouped.items())):
        total_ms = sum(float(s.get("duration_ms") or 0.0) for s in tspans if not s.get("parent_span_id"))
        if total_ms == 0.0:
            total_ms = max((float(s.get("duration_ms") or 0.0) for s in tspans), default=0.0)
        tokens = sum(
            int((s.get("attributes") or {}).get("gen_ai.usage.total_tokens", 0) or 0)
            for s in tspans
        )
        root_name = next((s.get("name") for s in tspans if not s.get("parent_span_id")), tspans[0].get("name"))
        trace_summaries.append(
            {
                "trace_id": tid,
                "root_name": root_name,
                "span_count": len(tspans),
                "duration_ms": round(total_ms, 2),
                "total_tokens": tokens,
                "start_time_ns": min((s.get("start_time_ns") or 0) for s in tspans),
                "has_error": any(s.get("status") == "ERROR" for s in tspans),
            }
        )

    return {"trace_path": str(trace_path), "spans": spans, "traces": trace_summaries}


def create_app() -> FastAPI:
    app = FastAPI(
        title="AlphaAgent API",
        version="1.0.0",
        description="Deterministic Portfolio Risk, Financial Health, SEC 10-K RAG & Quant Strategy API",
    )

    raw_origins = os.getenv(
        "ALPHA_CORS_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5173,http://localhost:5173",
    )
    allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/v1/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/status", response_model=StatusResponse)
    def status() -> StatusResponse:
        provider = os.getenv("LLM_PROVIDER", "gemini")
        model = os.getenv("MODEL_NAME", "gemini-2.5-flash")
        offline_default = os.getenv("ALPHA_OFFLINE", "0").strip().lower() in ("1", "true", "yes")
        return StatusResponse(
            llm_configured=_is_llm_configured(),
            llm_provider=provider,
            model_name=model,
            offline_default=offline_default,
            docker_available=is_docker_available(),
            limits=load_limits(),
            observability=get_observability_status(),
            filings_count=len(_list_filing_files()),
        )

    @app.post("/api/v1/risk/analyze")
    def risk_analyze(req: RiskAnalyzeRequest) -> JSONResponse:
        try:
            spec = PortfolioSpec(
                tickers=req.tickers,
                weights=req.weights,
                portfolio_value=req.portfolio_value,
                lookback_years=req.lookback_years,
                shocks=req.shocks,
                corr_rho=req.corr_rho,
                horizon_days=req.horizon_days,
            )
            result = run_portfolio_risk(
                spec,
                include_plots=req.include_plots,
                offline=req.offline,
            )
            review = evaluate_policy(result)
            slots = build_slot_table(result, review)
            tables_md = render_deterministic_tables(result, review)
            if isinstance(result.get("artifacts"), dict):
                result["artifact_urls"] = {
                    k: _safe_artifact_url(v)
                    for k, v in result["artifacts"].items()
                    if _safe_artifact_url(v)
                }
            return JSONResponse(
                {
                    "spec": spec.model_dump(),
                    "result": result,
                    "review": review,
                    "slots": slots,
                    "deterministic_tables_md": tables_md,
                }
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=format_validation_error(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=format_validation_error(exc)) from exc
        except DataError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            _logger.exception("Unexpected error in /api/v1/risk/analyze")
            raise HTTPException(status_code=500, detail="Internal portfolio risk engine error.") from exc
        finally:
            flush_traces()

    @app.get("/api/v1/fundamentals/{ticker}")
    def fundamentals(ticker: str) -> JSONResponse:
        try:
            symbol = validate_ticker_symbol(ticker)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            data = fetch_financial_metrics(symbol)
            return JSONResponse(to_jsonable(data))
        except Exception as exc:
            _logger.warning("Fundamentals fetch failed for %s: %s", symbol, exc)
            raise HTTPException(
                status_code=503,
                detail=f"Could not fetch market fundamentals for {symbol}: {exc}",
            ) from exc
        finally:
            flush_traces()

    @app.get("/api/v1/filings")
    def list_filings() -> dict[str, Any]:
        return {"filings": _list_filing_files()}

    @app.post("/api/v1/filings/search")
    def search_filings(req: FilingSearchRequest) -> JSONResponse:
        ticker_norm: Optional[str] = None
        if req.ticker and req.ticker.strip() and req.ticker.strip().upper() != "ALL":
            try:
                ticker_norm = validate_ticker_symbol(req.ticker)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            sources = query_filings(req.query, ticker=ticker_norm, top_k=req.top_k)
            return JSONResponse({"query": req.query, "ticker": ticker_norm, "sources": sources})
        except Exception as exc:
            _logger.warning("Filing search failed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail=f"SEC 10-K search unavailable: {exc}",
            ) from exc
        finally:
            flush_traces()

    @app.post("/api/v1/filings/upload")
    async def upload_filing(file: UploadFile = File(...)) -> JSONResponse:
        raw_name = Path(file.filename or "").name
        if not raw_name or raw_name.startswith("."):
            raise HTTPException(status_code=400, detail="Invalid filename.")
        safe_name = _SAFE_FILENAME_RE.sub("_", raw_name)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_FILING_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed: .md, .txt, .pdf.",
            )

        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds the 10 MB upload limit.")

        filings_root = Path(DEFAULT_FILINGS_DIR).resolve()
        filings_root.mkdir(parents=True, exist_ok=True)
        dest = (filings_root / safe_name).resolve()
        try:
            dest.relative_to(filings_root)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid upload path.") from exc

        dest.write_bytes(content)
        try:
            chunks = ingest_filings(str(filings_root))
            ingested = True
            ingest_error: Optional[str] = None
        except Exception as exc:
            _logger.warning("Filing saved (%s) but embedding ingest failed: %s", dest.name, exc)
            chunks = 0
            ingested = False
            ingest_error = str(exc)

        return JSONResponse(
            {
                "filename": safe_name,
                "ticker": extract_ticker_from_path(str(dest)),
                "size_bytes": len(content),
                "ingested": ingested,
                "chunks_indexed": chunks,
                "ingest_error": ingest_error,
            }
        )

    @app.get("/api/v1/threads")
    def list_threads(limit: int = Query(default=25, ge=1, le=100)) -> dict[str, Any]:
        cp = get_checkpointer()
        threads = cp.list_threads(limit=limit) if hasattr(cp, "list_threads") else []
        return {"threads": _safe_json(threads)}

    @app.get("/api/v1/threads/{thread_id}/history")
    def thread_history(thread_id: str) -> dict[str, Any]:
        graph = build_alpha_graph()
        cfg = {"configurable": {"thread_id": thread_id}}
        snapshots = list(graph.get_state_history(cfg))
        if not snapshots:
            raise HTTPException(status_code=404, detail=f"No checkpoints found for thread '{thread_id}'.")
        items = []
        for snap in snapshots:
            meta = snap.metadata or {}
            vals = _serialize_state_for_ui(dict(snap.values or {}))
            items.append(
                {
                    "step": meta.get("step"),
                    "checkpoint_id": (snap.config.get("configurable") or {}).get("checkpoint_id"),
                    "source": meta.get("source"),
                    "next": list(snap.next) if snap.next else [],
                    "intent": vals.get("intent"),
                    "ticker": vals.get("ticker"),
                    "query": vals.get("query"),
                    "state": vals,
                }
            )
        return {"thread_id": thread_id, "snapshots": items}

    @app.delete("/api/v1/threads/{thread_id}")
    def delete_thread(thread_id: str) -> dict[str, Any]:
        cp = get_checkpointer()
        if hasattr(cp, "delete_thread"):
            cp.delete_thread(thread_id)
        return {"deleted": True, "thread_id": thread_id}

    @app.get("/api/v1/telemetry/traces")
    def telemetry_traces(
        trace_id: Optional[str] = Query(default=None),
        limit: int = Query(default=120, ge=1, le=500),
    ) -> dict[str, Any]:
        return _read_recent_traces(trace_id=trace_id, limit=limit)

    @app.get("/api/v1/artifacts/{rel_path:path}")
    def serve_artifact(rel_path: str) -> FileResponse:
        if ".." in rel_path or rel_path.startswith(("/", "\\")):
            raise HTTPException(status_code=400, detail="Invalid artifact path.")
        out_root = OUTPUTS_DIR.resolve()
        target = (out_root / rel_path).resolve()
        try:
            target.relative_to(out_root)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Artifact path outside allowed directory.") from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact not found.")
        if target.suffix.lower() not in ALLOWED_ARTIFACT_EXTS:
            raise HTTPException(status_code=403, detail="Artifact file type not allowed.")
        return FileResponse(target)

    @app.post("/api/v1/agent/stream")
    async def stream_agent(req: AgentRunRequest) -> StreamingResponse:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[dict[str, Any]]] = asyncio.Queue()

        def _push(item: Optional[dict[str, Any]]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def _worker() -> None:
            graph = build_alpha_graph()
            config, obs_handler = build_run_config(thread_id=req.thread_id)
            resolved_thread_id = config["configurable"]["thread_id"]
            try:
                if req.resume:
                    existing = graph.get_state(config)
                    if not existing or not existing.values:
                        _push({"event": "error", "message": f"No checkpoint found for thread '{resolved_thread_id}'."})
                        return
                    final_state = dict(existing.values)
                    graph_input: Optional[dict[str, Any]] = {"query": req.query} if req.query and existing.next else None
                else:
                    final_state = {
                        "query": req.query,
                        "intent": "unknown",
                        "ticker": "SPY",
                        "code": "",
                        "execution_output": None,
                        "error_log": None,
                        "retry_count": 0,
                        "max_retries": 3,
                        "metrics": None,
                        "chart_path": None,
                        "sources": None,
                        "risk_review": None,
                        "risk_review_count": 0,
                        "max_risk_reviews": 2,
                        "portfolio_spec": None,
                        "portfolio_result": None,
                        "portfolio_review": None,
                        "portfolio_error": None,
                        "final_report": "",
                        "messages": [],
                    }
                    graph_input = dict(final_state)

                _push({"event": "start", "thread_id": resolved_thread_id, "query": req.query})

                if graph_input is not None:
                    for event in graph.stream(graph_input, config=config):
                        for node_name, update in event.items():
                            final_state.update(update)
                            _push(
                                {
                                    "event": "node_complete",
                                    "node": node_name,
                                    "thread_id": resolved_thread_id,
                                    "summary": _summarize_node_update(node_name, update),
                                }
                            )

                telemetry = _safe_json(obs_handler.get_summary())
                _push(
                    {
                        "event": "complete",
                        "thread_id": resolved_thread_id,
                        "final_state": _serialize_state_for_ui(final_state),
                        "telemetry": telemetry,
                    }
                )
            except Exception as exc:
                _logger.exception("Error during SSE agent stream")
                _push({"event": "error", "message": str(exc)})
            finally:
                flush_traces()
                _push(None)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        async def _event_gen() -> AsyncIterator[str]:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield _sse_line(item)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return app
