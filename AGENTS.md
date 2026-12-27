# AGENTS.md — AlphaAgent Development Context

Concise working context for coding agents and future maintainers. Read this before editing code.

## Core Invariants (Do Not Break)
1. **Numbers are computed, never generated.** The LLM routes, extracts specs, and writes qualitative prose using `{{slot_name}}` placeholders only. All math and CRO verdicts run in deterministic Python (`src/risk_engine/`, `src/tools/financial_data.py`).
2. **Fail closed.** On uncertain LLM extraction, ticker grounding, validation, or narrative grounding, return a single-line clarification message or fall back to the verified deterministic template (`render_template_report`).
3. **Zero duplicated logic in `src/api/`.** The FastAPI layer only validates HTTP requests, invokes existing `src/` functions, streams `graph.stream()` over SSE, and serves sanitized artifacts.
4. **Never modify `tests/risk_engine/test_golden_parity.py`** or loosen `ground_narrative()` / `diagnose_grounding()` to make a test pass. Fix keyword data or narrative wording instead.
5. **Preserve UTF-8 BOM (`EF BB BF`)** when editing BOM-prefixed files: `requirements.txt`, `main.py`, `src/mcp_server.py`, `src/tools/financial_data.py`, `src/rag/vectorstore.py`, `tests/test_mcp.py`, `tests/test_tools.py`, `evals/dataset.py`, `.gitignore`, `.env.example`. New files must be plain UTF-8 without BOM.
6. **Windows + Linux compatible.** Use `pathlib` / `os.path`; avoid POSIX-only calls. In PowerShell 5.1, chain commands with `;` (not `&&`).
7. **JSON-safe LangGraph state only.** Everything persisted through `SqliteCheckpointSaver` must pass `to_jsonable()` (no raw `numpy` scalars, `DataFrame`, or `Timestamp`).
8. **Resource caps are immutable.** `seed=42`, `mc_simulations=500_000`, `backtest_window=250` live in `RiskRunOptions` — never expose them to LLM control.
9. **Security boundaries.** Never return `.env` secrets via API; keep `outputs/` artifact path-traversal containment; sanitize uploaded filing names (`.md`/`.txt`/`.pdf`, 10 MB max); escape HTML before markdown rendering in `src/api/static/app.js`; never execute untrusted strategy code outside AST lint + Docker/local sandbox.

## Quick Commands
```powershell
# Offline test gate (run before every push)
$env:DISABLE_DOCKER_SANDBOX='1'
.\.venv\Scripts\python.exe -m pytest -q -m "not network and not llm"
.\.venv\Scripts\python.exe evals/portfolio_eval.py

# Seed offline cache & launch zero-Node Web UI (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe scripts/seed_cache.py
.\.venv\Scripts\python.exe main.py --ui

# Direct LLM-free VaR CLI
.\.venv\Scripts\python.exe main.py --var --offline --tickers AAPL,GOOGL,MSFT --weights 0.4,0.35,0.25

# Live / container verification scripts (outside offline sandbox)
.\.venv\Scripts\python.exe scripts/smoke_live.py         # live Yahoo Finance (run twice)
.\.venv\Scripts\python.exe scripts/smoke_mcp.py          # MCP stdio JSON-RPC check
.\.venv\Scripts\python.exe evals/portfolio_live_eval.py  # 40-query live-LLM eval (exits 2 if no API key)
```

## Repo Map
- `src/graph.py` — LangGraph workflow (`classify_intent` + backtest/RAG/health/portfolio_risk branches).
- `src/state.py` — `AgentState` TypedDict (optional `portfolio_*` keys keep legacy checkpoints resumable).
- `src/prompts.py` — System prompts (including slot-only English `PORTFOLIO_REPORT_PROMPT`).
- `src/risk_engine/` — Vendored pure engine (`risk.py`, `scenarios.py`), `market_data.py` (Yahoo `.`→`-` mapping, hashed cache, TTL/retention, incomplete NY session drop on write & read), `schemas.py` (`PortfolioSpec`, `format_validation_error`), `service.py` (optional `offline` kwarg), `policy.py`, `formatting.py` (`build_slot_table`, bidirectional `_SLOT_AFFINITY`, `diagnose_grounding`), `serialize.py`, `plots.py`.
- `src/api/` — FastAPI + SSE server (`app.py`, `schemas.py`) and zero-Node, zero-CDN static frontend (`static/index.html`, `styles.css`, `charts.js`, `app.js`).
- `src/checkpoint.py` — Thread-safe WAL-mode `SqliteCheckpointSaver`.
- `src/observability.py` — Local JSONL traces (`data/traces.jsonl`), structured logs (`data/alpha_agent.log`), optional OTLP gRPC & LangSmith.
- `src/tools/` — `financial_data.py`, `executor.py`, `security.py`, `portfolio_risk.py`.
- `src/rag/` — `embeddings.py`, `vectorstore.py` (`.md`/`.txt`/`.pdf` via `pypdf`).
- `src/mcp_server.py` — Standalone stdio MCP server exposing 4 tools (plots off on `analyze_portfolio_risk`).
- `scripts/` — `seed_cache.py`, `smoke_live.py`, `smoke_mcp.py` (not baked into Docker image; mount read-only for container checks).
- `evals/` — `portfolio_eval.py` (offline + F1 corpora), `portfolio_live_eval.py` (40-query gold set; rejected narratives saved to gitignored `evals/out/rejected_narratives.jsonl`).
- `tests/fixtures/narratives/` — `accept_01..10.txt` (7 restored byte-identical from `ac548d7`), `honest_01..20.txt` (≥ 90% acceptance gate), `reject_01..27.txt` (0 leaks gate).

## Key Environment Variables
| Variable | Default | Notes |
|---|---|---|
| `ALPHA_OFFLINE` | `0` | `1` forces cache-only reads in `data/price_cache/` |
| `ALPHA_CACHE_MAX_AGE_DAYS` | `30` | `-1` disables age eviction; `0` evicts all unprotected files |
| `ALPHA_CACHE_MAX_FILES` | `200` | `-1` disables count eviction |
| `ALPHA_MAX_VAR95_PCT` / `ES99_PCT` / `STRESS_LOSS_PCT` | `3.0` / `7.0` / `12.0` | Placeholder CRO limits (confirm with risk owner) |
| `ALPHA_REQUIRE_DOCKER_SANDBOX` | `0` | `1` fails closed if Docker is unavailable |
| `ALPHA_CHECKPOINT_BACKEND` / `ALPHA_CHECKPOINT_DB` | `sqlite` / `data/checkpoints.sqlite` | `memory` for ephemeral runs |
| `ALPHA_CORS_ORIGINS` | localhost `8000`/`5173` | Comma-separated allow-list for `src/api/` |

## Current Branch State & Verified Baseline
- **`feature/portfolio-risk`** (pushed at `d609792`): `204` offline tests green, `10/10` eval, `28/30` honest (`93.3%`), `0/27` reject leaks.
- **`feature/web-ui`** (pushed at `7ea89fa`, branched off `feature/portfolio-risk`): adds FastAPI + SSE backend + 6-workspace Web UI + PDF filing ingestion + `--ui` CLI + `docker-compose.yml` `web` service + `tests/test_api.py`. **`211 passed, 7 deselected`** offline; live browser verified at `http://127.0.0.1:8000`.
- **Note:** `node`/`npm` are **not** installed on this Windows machine — keep frontend zero-Node unless Node LTS is installed intentionally.

## Open Verification Gates (Not Yet Run Against Live Services)
1. **G3 (`scripts/smoke_live.py`):** Live Yahoo Finance parity & edge cases (blocked in sandbox).
2. **G4 (`evals/portfolio_live_eval.py`):** Real Gemini/OpenAI extraction accuracy & real `template_fallback_rate` (blocked in sandbox).
3. **G5 (Docker Compose):** `docker compose build` + bind-mounted `seed_cache.py` / `smoke_mcp.py` + `ALPHA_OFFLINE=1` container run.
4. **G6 (CI Matrix):** `.github/workflows/tests.yml` (`ubuntu-latest`/`windows-latest` × `pandas` `2.2.*`/`latest`; local venv runs `pandas 3.0.6`).

## Known v1 Limitations (Documented, Intentional)
- `committee` intent routes to backtest + Risk Officer (`specialist_findings` fan-out is a TODO).
- All-caps 3-letter English words (e.g. `"ON"`) cannot be distinguished from tickers (safeguarded by the **Interpreted Portfolio** line).
- ASCII Roman numerals (e.g. `"XL"`) are not caught by the quantity filter.
- Christoffersen test is first-order only (misses non-adjacent breach clustering).
- `as_of` can lag one session until the 12h cache TTL expires after close.
- Slot affinity checks label proximity, not causal accuracy; deterministic tables are authoritative.
