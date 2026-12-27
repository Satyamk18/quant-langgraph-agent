# AlphaAgent System Architecture

Reference design document reflecting the current codebase (`feature/web-ui` @ `7ea89fa`, built on `feature/portfolio-risk` @ `d609792`).

## 1. High-Level Topology

```mermaid
flowchart LR
    subgraph Clients["User & Service Interfaces"]
        WEB["Web UI (src/api/static)\n6 Zero-Node Workspaces"]
        CLI["Rich CLI (main.py)\nCopilot + --var + --ui"]
        MCP["MCP Client\n(stdio JSON-RPC)"]
    end

    subgraph API["Thin Transport Layer"]
        FAST["FastAPI + SSE (src/api/app.py)\nREST + /agent/stream + /artifacts"]
        MCPS["src/mcp_server.py\n4 Registered Tools"]
    end

    subgraph Core["LangGraph & Deterministic Core"]
        G["StateGraph (src/graph.py)\nclassify_intent"]
        RE["src/risk_engine/\nPure VaR/ES/Stress/Backtest"]
        FD["src/tools/financial_data.py\nRatios + Altman Z"]
        RAG["src/rag/vectorstore.py\nChromaDB 10-K RAG"]
        SB["src/tools/executor.py + security.py\nAST Lint + Docker Sandbox"]
    end

    subgraph Infra["Persistence & Telemetry"]
        CP["src/checkpoint.py\nSQLite WAL Checkpoints"]
        OBS["src/observability.py\nJSONL + OTLP + LangSmith"]
        CACHE["data/price_cache/\nHashed Atomic CSVs"]
    end

    WEB --> FAST
    CLI --> G
    CLI --> RE
    MCP --> MCPS
    FAST --> G
    FAST --> RE
    FAST --> FD
    FAST --> RAG
    FAST --> CP
    FAST --> OBS
    MCPS --> RE
    MCPS --> FD
    MCPS --> RAG
    MCPS --> SB
    G --> RE
    G --> FD
    G --> RAG
    G --> SB
    G --> CP
    G --> OBS
    RE --> CACHE
```

## 2. Execution Flows

| Flow | Intent / Endpoint | Engine | Safety Boundary |
|---|---|---|---|
| **Portfolio Risk (VaR & Stress)** | `portfolio_risk` / `POST /api/v1/risk/analyze` / `--var` / MCP `analyze_portfolio_risk` | `src/risk_engine/` (in-process, 0 LLM tokens) | Pydantic trust boundary, exact uppercase grounding for short/stop-word tickers, slot-based prose validator, fail-closed template fallback |
| **Financial Health** | `financial_health` / `GET /api/v1/fundamentals/{ticker}` / MCP `get_financial_metrics` | `src/tools/financial_data.py` (0 LLM tokens) | Deterministic yfinance ratios & Altman Z-Score |
| **SEC 10-K Filing Q&A** | `filing_qa` (precedence over VaR terms) / `POST /api/v1/filings/search` / MCP `search_sec_filings` | `src/rag/vectorstore.py` (ChromaDB) | Ticker-filtered semantic chunks (`.md`, `.txt`, `.pdf`) with citations |
| **Strategy Backtest** | `backtest` / `committee`* | `src/tools/executor.py` | AST static linter + non-root `--network none` Docker sandbox + self-healing & CRO veto/re-hedge loops |

*\*`committee` currently routes to the backtest + Risk Officer path; multi-specialist fan-out populating `specialist_findings` is a planned TODO.*

## 3. Portfolio Risk Engine (`src/risk_engine/`)

- **Schema boundary (`schemas.py`):** `PortfolioSpec` enforces 1–10 unique tickers (canonicalized so `BRK.B` and `BRK-B` count as duplicates), long-only weights summing to `1.0` (±`1e-6`) or `100` (±`0.01`, never silently normalized), bounded lookback (`1–15`y), ticker-keyed shocks in `[-1, 1]`, valid PSD `corr_rho`, and 1-day horizon (unsupported multi-day requests are recorded). `format_validation_error()` produces one clean line with no duplicated field prefixes, trailing hints, or Pydantic URLs.
- **Market data & cache (`market_data.py`):**
  - Maps share-class symbols via `yahoo_symbol()` (`.` → `-`) and shares one canonical cache key.
  - Hashed filenames (`SHA-256[:24].csv`) with atomic temp-file + `os.replace`.
  - 12h freshness TTL applies only when `end` is within 2 days; retention eviction uses `ALPHA_CACHE_MAX_AGE_DAYS` / `ALPHA_CACHE_MAX_FILES` with active-path `protect` and mtime refresh on pinned historical reads.
  - `_drop_incomplete_session()` drops today's US bar before `16:30 America/New_York` (`tzdata`) on **both** download write and cache read (also drops cached today-bars whose mtime is `< 16:30 NY`).
- **Pure math (`risk.py`, `scenarios.py`, `service.py`):** Single seeded Monte Carlo draw shared across 95%, 99%, and zero-mean cross-check; Historical VaR/ES; zero-mean Parametric VaR/ES; ticker-keyed stress scenarios; correlation-spike comparison; rolling no-look-ahead backtest (`.shift(1)`); Kupiec POF + Christoffersen independence & conditional coverage tests.
- **JSON safety (`serialize.py`):** `to_jsonable()` converts NumPy/date/NaN types and rejects raw `DataFrame`/`Series` so checkpoint msgpack serialization never fails.
- **Policy (`policy.py`):** Compares conservative **maximum across methods** against env-configurable limits (`WITHIN_LIMITS` / `LIMIT_BREACH`). Model-risk flags emit warnings only.
- **Slot-based grounding (`formatting.py`):**
  - All numbers render in deterministic markdown tables.
  - LLM writes English prose referencing figures solely via `{{slot_name}}` from `build_slot_table()`.
  - `diagnose_grounding()` checks: unknown slots, stray braces, digits, Unicode `N*` chars, non-ASCII letters outside finance/typography allow-list, banned ordinals/fractions/multipliers, `"percent"`/`"pct"`, `_95_`/`_99_` confidence misbinding, **bidirectional slot affinity** (6 tokens before / 3 after, clause-bounded separators/conjunctions, neutral `p-value` handling, split `kupiec` / `independence` / `conditional` families, `sentence_requires`), plus second-gate `check_narrative_grounding()`.

## 4. Web API Layer (`src/api/`)

| Method & Path | Purpose |
|---|---|
| `GET /api/v1/health` | Liveness check (`{"status": "ok"}`) |
| `GET /api/v1/status` | Safe runtime posture (`llm_configured` boolean only, never key values) |
| `POST /api/v1/risk/analyze` | Direct 0-token portfolio analysis + policy + slots + deterministic tables |
| `POST /api/v1/agent/stream` | SSE stream running `graph.stream()` in a worker thread via `asyncio.Queue` |
| `GET /api/v1/fundamentals/{ticker}` | Direct 0-token valuation, profitability, solvency & Altman Z-Score |
| `GET /api/v1/filings` | List ingested filings in `data/filings/` |
| `POST /api/v1/filings/search` | Ticker-filtered ChromaDB similarity search |
| `POST /api/v1/filings/upload` | Sanitized `.md`/`.txt`/`.pdf` upload (10 MB max) + ingest |
| `GET /api/v1/threads` | List persisted SQLite WAL threads |
| `GET /api/v1/threads/{id}/history` | Serialized superstep checkpoint snapshots |
| `DELETE /api/v1/threads/{id}` | Delete persisted thread |
| `GET /api/v1/telemetry/traces` | Read recent OTel spans from `data/traces.jsonl` |
| `GET /api/v1/artifacts/{path}` | Containment-checked static server restricted to `outputs/` allow-listed extensions |

**Frontend (`src/api/static/`):** Self-contained, zero-Node, zero-CDN ES6 + CSS design system with native SVG charts (`charts.js`), strict HTML-escaped markdown rendering (`renderMarkdownSafe`), dark/light theme toggle, `Ctrl+K` quick ticker modal, and 6 workspaces (Command Center, Portfolio Risk Lab, Backtest Studio, Fundamentals & Health, SEC 10-K Explorer, History & Telemetry).

## 5. Persistence, Observability & Deployment

- **SQLite WAL checkpointer (`src/checkpoint.py`):** Persists supersteps in `data/checkpoints.sqlite` (`journal_mode=WAL`). `list_threads()` and `delete_thread()` power both CLI and Web UI.
- **Observability (`src/observability.py`):** Always writes local spans (`data/traces.jsonl`) and JSON logs (`data/alpha_agent.log`). Optional dual export via OTLP gRPC (`OTEL_EXPORTER_OTLP_ENDPOINT`) and LangSmith (`LANGSMITH_TRACING=true`).
- **Docker Compose (`docker-compose.yml`):** Services `alpha-agent`, `mcp-server`, `web` (`127.0.0.1:8000:8000`), and `sandbox-builder` (`Dockerfile.sandbox`). Note: `Dockerfile` intentionally excludes `scripts/` and `tests/fixtures/`; mount them read-only when running container verification checks.

## 6. Key Trade-offs
- **In-process risk engine vs. sandbox:** Trusted deterministic math runs in-process (fast, zero container overhead); only LLM-generated strategy scripts run through AST + Docker sandboxing.
- **Fail-closed slot grounding vs. free prose:** Eliminates fabricated/mislabelled risk numbers at the cost of occasional template fallback when an LLM writes creative phrasing outside `_SLOT_AFFINITY`.
- **Zero-Node UI vs. React:** Immediate single-command Python launch and offline/air-gapped reliability while keeping the FastAPI REST/SSE contract ready for a future React swap.
- **SQLite WAL vs. Postgres:** Zero-infrastructure single-host concurrency; scaling to multi-replica writers requires swapping to a Postgres checkpointer.
