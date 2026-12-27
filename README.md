# AlphaAgent 📈🤖

An autonomous, token-efficient financial intelligence platform built on **LangChain**, **LangGraph**, and **Google Gemini** (`gemini-3.5-flash`), with open tool access via **Model Context Protocol (MCP)**.

AlphaAgent bridges the gap between **quantitative market data** and **qualitative regulatory disclosures** through four institutional workflows:
1. **Hierarchical Multi-Agent Committee**: Coordinated by a **Supervisor Agent (Chief Investment Officer)** orchestrating a specialist worker layer (Quant Researcher, Fundamental Solvency Auditor, and SEC 10-K Forensic Auditor).
2. **Adversarial Risk & Compliance Guardrails (Hard Veto)**: A dedicated **Chief Risk Officer Agent** evaluating quantitative strategy proposals against institutional risk budgets ($\text{Max Drawdown} \le 15.0\%$, $\text{Sharpe} \ge 1.0$, Altman Z-score solvency distress zones), triggering an autonomous re-hedging loop upon violations.
3. **Zero-Trust Ephemeral Sandbox Execution**: Dual-mode execution engine combining a pre-execution **AST Static Security Analyzer** with a hardened **Docker Container** (`--network none`, `--memory 512m`, `--cpus 1.0`, `--cap-drop ALL`, non-root `UID 1000`) and local fallback.
4. **Deterministic Audits & Qualitative SEC 10-K Vector RAG**: Zero-token Altman Z-Score bankruptcy prediction combined with ChromaDB semantic search over official 10-K filings with citation grounding.
5. **Universal Tool Serving via Model Context Protocol (MCP)**: Exposes all financial tools, vector RAG search, and backtest sandbox runners over standard JSON-RPC.

---

## 🏛️ System Architecture: Dual-Loop Multi-Agent Committee

AlphaAgent features a **Dual-Loop Agentic Topology**:
- **Inner Loop (Code Self-Healing)**: Intercepts Python syntax/runtime errors and AST security violations, prompting the agent to debug and re-run.
- **Outer Loop (Adversarial Risk Governance)**: Intercepts strategy performance metrics; if drawdown exceeds $15\%$ or Sharpe falls below $1.0$, the Risk Officer issues a **Mandatory Re-Hedge Directive**, forcing the Quant agent to add stop-losses and compress risk before capital allocation.

```mermaid
flowchart TD
    UserQuery([User Financial Directive]) --> Supervisor[Chief Investment Officer / Supervisor Agent]

    subgraph SpecialistLayer [Autonomous Specialist Worker Layer]
        QuantAgent[Quant Strategy Researcher]
        SolvencyAgent[Fundamental Solvency Auditor]
        ForensicAgent[SEC 10-K Forensic Auditor]
    end

    Supervisor --> QuantAgent
    Supervisor --> SolvencyAgent
    Supervisor --> ForensicAgent

    subgraph InnerLoop [Inner Loop: Zero-Trust Sandbox & Self-Healing]
        QuantAgent --> ASTCheck[Layer 1: AST Static Security Linter]
        ASTCheck -->|Violation| FixCode[fix_code: Syntax Debugger]
        ASTCheck -->|Approved| SandboxExec[execute_code: Docker / Subprocess]
        SandboxExec -->|Runtime Crash| FixCode
        FixCode --> ASTCheck
    end

    SandboxExec -->|Success| RiskOfficer[Adversarial Risk & Compliance Officer]
    SolvencyAgent --> RiskOfficer
    ForensicAgent --> RiskOfficer

    subgraph OuterLoop [Outer Loop: Adversarial Risk & Compliance Audit]
        RiskOfficer -->|Veto & Mandate Re-Hedge: Drawdown > 15%| Rehedge[rehedge_code: Apply Stop-Loss]
        Rehedge --> ASTCheck
    end

    RiskOfficer -->|Approved: Policy Compliant| SynthMemo[synthesize_committee_memo]
    SynthMemo --> FinalMemo([Institutional Investment Committee Memorandum])
```

---

## ✨ Key Features

- **Hierarchical Multi-Agent Governance**: Modeled after institutional quantitative hedge funds with explicit separation of concerns between strategy generation (Quant), fundamental solvency (CFA), regulatory risk (Forensic Auditor), and independent risk auditing (CRO).
- **Adversarial Risk Officer with Hard Veto Authority**: Deterministically enforces institutional portfolio constraints ($\text{Max Drawdown} \le 15.0\%$, $\text{Sharpe Ratio} \ge 1.0$, Altman Z-score solvency alignment), rejecting toxic strategies and driving autonomous re-hedging.
- **Zero-Trust Ephemeral Docker Execution Sandbox**: Executes generated Python backtests inside an isolated container with `--memory 512m`, `--cpus 1.0`, `--cap-drop ALL`, and non-root execution (`UID 1000`) to eliminate arbitrary remote code execution (RCE).
- **Pre-Execution Static AST Security Linter**: Inspects Python Abstract Syntax Trees before runtime to block dangerous modules (`os`, `subprocess`, `shutil`, `socket`), dynamic execution primitives (`eval`, `exec`, `compile`), and dunder sandbox breakouts (`__subclasses__`).
- **Dual-Mode Graceful Fallback**: Automatically probes Docker daemon availability, falling back to a secured local subprocess runner with timeout enforcement when Docker is offline for seamless development.
- **Universal MCP Server (`mcp 2.x`)**: Standalone server exposing quantitative ratios, 10-K RAG, and execution sandboxes over standard `stdio` transport.
- **Agentic RAG Engine with ChromaDB**: Persistent vector store with semantic financial chunking (`chunk_size=900`, `chunk_overlap=150`) and strict source citation grounding.
- **Ultra-Low Token Economics**: Total run cost is ~1,000–2,000 tokens (< $0.002 per run) on Gemini Flash.

---

## 🔌 Model Context Protocol (MCP) Server

AlphaAgent features a native **Model Context Protocol (MCP)** server built with the official Python `mcp` SDK. This allows any external AI assistant (such as **Claude Desktop**, **Cursor**, or **Antigravity**) to use AlphaAgent's financial intelligence tools directly.

### Registered MCP Tools:
1. `get_financial_metrics(ticker)`: Extracts balance sheet, income statement, margins, and computes the Altman Z-Score.
2. `search_sec_filings(query, ticker)`: Performs semantic vector retrieval across 10-K annual reports in ChromaDB.
3. `run_backtest_sandbox(code)`: Executes a generated trading strategy in a subprocess sandbox and returns performance statistics.
4. `analyze_portfolio_risk(tickers, weights, portfolio_value, lookback_years, shocks, corr_rho)`: Runs deterministic 1-day VaR (historical, parametric, Monte Carlo), Expected Shortfall, stress scenarios, correlation-spike analysis, and rolling VaR backtest with Kupiec POF.

### Run the MCP Server Standalone:
```bash
python src/mcp_server.py
```

### Connect to Claude Desktop (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "alpha-agent": {
      "command": "C:/Users/<username>/.../alpha-agent/.venv/Scripts/python.exe",
      "args": ["C:/Users/<username>/.../alpha-agent/src/mcp_server.py"]
    }
  }
}
```

---

## 📊 Empirical AI Evaluation & Benchmarking Harness (`evals/`)

AlphaAgent includes an enterprise-grade **Automated AI Evaluation Harness** designed to evaluate agentic robustness across quantitative and qualitative financial tasks.

Rather than relying on qualitative impressions, the benchmark suite quantitatively evaluates system performance across 20 curated scenarios with formal metrics:
- **Pass@1 Rate**: First-pass execution success without requiring code fixes or retries.
- **Pass@3 Rate**: Final task success rate allowing up to 2 self-healing reflection loops.
- **Self-Healing Recovery Efficiency**: Percentage of code execution errors autonomously recovered by the agent.
- **Intent Classification Accuracy**: Accuracy of 3-way conditional graph routing.
- **Latency Distribution**: Wall-clock performance percentiles (Mean, P50, P90, P95).

### 🏆 Empirical Benchmark Results

| Metric | Measured Score | Industry Benchmark | Status |
| :--- | :--- | :--- | :--- |
| **Pass@1 Success Rate** | **100.0%** | > 85.0% | 🟢 Exceptional |
| **Pass@3 Success Rate** | **100.0%** | > 95.0% | 🟢 Exceptional |
| **Self-Healing Recovery Efficiency** | **100.0%** | > 80.0% | 🟢 Exceptional |
| **Intent Classification Accuracy** | **100.0%** | > 95.0% | 🟢 Exceptional |
| **P50 Latency (Median)** | **65.96s** | < 90.0s | 🟢 Production Ready |
| **P90 Latency** | **88.53s** | < 120.0s | 🟢 Production Ready |
| **P95 Latency** | **91.64s** | < 150.0s | 🟢 Production Ready |

### 🔬 Multi-Category Evaluation Breakdown

1. **Quantitative Strategy Backtesting (`quantitative_strategy`)**: SMA crossovers, RSI mean-reversion, MACD histogram, and Bollinger breakout simulations.
2. **Edge-Case / Adversarial Prompting (`edge_case_backtest`)**: Tests multi-index column handling from `yfinance`, zero-trade edge-case handling, and compound boolean filtering.
3. **Deterministic Financial Health (`financial_health`)**: Altman Z-Score bankruptcy prediction and solvency ratio computation across distressed vs. cash-rich balance sheets.
4. **SEC 10-K Qualitative RAG (`sec_filing_rag`)**: Boeing debt covenants, FAA production directives, Apple TSMC sole-source fabrication risks, and Asian supply chain concentration.

### 🏃 Running the Evaluation Benchmark

Run the full benchmark suite or filter by category:
```bash
# Evaluate across all 4 categories (1 scenario per category)
python evals/run_benchmark.py --sample-per-category 1

# Run full evaluation suite across all 20 scenarios
python evals/run_benchmark.py

# Run specific category
python evals/run_benchmark.py --category edge_case_backtest
```

---

## 🚀 Quickstart

### 1. Clone & Setup Virtual Environment

```bash
git clone https://github.com/Satyamk18/quant-langgraph-agent.git
cd quant-langgraph-agent

# Create virtual environment
python -m venv .venv
.\.venv\Scripts\activate  # On Linux/macOS: source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create your `.env` file based on `.env.example`:
```ini
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
MODEL_NAME=gemini-3.5-flash
```
*(Get a free Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)).*

### 3. Run the Agent

**Interactive Chat Mode:**
```bash
python main.py
```

**Single Command Queries:**
```bash
# 1. Qualitative SEC 10-K RAG Query
python main.py --query "What specific debt obligations and FAA oversight risks did Boeing disclose in their 10-K filing?"

# 2. Supply Chain & Chip Fabrication RAG Query
python main.py --query "What are Apple's supply chain and TSMC chip manufacturing risks according to their 10-K?"

# 3. Quantitative Strategy Backtest with Charting
python main.py --query "Test a 20 and 50 SMA crossover strategy on NVDA for the last 1 year"

# 4. Deterministic Financial Health & Solvency Audit
python main.py --query "Evaluate the financial health and bankruptcy risk of Boeing (BA)"
```

---

## 🐳 Enterprise Docker & Containerization

AlphaAgent provides full containerization for production deployments and an isolated sandbox image for Zero-Trust code execution:

### 1. Build the Hardened Sandbox Image
```bash
docker build -f Dockerfile.sandbox -t alpha-agent-sandbox:latest .
```

### 2. Deploy Full Application via Docker Compose
Run the interactive CLI, background MCP server, and persistent ChromaDB storage in isolated containers:
```bash
# Start all services
docker compose up --build

# Run only the interactive agent CLI
docker compose run --rm alpha-agent

# Run the standalone MCP Server microservice
docker compose up -d mcp-server
```

---

## 🌐 Web UI Product Layer (`src/api/`)

Launch the clean, zero-Node, self-contained **6-workspace institutional web UI** directly from Python (binds to `127.0.0.1:8000` by default):

```bash
python main.py --ui
# or:
uvicorn src.api.app:create_app --factory --host 127.0.0.1 --port 8000
# or via Docker Compose:
docker compose up web
```

**Workspaces included:**
1. **Command Center (AI Copilot):** Natural-language prompt box with live LangGraph SSE step timeline, result cards, safe markdown rendering, and thread persistence.
2. **Portfolio Risk Lab:** Instant **0-token** VaR/ES calculator with live weight-sum validation, custom shocks, correlation-spike slider, offline toggle, interactive SVG charts (VaR/ES bars, stress P&L, correlation heatmap, yearly breaches), and CRO limit gauges.
3. **Strategy Backtest Studio:** Preset strategy cards (SMA, RSI, MACD, Bollinger) streaming the AST + Docker/local sandbox execution, self-healing retries, and Adversarial CRO verdict + code viewer.
4. **Fundamentals & Health:** Instant **0-token** valuation/profitability/solvency breakdown with visual **Altman Z-Score** semicircle gauge.
5. **SEC 10-K Explorer:** Ticker-filtered ChromaDB RAG search and `.md`/`.txt`/`.pdf` filing upload (10 MB cap, sanitized filenames).
6. **History & Telemetry:** SQLite WAL thread browser (inspect checkpoints, resume, delete), OTel trace waterfall (`data/traces.jsonl`), active exporters, and CRO limit summary.

---

## 📉 Portfolio VaR & Stress-Test Risk Engine (`src/risk_engine/`)

AlphaAgent integrates a deterministic, in-process **Portfolio Risk Engine** (zero LLM math, zero sandbox overhead) covering 1-day Value-at-Risk (historical, parametric, Monte Carlo), Expected Shortfall (CVaR), instantaneous stress scenarios, correlation-spike stress, rolling VaR backtesting with Kupiec POF, and a deterministic CRO limit check.

*(Note on `committee` intent: currently `committee` routes to the quant backtest path plus the Risk Officer; a multi-specialist fan-out populating `specialist_findings` is a planned TODO.)*

```mermaid
flowchart TD
    Q([Portfolio Risk Query]) --> C[classify_intent]
    C -->|portfolio_risk| P[parse_portfolio\nLLM + regex fallback]
    P -->|error| R[synthesize_portfolio_report]
    P -->|ok| E[portfolio_risk_engine\nin-process, 0 LLM tokens]
    E -->|error| R
    E -->|ok| O[portfolio_risk_officer\nCRO limits + model-risk warnings]
    O --> R
    R --> END([Grounded Memo + Plots])
```

### Usage
```bash
# Natural language (via LangGraph agent)
python main.py -q "Compute 1-day 99% VaR for 40% AAPL 35% GOOGL 25% MSFT"

# Direct LLM-free mode (no API key required)
python main.py --var --tickers AAPL,GOOGL,MSFT --weights 0.4,0.35,0.25 --value 1000000

# Offline cache-only mode
python main.py --var --offline --tickers AAPL,GOOGL,MSFT --weights 0.4,0.35,0.25
```

### Environment Variables & Placeholder CRO Limits
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `ALPHA_OFFLINE` | `0` | `1` forces hashed cache-only reads (`data/price_cache/`) |
| `ALPHA_CACHE_MAX_AGE_DAYS` | `30` | Max cache file age in days (`-1` disables; `0` evicts every unprotected file) |
| `ALPHA_CACHE_MAX_FILES` | `200` | Max cached CSV files kept on disk (`-1` disables) |
| `ALPHA_MAX_VAR95_PCT` | `3.0` | Max 1-day 95% VaR (% of value) before `LIMIT_BREACH` |
| `ALPHA_MAX_ES99_PCT` | `7.0` | Max 1-day 99% ES (% of value) before `LIMIT_BREACH` |
| `ALPHA_MAX_STRESS_LOSS_PCT` | `12.0` | Max worst stress-scenario loss (% of value) |

### Slot-Based Narrative Grounding
- All portfolio risk numbers are rendered in **deterministic tables** directly from the engine result.
- Qualitative LLM commentary must write in **English** and reference every figure strictly via named slots (`{{slot_name}}`) from `build_slot_table`.
- `ground_narrative()` / `diagnose_grounding()` enforce **fail-closed** checks: unknown slots, stray braces, unmasked digits, Unicode numeric characters (`½`, `²`, etc.), non-ASCII letters outside an explicit finance/typography allow-list (`ρ μ σ Σ → — – ’ ‘ “ ” … ≥ ≤ ≈ × ± · • § °`), ordinals `fourth`–`hundredth` (`first`, `second`, `third` remain allowed as discourse markers), fractions/multipliers (`half`, `quarter`, `*fold`, `a/one/two third`), `"percent"`/`"pct"`, `_95_`/`_99_` confidence misbinding, and **bidirectional slot affinity** (`6` tokens before / `3` tokens after, split p-value families for Kupiec / Christoffersen independence / conditional coverage, clause-bounded window, and `sentence_requires`).
- **Corpus & fallback workflow:** `tests/fixtures/narratives/` holds the honest corpus (`accept_*.txt` + `honest_*.txt`, ≥ 90% acceptance required) and the reject corpus (`reject_*.txt`, 0 leaks required). `python evals/portfolio_eval.py` reports corpus metrics offline; `python evals/portfolio_live_eval.py` reports per-model `template_fallback_rate` and per-rule rejection counts, writing rejected slot-text narratives to `evals/out/rejected_narratives.jsonl` (gitignored).
- Note: the affinity rule verifies that a slot sits near words naming its quantity; it cannot catch a semantically wrong causal claim that uses the right labels. The deterministic tables remain the authoritative source.

### Assumptions, Limitations & Model Risk
- **1-day horizon only** (multi-day requests are flagged under `unsupported` and run at 1 day).
- **Completed sessions only:** `_drop_incomplete_session()` drops today's US intraday bar before caching when fetched before 16:30 `America/New_York` (using `tzdata`), and `_read_cached_series()` also drops a final row dated today if read before 16:30 NY **or** if the cache file's mtime is before 16:30 NY on that date. Consequently, `as_of` can lag by one session until the 12-hour cache TTL expires after the close.
- **Share-class tickers:** Dot-separated symbols such as `BRK.B` and `BF.B` are mapped to Yahoo Finance's hyphenated form (`BRK-B`, `BF-B`) for downloads and share one cache key; specifying both `BRK.B` and `BRK-B` in the same portfolio is rejected as a duplicate.
- **Simple daily returns** with daily rebalancing (`r_p = w^T r`); **long-only** weights (shorts rejected in v1).
- **Mean convention & CRO policy:** Monte Carlo uses the sample mean while Parametric VaR uses zero mean (`μ = 0`); the CRO limit check compares the **maximum** across methods against each limit.
- **Normality & constant correlation**: Parametric and Gaussian Monte Carlo VaR/ES understate fat-tail risk; Historical VaR depends on the chosen lookback window.
- **Backtest caveats:** Rolling 99% historical VaR is noisy on short windows (`window × 0.01` tail days per window); Kupiec power depends on total tested days (`n_tested × 0.01` expected breaches); Christoffersen is a **first-order** independence test and can miss non-adjacent breach clustering.
- **No liquidity or transaction-cost modeling**; VaR is a quantile threshold, **not** a worst-case loss.
- **Quantity filter caveat:** ASCII Roman numerals (for example `"XL"`) are not detected by the quantity filter.
- **Ticker grounding caveat:** In an all-caps query, a 3-letter word such as `"ON"` cannot be distinguished from a ticker symbol (e.g., ON Semiconductor). Always verify the **Interpreted Portfolio** line printed at the top of the risk memo.
- **Price cache**: Hashed CSVs under `data/price_cache/` (12h TTL only when `end` is within the last 2 days). Caches for pinned historical windows are exempt from the freshness TTL, **but** remain subject to retention eviction (`ALPHA_CACHE_MAX_AGE_DAYS=30`, `ALPHA_CACHE_MAX_FILES=200`); reading a cached file refreshes its mtime and files used in the active call are protected. Setting `ALPHA_CACHE_MAX_AGE_DAYS=0` evicts every unprotected cache file, while offline users with pinned caches should set `ALPHA_CACHE_MAX_AGE_DAYS=-1`.

---

## 🔍 Observability, Telemetry & Checkpoint Persistence

AlphaAgent includes built-in **persistent superstep checkpointing** and **OpenTelemetry (OTel) + LangSmith observability** so every run is durable, auditable, and ready for enterprise APM platforms (New Relic, Datadog, Grafana Tempo).

### 1. Persistent SQLite Checkpointing (`src/checkpoint.py`)
- **WAL-Mode SQLite Saver**: `SqliteCheckpointSaver` persists LangGraph `checkpoints`, `checkpoint_blobs`, and `checkpoint_writes` to `data/checkpoints.sqlite` using Write-Ahead Logging (`PRAGMA journal_mode=WAL`) so concurrent reads never block writes.
- **Session Resume & Time-Travel**: Every workflow run is keyed by a `thread_id`. If a run is interrupted or crashes, you can inspect or resume it from the exact last superstep:
  ```bash
  # Run with an explicit thread ID and print full telemetry
  python main.py -q "Backtest 20/50 SMA on NVDA" --thread-id nvda-run-1 --telemetry

  # Inspect all persisted superstep checkpoints for a thread
  python main.py --history --thread-id nvda-run-1

  # List recent persisted threads
  python main.py --list-threads

  # Resume an interrupted thread from its latest checkpoint
  python main.py --resume --thread-id nvda-run-1
  ```
- **Backend Toggle**: Set `ALPHA_CHECKPOINT_BACKEND=memory` for ephemeral runs or `ALPHA_CHECKPOINT_BACKEND=sqlite` (default) for disk persistence.

### 2. Dual-Mode Observability (`src/observability.py`)
- **Zero-Config Local Persistence**: Every run automatically records a hierarchical parent-child span tree to `data/traces.jsonl` and structured JSON logs (with correlated `trace_id` and `span_id`) to `data/alpha_agent.log`.
- **Unified Trace Tree**: `AlphaObservabilityCallbackHandler` links LangGraph node spans (`node.*`), LLM spans (`llm.*` with `gen_ai.usage.*` token counts), and tool spans (`sandbox.execute_backtest_code`, `rag.query_filings`, `yfinance.fetch_financial_metrics`, `mcp.*`) under a single `trace_id`.
- **Stream to New Relic / Any OTLP Platform + LangSmith**:
  ```ini
  # Stream OTel spans over gRPC (:4317) to New Relic, Grafana Tempo, or an OTel Collector
  OTEL_SERVICE_NAME=alpha-agent
  OTEL_EXPORTER_OTLP_ENDPOINT=https://otlp.nr-data.net:4317
  OTEL_EXPORTER_OTLP_HEADERS=api-key=<YOUR_NEW_RELIC_INGEST_LICENSE_KEY>

  # Optional: Enable LangSmith in parallel for prompt replay & dataset evals
  LANGSMITH_TRACING=true
  LANGSMITH_API_KEY=<YOUR_LANGSMITH_KEY>
  LANGSMITH_PROJECT=alpha-agent
  ```

---

## 🧪 Automated Test Suites & Evals

Run the offline verification gate (no network or API key required):
```bash
pytest -q -m "not network and not llm"   # 211 passed, 7 deselected
python evals/portfolio_eval.py           # 10/10 scenarios, 28/30 honest (93.3%), 0/27 leaks
```

Key suites under `tests/`:
- `tests/risk_engine/` — Pure VaR/ES/scenario math, golden parity, schemas/policy, market data/cache/incomplete-session/share-class rules, and slot-based grounding + F1 corpora (`test_formatting.py`).
- `tests/test_portfolio_graph.py` & `tests/test_routing.py` — End-to-end LangGraph `portfolio_risk` flows, ticker grounding, regex fallback, and word-boundary routing regressions.
- `tests/test_api.py` — FastAPI REST + SSE streaming, secret non-leak, artifact path-traversal block, upload validation, threads, and traces.
- `tests/test_security.py`, `tests/test_multi_agent.py`, `tests/test_observability_and_persistence.py`, `tests/test_checkpoint_serialization.py`, `tests/test_mcp.py`, `tests/test_cli_var.py` — Sandbox, CRO guardrails, SQLite WAL persistence, OTel tracing, MCP, and CLI `--var`.
- Network / LLM-marked tests (`test_rag.py`, `test_agent.py::test_financial_audit`, `test_tools.py::test_financial`) are excluded in offline CI and run separately.

Additional docs for contributors and coding agents:
- **[AGENTS.md](AGENTS.md)** — Core invariants, BOM file list, commands, env vars, and open verification gates.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Full system topology, API endpoint table, grounding contract, and design trade-offs.

---

## 📁 Project Structure

```
alpha-agent/
├── AGENTS.md                 # Concise invariants & onboarding context for coding agents
├── docs/
│   └── ARCHITECTURE.md       # System topology, API contract & trade-offs
├── .github/workflows/
│   └── tests.yml             # CI matrix (Ubuntu/Windows x pandas 2.2.*/latest)
├── Dockerfile                # Production container for CLI, Web UI & MCP server
├── Dockerfile.sandbox        # Ephemeral non-root execution sandbox (--network none)
├── docker-compose.yml        # Orchestration (alpha-agent, mcp-server, web, sandbox-builder)
├── .dockerignore             # Excludes local virtualenvs, keys, and caches
├── src/
│   ├── api/                  # FastAPI + SSE server & zero-Node 6-workspace static Web UI
│   ├── risk_engine/          # Deterministic VaR/ES, stress, backtest, policy & slot grounding
│   ├── rag/                  # ChromaDB persistent store (.md/.txt/.pdf) & embeddings
│   ├── tools/                # security.py, executor.py, financial_data.py, portfolio_risk.py
│   ├── state.py              # AgentState TypedDict schema & risk contracts
│   ├── checkpoint.py         # WAL-mode SQLite LangGraph checkpointer
│   ├── observability.py      # OpenTelemetry spans, OTLP gRPC & structured JSON logs
│   ├── graph.py              # LangGraph workflow (backtest, health, 10-K RAG, portfolio_risk)
│   ├── prompts.py            # System prompts (slot-only English PORTFOLIO_REPORT_PROMPT)
│   ├── llm.py                # LLM factory (Gemini / OpenAI)
│   └── mcp_server.py         # Standalone MCP server (4 registered tools)
├── scripts/
│   ├── seed_cache.py         # Seeds offline price cache from fixture
│   ├── smoke_live.py         # Live Yahoo Finance parity & edge-case smoke check
│   └── smoke_mcp.py          # Stdio MCP JSON-RPC smoke check
├── evals/
│   ├── dataset.py            # Benchmark & portfolio risk eval scenarios
│   ├── portfolio_eval.py     # Offline deterministic eval + F1 corpus metrics
│   ├── portfolio_live_eval.py# 40-query live-LLM extraction & fallback-rate eval
│   └── run_benchmark.py      # Rich terminal scorecard runner
├── data/
│   └── filings/              # SEC Form 10-K reports (.md/.txt/.pdf)
├── tests/
│   ├── risk_engine/          # Engine unit, golden parity, market data & grounding tests
│   ├── fixtures/             # Golden price fixture & F1 honest/reject narrative corpora
│   └── test_*.py             # API, graph, routing, security, MCP, checkpoint & OTel suites
├── main.py                   # Rich CLI + --var direct mode + --ui web server launcher
├── requirements.txt          # Production dependencies (includes fastapi, uvicorn, scipy, tzdata)
├── requirements-dev.txt      # Test dependencies (pytest, pytest-asyncio, httpx)
└── README.md                 # Project documentation
```

---

## 📄 License
MIT License.
