"""
AlphaAgent Evaluation Benchmark Dataset.
Contains 20 curated scenarios across 4 categories to statistically measure:
1. Pass@1 Success Rate (first-try generation)
2. Pass@3 Success Rate (post self-healing)
3. Self-Healing Recovery Efficiency
4. Latency Distribution (P50, P90, P95)
5. RAG Grounding & Citation Accuracy
"""

from typing import List, Dict, Any

BENCHMARK_SCENARIOS: List[Dict[str, Any]] = [
    # ==================== CATEGORY 1: QUANTITATIVE STRATEGIES (Standard) ====================
    {
        "id": "quant_sma_crossover",
        "category": "quantitative_strategy",
        "query": "Test a 20 and 50 SMA crossover strategy on NVDA for the last 1 year",
        "expected_intent": "backtest",
        "expected_ticker": "NVDA",
        "description": "Standard two-moving-average trend-following crossover."
    },
    {
        "id": "quant_rsi_mean_reversion",
        "category": "quantitative_strategy",
        "query": "Backtest an RSI oversold (<30) buy and overbought (>70) sell strategy on AAPL for the last 2 years",
        "expected_intent": "backtest",
        "expected_ticker": "AAPL",
        "description": "Mean-reversion momentum strategy using 14-day RSI."
    },
    {
        "id": "quant_macd_momentum",
        "category": "quantitative_strategy",
        "query": "Simulate a MACD histogram crossover strategy on MSFT using 2 years of daily data",
        "expected_intent": "backtest",
        "expected_ticker": "MSFT",
        "description": "Exponential moving average convergence/divergence momentum."
    },
    {
        "id": "quant_bollinger_breakout",
        "category": "quantitative_strategy",
        "query": "Test a Bollinger Bands breakout strategy on TSLA: buy when price breaks above upper band, exit below middle band",
        "expected_intent": "backtest",
        "expected_ticker": "TSLA",
        "description": "Volatility band expansion strategy."
    },
    {
        "id": "quant_dual_ema",
        "category": "quantitative_strategy",
        "query": "Backtest a 9 and 21 Exponential Moving Average (EMA) golden cross on SPY over the last 18 months",
        "expected_intent": "backtest",
        "expected_ticker": "SPY",
        "description": "Fast-moving exponential trend strategy on benchmark index."
    },

    # ==================== CATEGORY 2: EDGE-CASE / ADVERSARIAL BACKTESTS (Tests Self-Healing) ====================
    {
        "id": "edge_multi_index_columns",
        "category": "edge_case_backtest",
        "query": "Run a backtest for GOOGL comparing 50-day volume-weighted average price (VWAP) against close with multi-period metrics",
        "expected_intent": "backtest",
        "expected_ticker": "GOOGL",
        "description": "Tests multi-index column flattening from yfinance downloads."
    },
    {
        "id": "edge_zero_trades_protection",
        "category": "edge_case_backtest",
        "query": "Test an extreme RSI strategy on AMZN buying only when RSI is below 10 and selling when RSI is above 95",
        "expected_intent": "backtest",
        "expected_ticker": "AMZN",
        "description": "High probability of zero trades; tests zero-division safeguards in Sharpe ratio calculation."
    },
    {
        "id": "edge_stop_loss_logic",
        "category": "edge_case_backtest",
        "query": "Backtest a 50 SMA trend strategy on META with a strict 5% trailing stop-loss",
        "expected_intent": "backtest",
        "expected_ticker": "META",
        "description": "Stateful path-dependent stop-loss simulation."
    },
    {
        "id": "edge_short_history",
        "category": "edge_case_backtest",
        "query": "Test a 5-day and 10-day moving average crossover on ARM with daily returns",
        "expected_intent": "backtest",
        "expected_ticker": "ARM",
        "description": "Recently listed IPO with shorter historical price horizon."
    },
    {
        "id": "edge_complex_filter",
        "category": "edge_case_backtest",
        "query": "Backtest buying AMD when price is above 200 SMA AND 14-day RSI is between 40 and 60, exit when price drops below 50 SMA",
        "expected_intent": "backtest",
        "expected_ticker": "AMD",
        "description": "Multi-conditional compound boolean filtering in pandas."
    },

    # ==================== CATEGORY 3: DETERMINISTIC FINANCIAL HEALTH AUDITS ====================
    {
        "id": "health_boeing_distress",
        "category": "financial_health",
        "query": "Evaluate the financial health, solvency ratios, and bankruptcy risk of Boeing (BA)",
        "expected_intent": "financial_health",
        "expected_ticker": "BA",
        "description": "High debt, low margin industrials test case (Altman Z in Distress Zone)."
    },
    {
        "id": "health_microsoft_cash",
        "category": "financial_health",
        "query": "Audit the balance sheet strength, cash reserves, and Altman Z-score of Microsoft (MSFT)",
        "expected_intent": "financial_health",
        "expected_ticker": "MSFT",
        "description": "High cash, strong operating margins software benchmark."
    },
    {
        "id": "health_apple_solvency",
        "category": "financial_health",
        "query": "Check Apple (AAPL) debt-to-equity, current ratio, and capital return health",
        "expected_intent": "financial_health",
        "expected_ticker": "AAPL",
        "description": "Massive share repurchase program and net-cash-neutral policy."
    },
    {
        "id": "health_tesla_margins",
        "category": "financial_health",
        "query": "Analyze Tesla (TSLA) valuation ratios, operating margins, and Altman Z-score",
        "expected_intent": "financial_health",
        "expected_ticker": "TSLA",
        "description": "High valuation multiples and volatile automotive margins."
    },
    {
        "id": "health_nvidia_growth",
        "category": "financial_health",
        "query": "Assess financial health and balance sheet liquidity of Nvidia (NVDA)",
        "expected_intent": "financial_health",
        "expected_ticker": "NVDA",
        "description": "Hyper-growth semiconductor balance sheet with high gross margins."
    },

    # ==================== CATEGORY 4: QUALITATIVE SEC 10-K RAG RETRIEVAL ====================
    {
        "id": "rag_boeing_debt_risks",
        "category": "sec_filing_rag",
        "query": "What specific debt obligations and credit rating downgrade risks did Boeing disclose in their 10-K filing?",
        "expected_intent": "filing_qa",
        "expected_ticker": "BA",
        "description": "Retrieves Boeing 10-K debt covenant constraints and S&P/Moody's ratings risks."
    },
    {
        "id": "rag_boeing_faa_oversight",
        "category": "sec_filing_rag",
        "query": "What operational challenges and FAA quality directives on the 737 MAX were detailed in Boeing's 10-K?",
        "expected_intent": "filing_qa",
        "expected_ticker": "BA",
        "description": "Retrieves FAA production cap disclosures following the door-plug incident."
    },
    {
        "id": "rag_apple_tsmc_dependency",
        "category": "sec_filing_rag",
        "query": "What are Apple's single-source semiconductor fabrication risks with TSMC according to their 10-K?",
        "expected_intent": "filing_qa",
        "expected_ticker": "AAPL",
        "description": "Retrieves Apple 10-K disclosures regarding sole-source TSMC chip fabrication."
    },
    {
        "id": "rag_apple_supply_chain_geography",
        "category": "sec_filing_rag",
        "query": "What geographic concentration risks in Asia and lean inventory vulnerabilities did Apple disclose in their 10-K?",
        "expected_intent": "filing_qa",
        "expected_ticker": "AAPL",
        "description": "Retrieves Asian outsourced manufacturing and lean inventory stockout risks."
    },
    {
        "id": "rag_apple_ai_competition",
        "category": "sec_filing_rag",
        "query": "What disclosures did Apple make regarding generative artificial intelligence development risks in their 10-K?",
        "expected_intent": "filing_qa",
        "expected_ticker": "AAPL",
        "description": "Retrieves Apple Intelligence investments and rapid technological transition disclosures."
    }
]

# ==================== CATEGORY 5: PORTFOLIO RISK (Deterministic Offline Suite) ====================
PORTFOLIO_RISK_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "pf_var_3asset_pct",
        "category": "portfolio_risk",
        "query": "Compute 1-day 99% VaR for 40% AAPL 35% GOOGL 25% MSFT",
        "expected_intent": "portfolio_risk",
        "expected_tickers": ["AAPL", "GOOGL", "MSFT"],
        "expected_weights": [0.40, 0.35, 0.25],
    },
    {
        "id": "pf_var_equal_default",
        "category": "portfolio_risk",
        "query": "Value at risk for AAPL, GOOGL, MSFT",
        "expected_intent": "portfolio_risk",
        "expected_tickers": ["AAPL", "GOOGL", "MSFT"],
        "expected_weights": None,
    },
    {
        "id": "pf_es_two_asset",
        "category": "portfolio_risk",
        "query": "What is the expected shortfall of 60% AAPL 40% MSFT?",
        "expected_intent": "portfolio_risk",
        "expected_tickers": ["AAPL", "MSFT"],
        "expected_weights": [0.60, 0.40],
    },
    {
        "id": "pf_stress_two_asset",
        "category": "portfolio_risk",
        "query": "Run a stress test on my portfolio of AAPL and MSFT",
        "expected_intent": "portfolio_risk",
        "expected_tickers": ["AAPL", "MSFT"],
        "expected_weights": None,
    },
    {
        "id": "pf_corr_spike",
        "category": "portfolio_risk",
        "query": "Correlation spike analysis for 50% AAPL 50% GOOGL",
        "expected_intent": "portfolio_risk",
        "expected_tickers": ["AAPL", "GOOGL"],
        "expected_weights": [0.50, 0.50],
    },
    {
        "id": "pf_single_asset_var",
        "category": "portfolio_risk",
        "query": "Compute 1-day VaR for AAPL",
        "expected_intent": "portfolio_risk",
        "expected_tickers": ["AAPL"],
        "expected_weights": None,
    },
    {
        "id": "pf_full_params_extraction",
        "category": "portfolio_risk",
        "query": "VaR for $2,500,000 in 60% AAPL 40% MSFT over 3 years with AAPL -12% shock and rho 0.90",
        "expected_intent": "portfolio_risk",
        "expected_tickers": ["AAPL", "MSFT"],
        "expected_weights": [0.60, 0.40],
        "expected_value": 2_500_000.0,
        "expected_lookback_years": 3,
        "expected_shocks": {"AAPL": -0.12},
        "expected_corr_rho": 0.90,
    },
    {
        "id": "pf_reject_bad_weights_no_silent_drop",
        "category": "portfolio_risk",
        "query": "VaR for AAPL and MSFT weights 70 and 20",
        "expected_intent": "portfolio_risk",
        "llm_extraction_raw": '{"tickers": ["AAPL", "MSFT"], "weights": [70, 20]}',
        "expect_error": True,
    },
    {
        "id": "pf_reject_hallucinated_ticker",
        "category": "portfolio_risk",
        "query": "VaR of my holdings in Apple?",
        "expected_intent": "portfolio_risk",
        "llm_extraction_raw": '{"tickers": ["AAPL", "TSLA"]}',
        "expect_error": True,
    },
    {
        "id": "pf_regex_fallback_confidence_pct",
        "category": "portfolio_risk",
        "query": "95% confidence VaR for 40% AAPL and 60% MSFT",
        "expected_intent": "portfolio_risk",
        "llm_extraction_raw": "not valid json",
        "expected_tickers": ["AAPL", "MSFT"],
        "expected_weights": [0.40, 0.60],
    },
]
