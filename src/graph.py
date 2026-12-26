import re
import json
import uuid
from typing import Dict, Any, Literal, Optional, List, Tuple
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.base import BaseCheckpointSaver
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from src.state import AgentState, RiskReview, SpecialistFindings
from src.llm import get_llm
from src.checkpoint import get_checkpointer
from src.observability import (
    AlphaObservabilityCallbackHandler,
    get_logger,
)
from src.prompts import (
    INTENT_SYSTEM_PROMPT,
    CODE_GEN_SYSTEM_PROMPT,
    CODE_FIX_SYSTEM_PROMPT,
    STRATEGY_SYNTHESIS_PROMPT,
    HEALTH_SYNTHESIS_PROMPT,
    FILING_RAG_PROMPT,
    ADVERSARIAL_RISK_PROMPT,
    QUANT_REHEDGE_PROMPT,
    COMMITTEE_SYNTHESIS_PROMPT,
    PORTFOLIO_EXTRACTION_PROMPT,
    PORTFOLIO_REPORT_PROMPT,
)
from src.risk_engine.formatting import (
    build_facts_block,
    ground_narrative,
    render_deterministic_tables,
    render_template_report,
)
from src.risk_engine.market_data import DataError
from src.risk_engine.policy import evaluate_policy
from src.risk_engine.schemas import PortfolioSpec, format_validation_error, validate_ticker_symbol
from src.tools.financial_data import fetch_financial_metrics
from src.tools.executor import execute_backtest_code
from src.tools.portfolio_risk import run_portfolio_risk
from src.rag.vectorstore import query_filings

_logger = get_logger("graph")

def extract_text_content(content: Any) -> str:
    """Extracts raw text string from LLM response (handles both string and list format)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join([part.get("text", "") if isinstance(part, dict) else str(part) for part in content]).strip()
    return str(content).strip()

def clean_python_code(raw_code: str) -> str:
    """Strips markdown code fences from LLM response."""
    cleaned = raw_code.strip()
    match = re.search(r"```(?:python)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if match:
        return match.group(1).strip()
    return cleaned

def parse_percentage_or_float(val: Any) -> Optional[float]:
    """Safely extracts numeric float from strings like '-18.4%' or numbers."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        cleaned = val.replace("%", "").strip()
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None

# ==================== NODE DEFINITIONS ====================

_ALLOWED_INTENTS = {
    "backtest",
    "financial_health",
    "filing_qa",
    "committee",
    "portfolio_risk",
}
_FILING_KEYWORDS = [
    "10-k", "filing", "risk factor", "disclose", "annual report",
    "supply chain", "footnote", "faa", "why is", "qualitative",
]
_COMMITTEE_RE = re.compile(
    r"\b(committee|comprehensive|full review|mandates?|cio)\b", re.IGNORECASE
)
_STRONG_PORTFOLIO_RE = re.compile(
    r"\b(value[- ]at[- ]risk|var|c?var|expected shortfall|correlation (spike|shock|stress)|kupiec)\b",
    re.IGNORECASE,
)
_WEAK_PORTFOLIO_RE = re.compile(
    r"\b(stress[- ]?tests?|stress[- ]?testing|scenario analysis|portfolio risk|var backtest|risk of my (portfolio|holdings))\b",
    re.IGNORECASE,
)
_PORTFOLIO_CONTEXT_RE = re.compile(
    r"\b(portfolio|holdings|positions|allocation|weights?)\b|\d+(\.\d+)?\s*%\s*[A-Z]{1,5}\b",
    re.IGNORECASE,
)
_STRATEGY_RE = re.compile(
    r"\b(sma|ema|rsi|macd|bollinger|crossover|moving average|strategy|backtest)\b",
    re.IGNORECASE,
)
_PORTFOLIO_STOP_WORDS = {
    "VAR", "CVAR", "ES", "USD", "THE", "AND", "FOR", "MY", "OF", "ON", "A", "I",
    "PORTFOLIO", "RISK", "STRESS", "TEST", "TESTING", "VALUE", "AT", "IN", "TO",
    "WITH", "BY", "IS", "OR", "AN", "ALL", "RUN", "WHAT", "COMPUTE", "CHECK",
    "GET", "SHOW", "ME", "EXPECTED", "SHORTFALL", "CORRELATION", "SPIKE", "SHOCK",
    "SCENARIO", "ANALYSIS", "BACKTEST", "KUPIEC", "DAY", "ONE", "TECH", "HOLDINGS",
    "HOLDING", "ALLOCATION", "WEIGHT", "WEIGHTS", "YEAR", "YEARS", "LOOKBACK",
    "STOCK", "STOCKS", "CRO", "CIO", "HISTORICAL", "PARAMETRIC", "MONTE", "CARLO",
    "MC", "PCT", "PERCENT", "CALCULATE", "ESTIMATE", "EVALUATE", "MEASURE", "REPORT",
    "FROM", "USING", "ITS", "OUR", "THIS", "THAT", "CAN", "HOW", "DO", "PLEASE",
    "TODAY", "DAILY", "CONFIDENCE", "CONF", "LEVEL", "LEVELS", "HORIZON", "DAYS",
    "MONTH", "MONTHS", "RETURN", "RETURNS", "LOSS", "LOSSES", "PERCENTILE",
    "QUANTILE", "TAIL", "DRAWDOWN", "LIMIT", "LIMITS", "IF", "HOLD", "THEM",
    "BUY", "SELL", "STOP", "NEED", "WANT", "HAVE", "INTO", "OVER", "MORE", "THAN",
    "JUST", "ONLY", "BOTH", "EACH", "SOME", "WHEN", "YOUR", "THEIR", "GIVE", "FIND",
    "ARE", "BE", "DOES", "DID", "WILL", "WOULD", "SHOULD", "COULD", "WE", "YOU",
    "IT", "NO", "NOT", "YES", "UP", "DOWN", "OUT", "OFF", "SO", "AS", "ABOUT",
    "BETWEEN", "THROUGH", "DURING", "BEFORE", "AFTER", "UNDER", "AGAIN", "THEN",
    "ONCE", "HERE", "THERE", "WHERE", "WHY", "ANY", "FEW", "MOST", "OTHER", "SUCH",
    "OWN", "SAME", "VERY", "NOW", "ALSO", "TWO", "THREE", "FIVE", "TEN", "MILLION",
    "THOUSAND", "BILLION", "DOLLAR", "DOLLARS", "EQUITY", "EQUITIES", "SHARES",
}

_PAIRED_TICKER_DENYLIST = {
    "VAR", "CVAR", "ES", "CI", "CONF", "CONFIDENCE",
    "PERCENTILE", "QUANTILE", "TAIL", "LEVEL",
}

_CONFIDENCE_PCT_FOLLOW_RE = re.compile(
    r"^\s*(?:confidence|conf\.?|var|c?var|es|expected shortfall|percentile|quantile|tail|interval|ci)\b",
    re.IGNORECASE,
)

_COMPANY_NAME_TO_TICKER: Dict[str, List[str]] = {
    "AAPL": ["apple"],
    "GOOGL": ["alphabet", "google"],
    "GOOG": ["alphabet", "google"],
    "MSFT": ["microsoft"],
    "AMZN": ["amazon"],
    "META": ["meta", "facebook"],
    "NVDA": ["nvidia"],
    "TSLA": ["tesla"],
    "AVGO": ["broadcom"],
    "ORCL": ["oracle"],
    "CRM": ["salesforce"],
    "ADBE": ["adobe"],
    "INTC": ["intel"],
    "AMD": ["advanced micro devices", "amd"],
    "NFLX": ["netflix"],
    "CSCO": ["cisco"],
    "IBM": ["ibm"],
    "QCOM": ["qualcomm"],
    "JPM": ["jpmorgan", "jp morgan", "chase"],
    "BAC": ["bank of america"],
    "GS": ["goldman sachs", "goldman"],
    "MS": ["morgan stanley"],
    "WFC": ["wells fargo"],
    "BRK-B": ["berkshire", "berkshire hathaway"],
    "V": ["visa"],
    "MA": ["mastercard"],
    "JNJ": ["johnson & johnson", "johnson and johnson"],
    "UNH": ["unitedhealth"],
    "PFE": ["pfizer"],
    "LLY": ["eli lilly", "lilly"],
    "PG": ["procter", "p&g"],
    "KO": ["coca-cola", "coke"],
    "PEP": ["pepsico", "pepsi"],
    "WMT": ["walmart"],
    "COST": ["costco"],
    "HD": ["home depot"],
    "DIS": ["disney"],
    "XOM": ["exxon", "exxonmobil"],
    "CVX": ["chevron"],
    "CAT": ["caterpillar"],
    "BA": ["boeing"],
    "SPY": ["s&p 500", "s&p", "sp500"],
    "QQQ": ["nasdaq 100", "nasdaq-100", "qqq"],
    "IWM": ["russell 2000"],
    "TLT": ["treasury", "treasuries"],
    "GLD": ["gold"],
}


def _is_ticker_grounded_in_query(ticker: str, query: str) -> bool:
    """Returns True only if `ticker` is grounded in `query`.

    Symbols of <= 3 characters or in `_PORTFOLIO_STOP_WORDS` must appear uppercase
    exactly as typed (prevents English words like 'on', 'all', 'it', 'a' from
    passing), unless grounded via `_COMPANY_NAME_TO_TICKER`.
    """
    sym = ticker.upper()
    if len(sym) <= 3 or sym in _PORTFOLIO_STOP_WORDS:
        exact_pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(sym)}(?![A-Za-z0-9])")
        if exact_pattern.search(query):
            return True
    else:
        ci_pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(sym)}(?![A-Za-z0-9])", re.IGNORECASE)
        if ci_pattern.search(query):
            return True

    q_low = query.lower()
    for alias in _COMPANY_NAME_TO_TICKER.get(sym, []):
        alias_pattern = re.compile(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])")
        if alias_pattern.search(q_low):
            return True
    return False


def is_portfolio_risk_query(q: str) -> bool:
    """Deterministic override detecting portfolio VaR / ES / stress-test queries."""
    if any(k in q.lower() for k in _FILING_KEYWORDS):
        return False
    if _STRONG_PORTFOLIO_RE.search(q):
        return True
    if _WEAK_PORTFOLIO_RE.search(q):
        return bool(_PORTFOLIO_CONTEXT_RE.search(q)) and not _STRATEGY_RE.search(q)
    return False


def classify_intent_node(
    state: AgentState, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """
    Chief Investment Officer (Supervisor) triage:
    Classifies user query intent into backtest, financial_health, filing_qa, committee, or portfolio_risk.
    """
    llm = get_llm(temperature=0.0)
    messages = [
        SystemMessage(content=INTENT_SYSTEM_PROMPT),
        HumanMessage(content=f"User Query: {state['query']}")
    ]
    response = llm.invoke(messages, config=config)
    content = extract_text_content(response.content)
    
    intent = "backtest"
    ticker = "SPY"
    try:
        json_match = re.search(r"\{.*?\}", content, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            candidate = data.get("intent", "backtest")
            intent = candidate if candidate in _ALLOWED_INTENTS else "backtest"
            raw_ticker = data.get("ticker", "SPY")
            if isinstance(raw_ticker, str) and raw_ticker.strip():
                ticker = raw_ticker.strip().upper()
    except Exception:
        pass
        
    # Heuristic fallback safety
    q = state["query"].lower()
    if _COMMITTEE_RE.search(q):
        intent = "committee"
    elif any(w in q for w in _FILING_KEYWORDS):
        intent = "filing_qa"
    elif any(w in q for w in ["balance sheet", "health", "debt to equity", "solvency", "pe ratio", "ratios", "altman"]):
        intent = "financial_health"

    # Portfolio VaR / stress-test override (never overrides filing_qa per V4)
    if is_portfolio_risk_query(state["query"]):
        intent = "portfolio_risk"

    _logger.info(
        "Classified query intent",
        extra={"node": "classify_intent", "intent": intent, "ticker": ticker},
    )
        
    return {
        "intent": intent,
        "ticker": ticker,
        "retry_count": state.get("retry_count", 0),
        "max_retries": state.get("max_retries", 3),
        "risk_review_count": state.get("risk_review_count", 0),
        "max_risk_reviews": state.get("max_risk_reviews", 2)
    }

def route_intent_edge(
    state: AgentState,
) -> Literal["financial_health", "generate_code", "filing_rag", "parse_portfolio"]:
    """Routes query based on classified intent."""
    if state["intent"] == "financial_health":
        return "financial_health"
    elif state["intent"] == "filing_qa":
        return "filing_rag"
    elif state["intent"] == "portfolio_risk":
        return "parse_portfolio"
    return "generate_code"

# ----------------- SPECIALIST: SEC 10-K FORENSIC AUDITOR -----------------

def filing_rag_node(
    state: AgentState, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """
    SEC 10-K Forensic Auditor:
    Retrieves qualitative 10-K disclosures from ChromaDB vector store
    and synthesizes an answer with exact source citations.
    """
    ticker = state.get("ticker", "SPY")
    sources = query_filings(query=state["query"], ticker=ticker, top_k=4)
    _logger.info(
        f"Retrieved {len(sources)} SEC filing chunks",
        extra={"node": "filing_rag", "ticker": ticker},
    )
    
    if not sources:
        report = f"No relevant filing disclosures found in vector database for {ticker}."
        return {"sources": [], "final_report": report}
        
    context_chunks = []
    for idx, s in enumerate(sources, 1):
        context_chunks.append(
            f"--- Excerpt {idx} [Document: {s['source']}, Relevance Score: {s['score']}] ---\n"
            f"{s['content']}\n"
        )
    formatted_context = "\n".join(context_chunks)
    
    system_prompt = FILING_RAG_PROMPT.format(context=formatted_context)
    llm = get_llm(temperature=0.2)
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"User Question: {state['query']}")
    ], config=config)
    report_text = extract_text_content(response.content)
    
    return {
        "sources": sources,
        "final_report": report_text
    }

# ----------------- SPECIALIST: FUNDAMENTAL SOLVENCY AUDITOR -----------------

def financial_health_node(
    state: AgentState, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """
    Fundamental Solvency Auditor:
    Fetches balance sheet & ratio metrics deterministically via yfinance,
    then synthesizes an analyst diagnosis using the LLM.
    """
    ticker = state.get("ticker", "SPY")
    metrics_data = fetch_financial_metrics(ticker)
    _logger.info(
        "Fetched fundamental solvency metrics",
        extra={"node": "financial_health", "ticker": ticker},
    )
    
    llm = get_llm(temperature=0.2)
    prompt = (
        f"Company: {metrics_data.get('company_name')} ({ticker})\n"
        f"Current Price: ${metrics_data.get('current_price')}\n"
        f"Valuation: {json.dumps(metrics_data.get('valuation', {}))}\n"
        f"Profitability: {json.dumps(metrics_data.get('profitability', {}))}\n"
        f"Solvency/Liquidity: {json.dumps(metrics_data.get('solvency_and_liquidity', {}))}\n"
        f"Altman Z-Score: {json.dumps(metrics_data.get('altman_z_score', {}))}\n"
    )
    
    messages = [
        SystemMessage(content=HEALTH_SYNTHESIS_PROMPT),
        HumanMessage(content=prompt)
    ]
    response = llm.invoke(messages, config=config)
    report_text = extract_text_content(response.content)
    
    return {
        "metrics": metrics_data,
        "final_report": report_text
    }

# ----------------- SPECIALIST: QUANT RESEARCHER & SANDBOX -----------------

def generate_code_node(
    state: AgentState, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """Quant Researcher: Generates Python backtesting script using the LLM."""
    llm = get_llm(temperature=0.1)
    prompt = (
        f"Write a backtest script for the following request.\n"
        f"Ticker: {state['ticker']}\n"
        f"Strategy Requirement: {state['query']}\n"
    )
    messages = [
        SystemMessage(content=CODE_GEN_SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ]
    response = llm.invoke(messages, config=config)
    code_text = extract_text_content(response.content)
    cleaned_code = clean_python_code(code_text)
    _logger.info(
        "Generated quantitative backtest code",
        extra={"node": "generate_code", "ticker": state.get("ticker")},
    )
    
    return {
        "code": cleaned_code
    }

def execute_code_node(state: AgentState) -> Dict[str, Any]:
    """Executes the generated Python backtest code in the Zero-Trust Sandbox."""
    code = state["code"]
    res = execute_backtest_code(code)
    _logger.info(
        f"Sandbox execution completed (success={res['success']}, mode={res.get('execution_mode')})",
        extra={"node": "execute_code", "ticker": state.get("ticker")},
    )
    
    if res["success"]:
        return {
            "execution_output": res,
            "error_log": None,
            "metrics": res["metrics"],
            "chart_path": res["chart_path"]
        }
    else:
        return {
            "execution_output": res,
            "error_log": res["error"],
            "metrics": None,
            "chart_path": None
        }

def should_retry_edge(state: AgentState) -> Literal["fix_code", "adversarial_risk_officer", "synthesize_report"]:
    """
    Inner Self-Healing Loop Edge:
    - If execution failed with error: routes to fix_code (up to max_retries).
    - If max retries exhausted with error: routes to synthesize_report.
    - If execution succeeded: routes to adversarial_risk_officer for institutional audit!
    """
    if state.get("error_log"):
        if state.get("retry_count", 0) < state.get("max_retries", 3):
            return "fix_code"
        return "synthesize_report"
    return "adversarial_risk_officer"

def fix_code_node(
    state: AgentState, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """
    Inner Self-Healing Node: Passes traceback & failed code to LLM to fix syntax/runtime bugs.
    """
    llm = get_llm(temperature=0.1)
    prompt = (
        f"Original User Request: {state['query']}\n"
        f"Failed Code:\n```python\n{state['code']}\n```\n\n"
        f"Error Traceback:\n{state['error_log']}\n"
    )
    messages = [
        SystemMessage(content=CODE_FIX_SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ]
    response = llm.invoke(messages, config=config)
    code_text = extract_text_content(response.content)
    cleaned_code = clean_python_code(code_text)
    
    new_retry_count = state.get("retry_count", 0) + 1
    _logger.info(
        f"Self-healing code fix #{new_retry_count}",
        extra={"node": "fix_code", "ticker": state.get("ticker")},
    )
    return {
        "code": cleaned_code,
        "retry_count": new_retry_count
    }

# ----------------- ADVERSARIAL RISK & COMPLIANCE OFFICER -----------------

def adversarial_risk_officer_node(state: AgentState) -> Dict[str, Any]:
    """
    Adversarial Risk & Compliance Officer:
    Independently audits the proposed quantitative strategy against institutional risk budgets:
    1. Maximum Drawdown <= 15.0%
    2. Annualized Sharpe Ratio >= 1.0
    3. Solvency & Altman Z-Score alignment
    
    Has hard veto authority: renders APPROVED, VETOED_RETRY, or VETOED_REJECTED verdict.
    """
    metrics = state.get("metrics") or {}
    ticker = state.get("ticker", "SPY")
    
    # 1. Deterministic Policy Rule Checking
    violations: List[str] = []
    
    # Policy 1: Max Drawdown Check (<= 15.0%)
    drawdown_raw = metrics.get("max_drawdown")
    drawdown_val = parse_percentage_or_float(drawdown_raw)
    if drawdown_val is not None:
        # Max drawdown is typically negative, e.g. -22.4% -> abs is 22.4%
        if abs(drawdown_val) > 15.0:
            violations.append(
                f"Policy 1 Violation: Maximum Drawdown ({drawdown_val:.1f}%) exceeds institutional limit (15.0%)."
            )
            
    # Policy 2: Sharpe Ratio Hurdle (>= 1.0)
    sharpe_raw = metrics.get("sharpe_ratio")
    sharpe_val = parse_percentage_or_float(sharpe_raw)
    if sharpe_val is not None:
        if sharpe_val < 1.0:
            violations.append(
                f"Policy 2 Violation: Annualized Sharpe Ratio ({sharpe_val:.2f}) falls below hurdle rate (1.00)."
            )
            
    current_risk_count = state.get("risk_review_count", 0)
    max_risk_reviews = state.get("max_risk_reviews", 2)
    
    # Determine Status
    if not violations:
        status: Literal["APPROVED", "VETOED_RETRY", "VETOED_REJECTED"] = "APPROVED"
        risk_score = 2.0
        mandate_directive = None
        summary = "Strategy fully complies with institutional risk budgets (Drawdown <= 15.0%, Sharpe >= 1.0)."
    else:
        risk_score = min(9.5, 4.0 + len(violations) * 2.5)
        if current_risk_count < max_risk_reviews:
            status = "VETOED_RETRY"
            directive_parts = []
            if any("Drawdown" in v for v in violations):
                directive_parts.append("implement a 5% trailing stop-loss or tighten volatility exit bands")
            if any("Sharpe" in v for v in violations):
                directive_parts.append("filter out low-conviction signals using an additional trend filter (e.g. 200 SMA)")
            mandate_directive = f"MANDATORY RE-HEDGE DIRECTIVE: Quant must {' and '.join(directive_parts)} to compress risk."
            summary = f"Strategy VETOED by Risk Officer due to {len(violations)} institutional policy violation(s)."
        else:
            status = "VETOED_REJECTED"
            mandate_directive = "Re-hedging budget exhausted. Recommend capital preservation in risk-free cash."
            summary = "Strategy permanently REJECTED after repeated compliance failures. Capital preservation mandated."

    risk_review: RiskReview = {
        "status": status,
        "violations": violations,
        "risk_score": risk_score,
        "mandate_directive": mandate_directive,
        "summary": summary
    }

    # Increment risk review count if veto occurred
    new_risk_count = current_risk_count + (1 if status != "APPROVED" else 0)

    _logger.info(
        f"Adversarial risk audit verdict: {status} (risk_score={risk_score})",
        extra={"node": "adversarial_risk_officer", "ticker": ticker},
    )

    return {
        "risk_review": risk_review,
        "risk_review_count": new_risk_count
    }

def should_rehedge_edge(state: AgentState) -> Literal["rehedge_code", "synthesize_report"]:
    """
    Outer Risk Re-Hedging Loop Edge:
    - If strategy was VETOED_RETRY and re-hedge attempts remain: routes to rehedge_code.
    - If strategy was APPROVED or retries exhausted: routes to synthesize_report.
    """
    review = state.get("risk_review")
    if review and review.get("status") == "VETOED_RETRY":
        if state.get("risk_review_count", 0) <= state.get("max_risk_reviews", 2):
            return "rehedge_code"
    return "synthesize_report"

def rehedge_code_node(
    state: AgentState, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """
    Quant Re-Hedging Node:
    Instructs the Quant to rewrite the trading strategy adhering strictly to the
    Risk & Compliance Officer's mandatory mitigation instructions.
    """
    llm = get_llm(temperature=0.1)
    risk_review = state.get("risk_review", {})
    directive = risk_review.get("mandate_directive", "Implement a 5% trailing stop-loss to reduce drawdown.")
    violations = "\n".join(f"- {v}" for v in risk_review.get("violations", []))
    
    prompt = (
        f"Ticker: {state['ticker']}\n"
        f"Previous Strategy Code:\n```python\n{state['code']}\n```\n\n"
        f"Risk Officer Violations:\n{violations}\n\n"
        f"MANDATORY RISK MITIGATION DIRECTIVE:\n{directive}\n\n"
        f"Modify the script to incorporate the required risk safeguards and reduce maximum drawdown below 15%."
    )
    messages = [
        SystemMessage(content=QUANT_REHEDGE_PROMPT),
        HumanMessage(content=prompt)
    ]
    response = llm.invoke(messages, config=config)
    code_text = extract_text_content(response.content)
    cleaned_code = clean_python_code(code_text)

    _logger.info(
        "Generated re-hedged strategy code",
        extra={"node": "rehedge_code", "ticker": state.get("ticker")},
    )
    
    return {
        "code": cleaned_code
    }

# ----------------- COMMITTEE SYNTHESIS: MEMORANDUM -----------------

def synthesize_report_node(
    state: AgentState, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """
    Chief Investment Officer Synthesis:
    Synthesizes specialist findings and Risk Officer verdict into an
    Institutional Investment & Risk Memorandum.
    """
    # 1. Error state handling
    if state.get("error_log"):
        report = (
            f"❌ **Backtest Execution Incomplete**\n\n"
            f"The agent attempted to execute and self-heal the strategy script {state.get('retry_count', 0)} times, "
            f"but encountered persistent runtime errors:\n\n"
            f"```\n{state.get('error_log')}\n```"
        )
        return {"final_report": report}
        
    metrics = state.get("metrics", {})
    risk_review = state.get("risk_review")
    
    # 2. If Risk Review was conducted, incorporate it into the Institutional Memo
    if risk_review:
        status = risk_review.get("status", "APPROVED")
        status_badge = "🟢 APPROVED" if status == "APPROVED" else ("🔴 VETOED (REJECTED)" if status == "VETOED_REJECTED" else "🟡 VETOED (RE-HEDGING)")
        
        prompt = (
            f"Asset Ticker: {state['ticker']}\n"
            f"User Strategy Query: {state['query']}\n"
            f"Quantitative Backtest Metrics: {json.dumps(metrics, indent=2)}\n"
            f"Chief Risk Officer Audit:\n"
            f"  Status: {status_badge}\n"
            f"  Risk Score: {risk_review.get('risk_score')}/10.0\n"
            f"  Policy Violations: {json.dumps(risk_review.get('violations', []))}\n"
            f"  Mandate Directive: {risk_review.get('mandate_directive')}\n"
            f"  Risk Summary: {risk_review.get('summary')}\n"
        )
        llm = get_llm(temperature=0.2)
        messages = [
            SystemMessage(content=COMMITTEE_SYNTHESIS_PROMPT),
            HumanMessage(content=prompt)
        ]
        response = llm.invoke(messages, config=config)
        report_text = extract_text_content(response.content)
        
        # Prepend explicit visual compliance scorecard
        scorecard = (
            f"### 🏛️ Institutional Investment Committee Memorandum\n\n"
            f"| Governance Dimension | Assessment | Status |\n"
            f"| :--- | :--- | :--- |\n"
            f"| **Target Asset** | `{state['ticker']}` | Active Mandate |\n"
            f"| **Chief Risk Officer Verdict** | `{status}` | {status_badge} |\n"
            f"| **Risk Score** | `{risk_review.get('risk_score')}/10.0` | {'🟢 Low Hazard' if risk_review.get('risk_score', 5) < 5 else '🔴 Elevated Risk'} |\n"
            f"| **Max Drawdown** | `{metrics.get('max_drawdown', 'N/A')}` | {'🟢 Compliant' if not any('Drawdown' in v for v in risk_review.get('violations', [])) else '🔴 Policy Breach (>15%)'} |\n"
            f"| **Sharpe Ratio** | `{metrics.get('sharpe_ratio', 'N/A')}` | {'🟢 Compliant' if not any('Sharpe' in v for v in risk_review.get('violations', [])) else '🔴 Hurdle Failure (<1.0)'} |\n\n"
        )
        return {"final_report": scorecard + report_text}

    # 3. Standard strategy synthesis fallback
    llm = get_llm(temperature=0.2)
    prompt = (
        f"Strategy Backtest Results for {state['ticker']}:\n"
        f"Metrics: {json.dumps(metrics, indent=2)}\n"
    )
    messages = [
        SystemMessage(content=STRATEGY_SYNTHESIS_PROMPT),
        HumanMessage(content=prompt)
    ]
    response = llm.invoke(messages, config=config)
    report_text = extract_text_content(response.content)
    
    return {
        "final_report": report_text
    }

# ----------------- SPECIALIST: PORTFOLIO VAR / STRESS ENGINE -----------------

def _regex_extract_portfolio(query: str) -> Dict[str, Any]:
    """Deterministic fallback parser for uppercase tickers & percentage weights.

    Only accepts tokens that are uppercase in the original query text and ignores
    confidence-level percentages (e.g., ``95% confidence``).
    """
    tickers: List[str] = []
    weights: List[float] = []
    seen = set()

    # Case-sensitive ticker capture so lowercase words like 'confidence' are never matched
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%\s*([A-Z][A-Z0-9.\-]{0,9})(?![A-Za-z0-9])", query):
        w_str, t_raw = m.group(1), m.group(2)
        if t_raw in _PAIRED_TICKER_DENYLIST or not t_raw.isupper():
            continue
        # Reject if the text after the % clearly marks it as a confidence level
        after_pct = query[m.start(2) :]
        if _CONFIDENCE_PCT_FOLLOW_RE.match(after_pct):
            continue
        try:
            sym = validate_ticker_symbol(t_raw)
        except ValueError:
            continue
        if sym not in seen:
            seen.add(sym)
            tickers.append(sym)
            weights.append(float(w_str))

    if not tickers:
        for m in re.finditer(r"\b([A-Z][A-Z0-9.\-]{0,9})\s+(\d+(?:\.\d+)?)\s*%", query):
            t_raw, w_str = m.group(1), m.group(2)
            if t_raw in _PAIRED_TICKER_DENYLIST or not t_raw.isupper():
                continue
            try:
                sym = validate_ticker_symbol(t_raw)
            except ValueError:
                continue
            if sym not in seen:
                seen.add(sym)
                tickers.append(sym)
                weights.append(float(w_str))

    if tickers:
        return {"tickers": tickers, "weights": weights}

    # No explicit weight pairs; scan for standalone uppercase ticker tokens
    for tok in re.findall(r"\b([A-Z][A-Z0-9.\-]{0,6})\b", query):
        if tok in _PORTFOLIO_STOP_WORDS or tok.isdigit() or not tok.isupper():
            continue
        try:
            sym = validate_ticker_symbol(tok)
        except ValueError:
            continue
        if sym not in seen:
            seen.add(sym)
            tickers.append(sym)

    return {"tickers": tickers, "weights": None}


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extracts the first JSON object from an LLM response (handles nested braces)."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass
    return None


def parse_portfolio_node(
    state: AgentState, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """Extracts and validates a PortfolioSpec from the user query.

    Uses regex fallback ONLY when the LLM call itself fails or returns unparseable JSON.
    If the LLM returned valid JSON that failed schema validation, returns a clarification
    error instead of silently dropping parameters (weights, value, lookback, shocks, rho).
    """
    query = state.get("query", "")
    spec: Optional[PortfolioSpec] = None
    data: Optional[Dict[str, Any]] = None
    llm_failed_or_unparseable = False

    # 1. Primary path: LLM structured extraction
    try:
        llm = get_llm(temperature=0.0)
        response = llm.invoke(
            [
                SystemMessage(content=PORTFOLIO_EXTRACTION_PROMPT),
                HumanMessage(content=f"User Request: {query}"),
            ],
            config=config,
        )
        raw = extract_text_content(response.content)
        data = _extract_json_object(raw)
        if data is None:
            llm_failed_or_unparseable = True
    except Exception:
        llm_failed_or_unparseable = True

    if data is not None:
        raw_tickers = data.get("tickers")
        if not raw_tickers:
            return {
                "portfolio_spec": None,
                "portfolio_error": "I couldn't find any tickers. Please list them, e.g. 'VaR for 40% AAPL, 60% MSFT'.",
            }
        kwargs: Dict[str, Any] = {"tickers": raw_tickers}
        if data.get("weights") is not None:
            kwargs["weights"] = data["weights"]
        if data.get("portfolio_value") is not None:
            kwargs["portfolio_value"] = data["portfolio_value"]
        if data.get("lookback_years") is not None:
            kwargs["lookback_years"] = data["lookback_years"]
        if data.get("shocks") is not None:
            kwargs["shocks"] = data["shocks"]
        if data.get("corr_rho") is not None:
            kwargs["corr_rho"] = data["corr_rho"]
        if data.get("horizon_days") is not None:
            kwargs["horizon_days"] = data["horizon_days"]
        try:
            spec = PortfolioSpec(**kwargs)
        except Exception as exc:
            # Never fall through to regex on schema validation error — avoids silent parameter loss
            return {
                "portfolio_spec": None,
                "portfolio_error": format_validation_error(exc),
            }

        # Reject any hallucinated ticker not mentioned in the user query
        ungrounded = [t for t in spec.tickers if not _is_ticker_grounded_in_query(t, query)]
        if ungrounded:
            return {
                "portfolio_spec": None,
                "portfolio_error": (
                    f"Ticker(s) {', '.join(ungrounded)} were not mentioned in your request. "
                    "Please confirm the exact ticker symbols you want analyzed."
                ),
            }
    elif llm_failed_or_unparseable:
        # 2. Deterministic regex fallback ONLY when LLM call failed or returned invalid JSON
        parsed = _regex_extract_portfolio(query)
        if not parsed["tickers"]:
            return {
                "portfolio_spec": None,
                "portfolio_error": "I couldn't find any tickers. Please list them, e.g. 'VaR for 40% AAPL, 60% MSFT'.",
            }
        try:
            spec = PortfolioSpec(tickers=parsed["tickers"], weights=parsed["weights"])
        except Exception as exc:
            return {
                "portfolio_spec": None,
                "portfolio_error": format_validation_error(exc),
            }

    assert spec is not None
    _logger.info(
        f"Parsed portfolio spec for {spec.tickers}",
        extra={"node": "parse_portfolio", "ticker": spec.tickers[0]},
    )
    return {
        "portfolio_spec": spec.model_dump(),
        "ticker": spec.tickers[0],
        "portfolio_error": None,
    }


def after_parse_portfolio_edge(
    state: AgentState,
) -> Literal["portfolio_risk_engine", "synthesize_portfolio_report"]:
    if state.get("portfolio_error"):
        return "synthesize_portfolio_report"
    return "portfolio_risk_engine"


def portfolio_risk_engine_node(
    state: AgentState, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """Runs the deterministic in-process VaR, ES, stress, and backtest engine (0 LLM tokens)."""
    if state.get("portfolio_error"):
        return {"portfolio_error": state["portfolio_error"]}

    spec_dict = state.get("portfolio_spec") or {}
    thread_id = (config or {}).get("configurable", {}).get("thread_id") if config else None

    try:
        spec = PortfolioSpec(**spec_dict)
        result = run_portfolio_risk(spec, thread_id=thread_id)
    except (DataError, ValueError) as exc:
        _logger.warning(
            f"Portfolio risk engine error: {exc}",
            extra={"node": "portfolio_risk_engine"},
        )
        return {"portfolio_error": str(exc), "portfolio_result": None}

    _logger.info(
        f"Portfolio risk engine completed ({result['meta']['n_returns']} returns)",
        extra={"node": "portfolio_risk_engine", "ticker": spec.tickers[0]},
    )
    return {"portfolio_result": result, "portfolio_error": None}


def after_portfolio_engine_edge(
    state: AgentState,
) -> Literal["portfolio_risk_officer", "synthesize_portfolio_report"]:
    if state.get("portfolio_error"):
        return "synthesize_portfolio_report"
    return "portfolio_risk_officer"


def portfolio_risk_officer_node(state: AgentState) -> Dict[str, Any]:
    """Evaluates portfolio risk results against deterministic CRO limits and model-risk rules."""
    result = state.get("portfolio_result") or {}
    review = evaluate_policy(result)
    _logger.info(
        f"Portfolio CRO verdict: {review['limit_status']}",
        extra={"node": "portfolio_risk_officer", "ticker": state.get("ticker")},
    )
    return {"portfolio_review": review}


def synthesize_portfolio_report_node(
    state: AgentState, config: Optional[RunnableConfig] = None
) -> Dict[str, Any]:
    """Builds the deterministic scorecard + verified tables + grounded qualitative prose."""
    if state.get("portfolio_error"):
        return {
            "final_report": (
                f"❌ **Portfolio Risk Analysis Incomplete**\n\n{state['portfolio_error']}"
            )
        }

    result = state.get("portfolio_result") or {}
    review = state.get("portfolio_review") or {}
    scorecard = review.get("scorecard_md", "")
    tables_md = render_deterministic_tables(result, review)

    facts = build_facts_block(result, review)
    commentary: Optional[str] = None
    try:
        llm = get_llm(temperature=0.2)
        response = llm.invoke(
            [
                SystemMessage(content=PORTFOLIO_REPORT_PROMPT),
                HumanMessage(content=f"FACTS:\n{facts}\n\nUser Question: {state.get('query', '')}"),
            ],
            config=config,
        )
        candidate = extract_text_content(response.content)
        grounded = ground_narrative(candidate, result, review)
        if grounded is not None:
            commentary = f"\n\n#### Qualitative CRO Commentary\n{grounded}"
        else:
            _logger.warning(
                "LLM portfolio narrative failed strict slot-based grounding check; using verified deterministic template.",
                extra={"node": "synthesize_portfolio_report"},
            )
    except Exception as exc:
        _logger.warning(
            f"LLM portfolio report synthesis failed ({exc}); using verified deterministic template.",
            extra={"node": "synthesize_portfolio_report"},
        )

    if commentary is None:
        return {"final_report": scorecard + render_template_report(result, review, fallback_note=True)}

    return {"final_report": scorecard + tables_md + commentary}


# ==================== RUN CONFIG & GRAPH BUILDER ====================

def build_run_config(
    thread_id: Optional[str] = None,
    run_name: str = "alpha_agent_run",
    metadata: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None,
    callback_handler: Optional[AlphaObservabilityCallbackHandler] = None,
) -> Tuple[RunnableConfig, AlphaObservabilityCallbackHandler]:
    """
    Constructs a LangGraph RunnableConfig carrying:
    - `configurable.thread_id` for SQLite checkpoint persistence & resumption
    - `callbacks` with AlphaObservabilityCallbackHandler (OTel + token/latency metrics)
    - `tags` and `metadata` propagated automatically to LangSmith & OTel spans
    """
    resolved_thread_id = thread_id or f"alpha-{uuid.uuid4().hex[:8]}"
    handler = callback_handler or AlphaObservabilityCallbackHandler(
        thread_id=resolved_thread_id,
        base_attributes={"alpha_agent.run_name": run_name},
    )
    config: RunnableConfig = {
        "configurable": {"thread_id": resolved_thread_id},
        "callbacks": [handler],
        "run_name": run_name,
        "tags": tags or ["alpha-agent", "langgraph"],
        "metadata": {
            "thread_id": resolved_thread_id,
            "app": "alpha-agent",
            **(metadata or {}),
        },
    }
    return config, handler


def build_alpha_graph(
    checkpointer: Optional[BaseCheckpointSaver[Any]] = None,
    enable_checkpointing: bool = True,
):
    """
    Compiles and returns the LangGraph Hierarchical Multi-Agent workflow:
    - 3-Way Intent Routing (Backtest, Solvency, 10-K RAG)
    - Inner Self-Healing Loop (Execute <-> Fix Code)
    - Outer Adversarial Risk Loop (Risk Officer <-> Re-Hedge <-> Execute)
    - Executive Committee Memorandum Synthesis
    - Persistent Checkpoint Saver (WAL SQLite by default)
    """
    workflow = StateGraph(AgentState)
    
    # Register Nodes
    workflow.add_node("classify_intent", classify_intent_node)
    workflow.add_node("filing_rag", filing_rag_node)
    workflow.add_node("financial_health", financial_health_node)
    workflow.add_node("generate_code", generate_code_node)
    workflow.add_node("execute_code", execute_code_node)
    workflow.add_node("fix_code", fix_code_node)
    workflow.add_node("adversarial_risk_officer", adversarial_risk_officer_node)
    workflow.add_node("rehedge_code", rehedge_code_node)
    workflow.add_node("synthesize_report", synthesize_report_node)
    workflow.add_node("parse_portfolio", parse_portfolio_node)
    workflow.add_node("portfolio_risk_engine", portfolio_risk_engine_node)
    workflow.add_node("portfolio_risk_officer", portfolio_risk_officer_node)
    workflow.add_node("synthesize_portfolio_report", synthesize_portfolio_report_node)
    
    # Register Entry Edge
    workflow.add_edge(START, "classify_intent")
    
    # Conditional edge from intent classification (4-Way Branching)
    workflow.add_conditional_edges(
        "classify_intent",
        route_intent_edge,
        {
            "filing_rag": "filing_rag",
            "financial_health": "financial_health",
            "generate_code": "generate_code",
            "parse_portfolio": "parse_portfolio",
        }
    )

    # Portfolio VaR / Stress-Test branch
    workflow.add_conditional_edges(
        "parse_portfolio",
        after_parse_portfolio_edge,
        {
            "portfolio_risk_engine": "portfolio_risk_engine",
            "synthesize_portfolio_report": "synthesize_portfolio_report",
        },
    )
    workflow.add_conditional_edges(
        "portfolio_risk_engine",
        after_portfolio_engine_edge,
        {
            "portfolio_risk_officer": "portfolio_risk_officer",
            "synthesize_portfolio_report": "synthesize_portfolio_report",
        },
    )
    workflow.add_edge("portfolio_risk_officer", "synthesize_portfolio_report")
    workflow.add_edge("synthesize_portfolio_report", END)
    
    # RAG branch completes after synthesis
    workflow.add_edge("filing_rag", END)
    
    # Financial Health branch completes after synthesis
    workflow.add_edge("financial_health", END)
    
    # Quant Generation -> Sandbox Execution
    workflow.add_edge("generate_code", "execute_code")
    
    # Inner Loop: Code execution error checking & self-healing
    workflow.add_conditional_edges(
        "execute_code",
        should_retry_edge,
        {
            "fix_code": "fix_code",
            "adversarial_risk_officer": "adversarial_risk_officer",
            "synthesize_report": "synthesize_report"
        }
    )
    
    # Fix code loops back to execute code (Inner Loop cycle)
    workflow.add_edge("fix_code", "execute_code")
    
    # Outer Loop: Risk Officer evaluation & re-hedging
    workflow.add_conditional_edges(
        "adversarial_risk_officer",
        should_rehedge_edge,
        {
            "rehedge_code": "rehedge_code",
            "synthesize_report": "synthesize_report"
        }
    )
    
    # Re-hedge code loops back to execute code (Outer Loop cycle)
    workflow.add_edge("rehedge_code", "execute_code")
    
    # Report synthesis terminates the workflow
    workflow.add_edge("synthesize_report", END)

    resolved_checkpointer = (
        checkpointer
        if checkpointer is not None
        else (get_checkpointer() if enable_checkpointing else None)
    )
    return workflow.compile(checkpointer=resolved_checkpointer)
