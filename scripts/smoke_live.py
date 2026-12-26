"""Live Yahoo Finance smoke test for the Portfolio Risk Engine (Workstream C1).

Requires outbound network access to Yahoo Finance. Run manually:
    python scripts/smoke_live.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import yfinance as yf
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.risk_engine.market_data import DataError, resolve_window
from src.risk_engine.schemas import PortfolioSpec
from src.risk_engine.service import analyze_portfolio


def _independent_parametric_var(tickers: list[str], weights: list[float], value: float, lookback_years: int) -> tuple[float, float]:
    start_s, end_s = resolve_window(lookback_years)
    end_excl = (date.fromisoformat(end_s) + timedelta(days=1)).isoformat()
    raw = yf.download(tickers, start=start_s, end=end_excl, auto_adjust=True, progress=False)
    if isinstance(raw.columns, type(raw.columns)) and hasattr(raw.columns, "levels"):
        px = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw.xs("Close", axis=1, level=-1)
    else:
        px = raw[["Close"]]
    px = px[tickers].dropna()
    rets = px.pct_change().dropna().to_numpy(dtype=float)
    w = np.asarray(weights, dtype=float)
    cov = np.cov(rets, rowvar=False) if rets.shape[1] > 1 else np.array([[np.var(rets, ddof=1)]])
    sigma_p = float(np.sqrt(w @ cov @ w))
    return float(norm.ppf(0.95) * sigma_p * value), float(norm.ppf(0.99) * sigma_p * value)


def main() -> int:
    report: dict = {"checks": {}, "passed": True}

    def record(name: str, ok: bool, detail: object) -> None:
        report["checks"][name] = {"pass": ok, "detail": detail}
        if not ok:
            report["passed"] = False

    # 1. Live fetch + second-run cache hit
    spec = PortfolioSpec(tickers=["AAPL", "GOOGL", "MSFT"], weights=[0.40, 0.35, 0.25], portfolio_value=1_000_000.0)
    r1 = analyze_portfolio(spec)
    as_of = date.fromisoformat(r1["meta"]["as_of"])
    age_days = (date.today() - as_of).days
    record(
        "live_fetch",
        r1["meta"]["data_source"] == "Yahoo Finance (live)" and age_days <= 10 and r1["meta"]["n_returns"] >= 1000,
        {"data_source": r1["meta"]["data_source"], "as_of": r1["meta"]["as_of"], "age_days": age_days, "n_returns": r1["meta"]["n_returns"]},
    )

    r2 = analyze_portfolio(spec)
    record("cache_hit", r2["meta"]["data_source"] == "Local cache", {"data_source": r2["meta"]["data_source"]})

    # 2. Independent recomputation within 0.1%
    ref95, ref99 = _independent_parametric_var(spec.tickers, spec.resolved_weights(), spec.portfolio_value, spec.lookback_years)
    eng95 = r1["var"]["0.95"]["parametric"]
    eng99 = r1["var"]["0.99"]["parametric"]
    rel95 = abs(eng95 - ref95) / ref95
    rel99 = abs(eng99 - ref99) / ref99
    record(
        "independent_parity",
        rel95 <= 0.001 and rel99 <= 0.001,
        {"eng95": eng95, "ref95": ref95, "rel95": rel95, "eng99": eng99, "ref99": ref99, "rel99": rel99},
    )

    # 3a. Special tickers BRK-B and BF.B
    r_special = analyze_portfolio(PortfolioSpec(tickers=["BRK-B", "BF.B"], weights=[0.5, 0.5]))
    record("special_tickers", r_special["meta"]["n_returns"] >= 1000, {"n_returns": r_special["meta"]["n_returns"]})

    # 3b. Invalid ticker ZZZZ -> clean DataError naming ticker
    try:
        analyze_portfolio(PortfolioSpec(tickers=["ZZZZ"]))
        record("invalid_ticker", False, "Expected DataError for ZZZZ")
    except DataError as exc:
        record("invalid_ticker", "ZZZZ" in str(exc).upper(), str(exc))

    # 3c. Recent IPO shortened-sample note (ARM paired with AAPL over 5y)
    r_ipo = analyze_portfolio(PortfolioSpec(tickers=["AAPL", "ARM"], weights=[0.5, 0.5], lookback_years=5))
    has_shortened = any("shorten" in a.lower() for a in r_ipo["meta"]["assumptions"])
    record("recent_ipo_note", has_shortened, {"n_returns": r_ipo["meta"]["n_returns"], "assumptions": r_ipo["meta"]["assumptions"]})

    # 3d. Single ticker skips correlation spike
    r_single = analyze_portfolio(PortfolioSpec(tickers=["AAPL"], weights=[1.0]))
    record("single_ticker", r_single["correlation_spike"]["skipped"] is True, r_single["correlation_spike"]["reason"])

    # 3e. Ten tickers timing
    ten = ["AAPL", "GOOGL", "MSFT", "AMZN", "META", "NVDA", "TSLA", "JPM", "V", "UNH"]
    t0 = time.perf_counter()
    r_ten = analyze_portfolio(PortfolioSpec(tickers=ten))
    elapsed = round(time.perf_counter() - t0, 2)
    record("ten_tickers", r_ten["meta"]["n_returns"] >= 1000, {"elapsed_sec": elapsed, "n_returns": r_ten["meta"]["n_returns"]})

    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
