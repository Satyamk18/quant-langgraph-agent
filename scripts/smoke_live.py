"""Live Yahoo Finance smoke test for the Portfolio Risk Engine (Workstream C1 / E5).

Requires outbound network access to Yahoo Finance. Run manually:
    python scripts/smoke_live.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import yfinance as yf
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.risk_engine.market_data import (
    DataError,
    _extract_price_frame,
    fetch_price_history,
    resolve_window,
    yahoo_symbol,
)
from src.risk_engine.schemas import PortfolioSpec
from src.risk_engine.service import analyze_portfolio


def _independent_parametric_var(prices, weights: list[float], value: float) -> tuple[float, float]:
    rets = prices.pct_change().dropna().to_numpy(dtype=float)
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

    with tempfile.TemporaryDirectory(prefix="alpha_smoke_cache_") as tmp_dir:
        cache_dir = Path(tmp_dir)
        spec = PortfolioSpec(tickers=["AAPL", "GOOGL", "MSFT"], weights=[0.40, 0.35, 0.25], portfolio_value=1_000_000.0)
        start_s, end_s = resolve_window(spec.lookback_years)

        # 1. Live fetch (temp cache ensures rerunnability every time)
        prices = None
        try:
            prices, src1 = fetch_price_history(spec.tickers, start_s, end_s, cache_dir=cache_dir, offline=False)
            r1 = analyze_portfolio(spec, prices=prices, data_source=src1)
            as_of = date.fromisoformat(r1["meta"]["as_of"])
            age_days = (date.today() - as_of).days
            record(
                "live_fetch",
                src1 == "Yahoo Finance (live)" and age_days <= 10 and r1["meta"]["n_returns"] >= 1000,
                {"data_source": src1, "as_of": r1["meta"]["as_of"], "age_days": age_days, "n_returns": r1["meta"]["n_returns"]},
            )
        except Exception as exc:
            record("live_fetch", False, f"{type(exc).__name__}: {exc}")

        # 2. Second-run cache hit
        try:
            _, src2 = fetch_price_history(spec.tickers, start_s, end_s, cache_dir=cache_dir, offline=False)
            record("cache_hit", src2 == "Local cache", {"data_source": src2})
        except Exception as exc:
            record("cache_hit", False, f"{type(exc).__name__}: {exc}")

        # 3. Independent recomputation on the SAME downloaded frame (no intraday drift)
        try:
            end_excl = (date.fromisoformat(end_s) + timedelta(days=1)).isoformat()
            raw = yf.download([yahoo_symbol(t) for t in spec.tickers], start=start_s, end=end_excl, auto_adjust=True, progress=False)
            single_frame = _extract_price_frame(raw, [yahoo_symbol(t) for t in spec.tickers]).rename(
                columns={yahoo_symbol(t): t for t in spec.tickers}
            ).dropna()
            eng_res = analyze_portfolio(spec, prices=single_frame, data_source="Smoke single download")
            ref95, ref99 = _independent_parametric_var(single_frame, spec.resolved_weights(), spec.portfolio_value)
            eng95 = eng_res["var"]["0.95"]["parametric"]
            eng99 = eng_res["var"]["0.99"]["parametric"]
            rel95 = abs(eng95 - ref95) / ref95
            rel99 = abs(eng99 - ref99) / ref99
            record(
                "independent_parity",
                rel95 <= 0.001 and rel99 <= 0.001,
                {"eng95": eng95, "ref95": ref95, "rel95": rel95, "eng99": eng99, "ref99": ref99, "rel99": rel99},
            )
        except Exception as exc:
            record("independent_parity", False, f"{type(exc).__name__}: {exc}")

        # 4. Special share-class tickers in both dot and hyphen forms
        for label, syms in (("special_tickers_dot", ["BRK.B", "BF.B"]), ("special_tickers_hyphen", ["BRK-B", "BF-B"])):
            try:
                sp_df, sp_src = fetch_price_history(syms, start_s, end_s, cache_dir=cache_dir, offline=False)
                record(label, len(sp_df) >= 1000 and list(sp_df.columns) == syms, {"rows": len(sp_df), "source": sp_src})
            except Exception as exc:
                record(label, False, f"{type(exc).__name__}: {exc}")

        # 5. Invalid ticker ZZZZ -> clean DataError naming ticker
        try:
            fetch_price_history(["ZZZZ"], start_s, end_s, cache_dir=cache_dir, offline=False)
            record("invalid_ticker", False, "Expected DataError for ZZZZ")
        except DataError as exc:
            record("invalid_ticker", "ZZZZ" in str(exc).upper(), str(exc))
        except Exception as exc:
            record("invalid_ticker", False, f"{type(exc).__name__}: {exc}")

        # 6. Recent IPO shortened-sample note (ARM paired with AAPL over 5y)
        try:
            ipo_df, ipo_src = fetch_price_history(["AAPL", "ARM"], start_s, end_s, cache_dir=cache_dir, offline=False)
            r_ipo = analyze_portfolio(PortfolioSpec(tickers=["AAPL", "ARM"], weights=[0.5, 0.5], lookback_years=5), prices=ipo_df, data_source=ipo_src)
            has_shortened = "shortened_note" in ipo_df.attrs or any("shorten" in a.lower() for a in r_ipo["meta"]["assumptions"])
            record("recent_ipo_note", has_shortened, {"n_returns": r_ipo["meta"]["n_returns"], "assumptions": r_ipo["meta"]["assumptions"]})
        except Exception as exc:
            record("recent_ipo_note", False, f"{type(exc).__name__}: {exc}")

        # 7. Single ticker skips correlation spike
        try:
            one_df, one_src = fetch_price_history(["AAPL"], start_s, end_s, cache_dir=cache_dir, offline=False)
            r_single = analyze_portfolio(PortfolioSpec(tickers=["AAPL"], weights=[1.0]), prices=one_df, data_source=one_src)
            record("single_ticker", r_single["correlation_spike"]["skipped"] is True, r_single["correlation_spike"]["reason"])
        except Exception as exc:
            record("single_ticker", False, f"{type(exc).__name__}: {exc}")

        # 8. Ten tickers timing
        try:
            ten = ["AAPL", "GOOGL", "MSFT", "AMZN", "META", "NVDA", "TSLA", "JPM", "V", "UNH"]
            t0 = time.perf_counter()
            ten_df, ten_src = fetch_price_history(ten, start_s, end_s, cache_dir=cache_dir, offline=False)
            r_ten = analyze_portfolio(PortfolioSpec(tickers=ten), prices=ten_df, data_source=ten_src)
            elapsed = round(time.perf_counter() - t0, 2)
            record("ten_tickers", r_ten["meta"]["n_returns"] >= 1000, {"elapsed_sec": elapsed, "n_returns": r_ten["meta"]["n_returns"]})
        except Exception as exc:
            record("ten_tickers", False, f"{type(exc).__name__}: {exc}")

    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
