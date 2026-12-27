"""Orchestration service layer for portfolio VaR, ES, stress testing, and backtest."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.observability import trace_span

from .market_data import clean_prices, compute_returns, fetch_price_history, resolve_window
from .plots import plot_backtest, plot_corr_spike, plot_distribution_with_var
from .risk import (
    historical_es,
    historical_var,
    parametric_es,
    parametric_var,
    portfolio_returns,
    portfolio_volatility,
    simulate_portfolio_pnl,
)
from .scenarios import (
    BacktestResult,
    christoffersen_conditional_coverage,
    christoffersen_independence,
    correlation_spike_var,
    kupiec_pof,
    rolling_backtest,
    shock_pnl,
)
from .schemas import PortfolioSpec, RiskRunOptions
from .serialize import to_jsonable


def _build_scenarios(spec: PortfolioSpec) -> list[tuple[str, dict[str, float]]]:
    tickers = spec.tickers
    scenarios: list[tuple[str, dict[str, float]]] = []
    if set(tickers) == {"AAPL", "GOOGL", "MSFT"}:
        shocks_2008 = {"AAPL": -0.08, "GOOGL": -0.07, "MSFT": -0.06}
        scenarios.append(("2008-style equity shock", shocks_2008))
    scenarios.append(("Uniform drawdown (-10%)", {t: -0.10 for t in tickers}))
    if spec.shocks:
        custom = {t: float(spec.shocks.get(t, 0.0)) for t in tickers}
        scenarios.append(("Custom shock", custom))
    return scenarios


def analyze_portfolio(
    spec: PortfolioSpec,
    prices: Optional[pd.DataFrame] = None,
    options: Optional[RiskRunOptions] = None,
    *,
    data_source: Optional[str] = None,
    artifact_dir: Optional[str | Path] = None,
    offline: Optional[bool] = None,
) -> dict[str, Any]:
    """Runs the full deterministic VaR, ES, stress, correlation-spike, and backtest pipeline."""
    opts = options or RiskRunOptions()
    tickers = spec.tickers
    k = len(tickers)
    w = spec.resolved_weights()
    w_arr = np.asarray(w, dtype=float)
    v = float(spec.portfolio_value)

    assumptions = [
        "Simple returns; r_p = w'r with daily rebalancing",
        "Monte Carlo uses sample mean (mu); Parametric VaR uses zero mean (mu = 0)",
    ]
    if spec.weights is None:
        assumptions.append("Equal weights assumed")
    for item in spec.assumptions:
        if item not in assumptions:
            assumptions.append(item)

    with trace_span(
        "risk_engine.analyze_portfolio",
        {
            "alpha_agent.n_assets": k,
            "alpha_agent.portfolio_value": v,
            "alpha_agent.lookback_years": spec.lookback_years,
        },
    ):
        if prices is None:
            start_s, end_s = resolve_window(spec.lookback_years)
            cleaned_prices, resolved_source = fetch_price_history(tickers, start_s, end_s, offline=offline)
        else:
            cleaned_prices = clean_prices(prices, tickers)
            resolved_source = data_source or "Provided fixture"

        if "shortened_note" in cleaned_prices.attrs:
            assumptions.append(str(cleaned_prices.attrs["shortened_note"]))

        returns = compute_returns(cleaned_prices)
        n_returns = len(returns)
        port = portfolio_returns(returns, w)
        cov = returns.cov().to_numpy(dtype=float)
        mu = returns.mean().to_numpy(dtype=float)
        corr_df = returns.corr()
        corr_mat = corr_df.to_numpy(dtype=float)

        # Near-singularity check via both pairwise correlation (|rho| > 0.98) and eigenvalues
        if k >= 2:
            off_diag = corr_mat[~np.eye(k, dtype=bool)]
            max_abs_corr = float(np.abs(off_diag).max())
            eigs = np.linalg.eigvalsh(cov)
            eig_near_singular = float(eigs.max()) > 0 and float(eigs.min()) < 1e-10 * float(eigs.max())
            if max_abs_corr > 0.98 or eig_near_singular:
                assumptions.append(
                    f"Near-collinear asset returns detected (max |corr| = {max_abs_corr:.4f}; covariance matrix near-singular)"
                )

        # Single seeded Monte Carlo simulation shared across all confidence levels & cross-check
        mc_pnl = simulate_portfolio_pnl(mu, cov, w, v, n=opts.mc_simulations, seed=opts.seed)
        mc_mean_shift = v * float(w_arr @ mu)
        mc_pnl_zero_mean = mc_pnl - mc_mean_shift

        var_results: dict[str, dict[str, float]] = {}
        var_by_method_float: dict[str, dict[float, float]] = {
            "Historical": {},
            "Parametric": {},
            "Monte Carlo": {},
            "Parametric ES": {},
            "Historical ES": {},
        }
        for conf in opts.conf_levels:
            ck = f"{conf:.2f}"
            h_var = historical_var(port, conf, v)
            p_var = parametric_var(w, cov, conf, v)
            mc_var = float(-np.quantile(mc_pnl, 1.0 - conf))
            p_es = parametric_es(w, cov, conf, v)
            h_es = historical_es(port, conf, v)
            var_results[ck] = {
                "historical": h_var,
                "parametric": p_var,
                "monte_carlo": mc_var,
                "historical_es": h_es,
                "parametric_es": p_es,
            }
            var_by_method_float["Historical"][conf] = h_var
            var_by_method_float["Parametric"][conf] = p_var
            var_by_method_float["Monte Carlo"][conf] = mc_var
            var_by_method_float["Parametric ES"][conf] = p_es
            var_by_method_float["Historical ES"][conf] = h_es

        # Scenarios
        scenarios_out: list[dict[str, Any]] = []
        for sc_name, sc_shocks_map in _build_scenarios(spec):
            sc_vec = [sc_shocks_map[t] for t in tickers]
            pnl = shock_pnl(w, sc_vec, v)
            scenarios_out.append(
                {
                    "name": sc_name,
                    "shocks": sc_shocks_map,
                    "pnl": pnl,
                    "pnl_pct": 100.0 * pnl / v,
                }
            )

        # Correlation spike
        corr_baseline_f = {c: var_by_method_float["Parametric"][c] for c in opts.conf_levels}
        corr_stressed_f: dict[float, float] = {}
        if k < 2:
            corr_spike_out: dict[str, Any] = {
                "skipped": True,
                "reason": "Correlation spike skipped: single-asset portfolio (requires >= 2 tickers).",
                "rho": spec.corr_rho,
                "baseline_avg_corr": None,
                "baseline_var": {f"{c:.2f}": corr_baseline_f[c] for c in opts.conf_levels},
                "stressed_var": {},
                "increase_pct": {},
                "warning": None,
            }
        else:
            off_diag = corr_mat[~np.eye(k, dtype=bool)]
            baseline_avg_corr = float(off_diag.mean())
            corr_warning: Optional[str] = None
            if baseline_avg_corr >= spec.corr_rho:
                corr_warning = (
                    f"Baseline average correlation ({baseline_avg_corr:.2f}) already meets or exceeds "
                    f"target spike ({spec.corr_rho:.2f}); stressed VaR may equal or fall below baseline."
                )
            for c in opts.conf_levels:
                corr_stressed_f[c] = correlation_spike_var(
                    cov=cov, weights=w, rho=spec.corr_rho, conf=c, value=v
                )
            corr_spike_out = {
                "skipped": False,
                "reason": None,
                "rho": spec.corr_rho,
                "baseline_avg_corr": baseline_avg_corr,
                "baseline_var": {f"{c:.2f}": corr_baseline_f[c] for c in opts.conf_levels},
                "stressed_var": {f"{c:.2f}": corr_stressed_f[c] for c in opts.conf_levels},
                "increase_pct": {
                    f"{c:.2f}": (
                        100.0 * (corr_stressed_f[c] / corr_baseline_f[c] - 1.0)
                        if corr_baseline_f[c] > 0
                        else 0.0
                    )
                    for c in opts.conf_levels
                },
                "warning": corr_warning,
            }

        # Rolling backtest + Kupiec POF + Christoffersen independence & conditional coverage
        bt_objects: dict[float, BacktestResult] = {}
        if n_returns <= opts.backtest_window + 30:
            backtest_out: dict[str, Any] = {
                "window": opts.backtest_window,
                "skipped": True,
                "reason": (
                    f"Insufficient return history ({n_returns} days) for {opts.backtest_window}-day rolling backtest "
                    f"(requires > {opts.backtest_window + 30})."
                ),
                "results": {},
            }
        else:
            bt_results_map: dict[str, Any] = {}
            for c in opts.conf_levels:
                bt = rolling_backtest(port, conf=c, value=v, window=opts.backtest_window)
                bt_objects[c] = bt
                lr_stat, p_val = kupiec_pof(bt.n_breaches, bt.n_tested, bt.expected_rate)
                tested_breaches = bt.breaches[bt.var.notna()]
                ind_lr, ind_p = christoffersen_independence(tested_breaches)
                cc_lr, cc_p = christoffersen_conditional_coverage(
                    bt.n_breaches, bt.n_tested, bt.expected_rate, tested_breaches
                )
                by_year = tested_breaches.groupby(tested_breaches.index.year).sum()
                bt_results_map[f"{c:.2f}"] = {
                    "n_tested": bt.n_tested,
                    "n_breaches": bt.n_breaches,
                    "breach_rate": bt.breach_rate,
                    "expected_rate": bt.expected_rate,
                    "kupiec_lr": lr_stat,
                    "kupiec_p": p_val,
                    "christoffersen_lr": ind_lr,
                    "christoffersen_p": ind_p,
                    "cc_lr": cc_lr,
                    "cc_p": cc_p,
                    "breaches_by_year": {str(yr): int(cnt) for yr, cnt in by_year.items()},
                }
            backtest_out = {
                "window": opts.backtest_window,
                "skipped": False,
                "reason": None,
                "results": bt_results_map,
            }

        # Cross-checks (reuses shifted single MC draw)
        port_vol = portfolio_volatility(w, cov)
        asset_vols = np.sqrt(np.diag(cov))
        weighted_avg_vol = float(w_arr @ asset_vols)
        mc_zero_95 = float(-np.quantile(mc_pnl_zero_mean, 0.05))
        param_95 = var_by_method_float["Parametric"][0.95]
        mc_rel_diff = abs(mc_zero_95 / param_95 - 1.0) if param_95 > 0 else 0.0

        # Plots
        artifacts: dict[str, str] = {}
        if artifact_dir is not None:
            art_path = Path(artifact_dir)
            art_path.mkdir(parents=True, exist_ok=True)
            dist_p = art_path / "var_distribution.png"
            plot_distribution_with_var(port, v, var_by_method_float, dist_p)
            artifacts["distribution"] = str(dist_p)

            if not backtest_out["skipped"] and 0.95 in bt_objects:
                bt_p = art_path / "rolling_backtest.png"
                plot_backtest(bt_objects[0.95], 0.95, bt_p)
                artifacts["backtest"] = str(bt_p)

            if not corr_spike_out["skipped"]:
                corr_p = art_path / "corr_spike.png"
                plot_corr_spike(corr_baseline_f, corr_stressed_f, spec.corr_rho, corr_p)
                artifacts["corr_spike"] = str(corr_p)

        payload = {
            "meta": {
                "tickers": tickers,
                "weights": w,
                "portfolio_value": v,
                "positions": {t: w[i] * v for i, t in enumerate(tickers)},
                "lookback_years": spec.lookback_years,
                "as_of": returns.index.max().strftime("%Y-%m-%d"),
                "data_start": cleaned_prices.index.min().strftime("%Y-%m-%d"),
                "returns_start": returns.index.min().strftime("%Y-%m-%d"),
                "data_end": cleaned_prices.index.max().strftime("%Y-%m-%d"),
                "n_returns": n_returns,
                "data_source": resolved_source,
                "horizon_days": spec.horizon_days,
                "seed": opts.seed,
                "mc_simulations": opts.mc_simulations,
                "backtest_window": opts.backtest_window,
                "assumptions": assumptions,
                "unsupported": list(spec.unsupported),
            },
            "var": var_results,
            "baseline_correlation": {
                "tickers": tickers,
                "matrix": corr_mat.tolist(),
            },
            "scenarios": scenarios_out,
            "correlation_spike": corr_spike_out,
            "backtest": backtest_out,
            "cross_checks": {
                "portfolio_vol_daily": port_vol,
                "weighted_avg_vol_daily": weighted_avg_vol,
                "mc_vs_parametric_zero_mean_rel_diff": mc_rel_diff,
            },
            "artifacts": artifacts,
        }
        return to_jsonable(payload)
