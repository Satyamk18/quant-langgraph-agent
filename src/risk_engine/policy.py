"""Deterministic Chief Risk Officer (CRO) portfolio risk limits & model-risk warnings."""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_LIMITS = {
    "max_var95_pct": 3.0,
    "max_es99_pct": 7.0,
    "max_stress_loss_pct": 12.0,
}


def _read_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("must be finite and > 0")
        return val
    except ValueError as exc:
        logger.warning("Invalid %s=%r (%s); using default %.2f.", name, raw, exc, default)
        return default


def load_limits() -> dict[str, float]:
    """Loads CRO portfolio risk limits from environment variables at call time."""
    return {
        "max_var95_pct": _read_float_env("ALPHA_MAX_VAR95_PCT", DEFAULT_LIMITS["max_var95_pct"]),
        "max_es99_pct": _read_float_env("ALPHA_MAX_ES99_PCT", DEFAULT_LIMITS["max_es99_pct"]),
        "max_stress_loss_pct": _read_float_env(
            "ALPHA_MAX_STRESS_LOSS_PCT", DEFAULT_LIMITS["max_stress_loss_pct"]
        ),
    }


def evaluate_policy(result: dict[str, Any], limits: Optional[dict[str, float]] = None) -> dict[str, Any]:
    """Evaluates conservative portfolio risk metrics against CRO limits and emits warnings."""
    resolved_limits = dict(limits) if limits is not None else load_limits()
    meta = result["meta"]
    v = float(meta["portfolio_value"])
    var_d = result["var"]

    var95_max = max(
        float(var_d["0.95"]["historical"]),
        float(var_d["0.95"]["parametric"]),
        float(var_d["0.95"]["monte_carlo"]),
    )
    es99_max = max(
        float(var_d["0.99"]["historical_es"]),
        float(var_d["0.99"]["parametric_es"]),
    )
    min_scenario_pct = min((float(sc["pnl_pct"]) for sc in result["scenarios"]), default=0.0)

    var95_pct = 100.0 * var95_max / v
    es99_pct = 100.0 * es99_max / v
    worst_stress_loss_pct = max(0.0, -min_scenario_pct)

    violations: list[str] = []
    if var95_pct > resolved_limits["max_var95_pct"]:
        violations.append(
            f"95% 1-Day VaR ({var95_pct:.2f}% of value) exceeds CRO limit ({resolved_limits['max_var95_pct']:.2f}%)."
        )
    if es99_pct > resolved_limits["max_es99_pct"]:
        violations.append(
            f"99% 1-Day ES ({es99_pct:.2f}% of value) exceeds CRO limit ({resolved_limits['max_es99_pct']:.2f}%)."
        )
    if worst_stress_loss_pct > resolved_limits["max_stress_loss_pct"]:
        violations.append(
            f"Worst stress scenario loss ({worst_stress_loss_pct:.2f}% of value) exceeds CRO limit ({resolved_limits['max_stress_loss_pct']:.2f}%)."
        )

    limit_status = "LIMIT_BREACH" if violations else "WITHIN_LIMITS"

    # Model-risk & data-quality warnings (never violations)
    warnings: list[str] = []
    n_returns = int(meta["n_returns"])
    bt = result["backtest"]
    bt_window = int(bt.get("window", meta.get("backtest_window", 250)))
    if bt.get("skipped"):
        warnings.append(f"Rolling backtest skipped: {bt.get('reason')}")
    else:
        rolling_tail_99 = bt_window * 0.01
        if rolling_tail_99 < 10.0:
            warnings.append(
                f"Noisy rolling 99% VaR: {bt_window}-day window holds only ~{rolling_tail_99:.1f} expected "
                "99% tail observations; Kupiec POF has low statistical power at 99%."
            )
        for conf_key, b in bt.get("results", {}).items():
            c_pct = f"{float(conf_key)*100:.0f}%"
            if float(b["kupiec_p"]) < 0.05:
                warnings.append(
                    f"Kupiec POF rejects {c_pct} VaR calibration (p={b['kupiec_p']:.3f} < 0.05)."
                )
            if "christoffersen_p" in b and float(b["christoffersen_p"]) < 0.05:
                warnings.append(
                    f"Christoffersen test detects {c_pct} breach clustering (LR={b['christoffersen_lr']:.3f}, p={b['christoffersen_p']:.3f} < 0.05)."
                )

    param99 = float(var_d["0.99"]["parametric"])
    hist99 = float(var_d["0.99"]["historical"])
    if param99 > 0 and abs(hist99 / param99 - 1.0) > 0.10:
        warnings.append(
            f"Fat-tail divergence at 99%: Historical VaR differs from Parametric VaR by {abs(hist99/param99 - 1.0)*100:.1f}%."
        )

    if math.floor(n_returns * 0.01) < 5:
        warnings.append(
            f"Very thin full-sample 99% tail: only {math.floor(n_returns * 0.01)} tail observations (< 5)."
        )
    if n_returns < 500:
        warnings.append(f"Short return history: {n_returns} daily returns (< 500).")

    corr = result["correlation_spike"]
    if corr.get("warning"):
        warnings.append(str(corr["warning"]))
    if corr.get("skipped") and corr.get("reason"):
        warnings.append(str(corr["reason"]))

    for note in meta.get("assumptions", []):
        if any(kw in note.lower() for kw in ("equal", "percent", "shortened", "inner join", "collinear", "singular")):
            warnings.append(note)
    for note in meta.get("unsupported", []):
        warnings.append(note)

    tickers = meta["tickers"]
    weights = meta.get("weights")
    if weights and len(weights) == len(tickers):
        alloc_str = ", ".join(f"{t} {w * 100:.1f}%" for t, w in zip(tickers, weights))
    else:
        alloc_str = ", ".join(tickers)
    lookback = meta.get("lookback_years")
    lookback_str = f"{lookback}y lookback" if lookback is not None else "custom window"

    badge = "🟢 WITHIN_LIMITS" if limit_status == "WITHIN_LIMITS" else "🔴 LIMIT_BREACH"
    scorecard_md = (
        f"**Interpreted Portfolio:** `{alloc_str}` | Value: `${v:,.0f}` | `{lookback_str}`\n\n"
        "### 🏛️ Portfolio Risk Officer Governance Scorecard\n\n"
        "| Governance Dimension | Assessment | Status |\n"
        "| :--- | :--- | :--- |\n"
        f"| **Portfolio** | `{', '.join(tickers)}` (`${v:,.0f}`) | Active Audit |\n"
        f"| **CRO Limit Verdict** | `{limit_status}` | {badge} |\n"
        f"| **95% 1-Day VaR (Max)** | `{var95_pct:.2f}%` (Limit ≤ `{resolved_limits['max_var95_pct']:.2f}%`) | "
        f"{'🟢 Compliant' if var95_pct <= resolved_limits['max_var95_pct'] else '🔴 Breach'} |\n"
        f"| **99% 1-Day ES (Max)** | `{es99_pct:.2f}%` (Limit ≤ `{resolved_limits['max_es99_pct']:.2f}%`) | "
        f"{'🟢 Compliant' if es99_pct <= resolved_limits['max_es99_pct'] else '🔴 Breach'} |\n"
        f"| **Worst Stress Loss** | `{worst_stress_loss_pct:.2f}%` (Limit ≤ `{resolved_limits['max_stress_loss_pct']:.2f}%`) | "
        f"{'🟢 Compliant' if worst_stress_loss_pct <= resolved_limits['max_stress_loss_pct'] else '🔴 Breach'} |\n\n"
    )

    return {
        "limit_status": limit_status,
        "violations": violations,
        "warnings": warnings,
        "metrics": {
            "var95_pct": round(var95_pct, 4),
            "es99_pct": round(es99_pct, 4),
            "worst_stress_loss_pct": round(worst_stress_loss_pct, 4),
        },
        "limits": resolved_limits,
        "scorecard_md": scorecard_md,
    }
