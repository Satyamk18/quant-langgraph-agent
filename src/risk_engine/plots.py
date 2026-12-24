"""Headless matplotlib visualizations for portfolio VaR, backtest, and correlation spike."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from .scenarios import BacktestResult


def _fmt_signed_usd(x: float, pos: object = None) -> str:
    del pos
    if x < 0:
        return f"-${abs(x):,.0f}"
    return f"${x:,.0f}"


def plot_distribution_with_var(
    port_ret: pd.Series,
    value: float,
    var_by_method: dict[str, dict[float, float]],
    path: str | Path,
) -> None:
    """Plot histogram of daily portfolio P&L ($) with VaR threshold lines."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pnl = port_ret.to_numpy(dtype=float) * value

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.hist(
        pnl,
        bins=60,
        color="#4C78A8",
        alpha=0.65,
        edgecolor="white",
        linewidth=0.4,
        label="Daily P&L",
    )

    styles = [
        ("Historical", 0.95, "#E45756", "--", "Hist 95% VaR"),
        ("Historical", 0.99, "#B22222", "-", "Hist 99% VaR"),
        ("Parametric", 0.95, "#F58518", "--", "Param 95% VaR"),
        ("Parametric", 0.99, "#8B4513", ":", "Param 99% VaR"),
    ]
    for method, conf, color, ls, label in styles:
        if method in var_by_method and conf in var_by_method[method]:
            val = var_by_method[method][conf]
            ax.axvline(-val, color=color, linestyle=ls, linewidth=1.8, label=f"{label}: -${val:,.0f}")

    ax.set_title("Daily Portfolio P&L Distribution with 1-Day VaR Thresholds")
    ax.set_xlabel("Daily Portfolio P&L (USD)")
    ax.set_ylabel("Frequency (Trading Days)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt_signed_usd))
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_backtest(
    bt: BacktestResult,
    conf: float,
    path: str | Path,
) -> None:
    """Plot daily portfolio loss, rolling historical VaR, and exceedance markers."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    tested = bt.var.notna()
    dates = bt.loss.index[tested]
    loss = bt.loss[tested]
    var_line = bt.var[tested]
    breach_mask = bt.breaches[tested]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(dates, loss, color="#6E7F91", linewidth=0.75, alpha=0.85, label="Daily Loss ($)")
    ax.plot(
        dates,
        var_line,
        color="#1F77B4",
        linewidth=1.6,
        label=f"Rolling {conf * 100:.0f}% Historical VaR ($)",
    )
    ax.scatter(
        dates[breach_mask],
        loss[breach_mask],
        color="#D62728",
        s=22,
        zorder=5,
        label=f"Breaches ({bt.n_breaches})",
    )

    ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.4)
    ax.set_title(
        f"Rolling {conf * 100:.0f}% Historical VaR Backtest — "
        f"{bt.n_breaches} Breaches / {bt.n_tested} Days ({bt.breach_rate * 100:.2f}%, "
        f"Expected {bt.expected_rate * 100:.2f}%)"
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Loss / VaR (USD)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_signed_usd))
    ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_corr_spike(
    baseline_var: dict[float, float],
    stressed_var: dict[float, float],
    rho: float,
    path: str | Path,
) -> None:
    """Plot grouped bar chart comparing baseline vs correlation-spike Parametric VaR."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    confs = sorted(baseline_var.keys())
    labels = [f"{c * 100:.0f}%" for c in confs]
    baseline = [float(baseline_var[c]) for c in confs]
    stressed = [float(stressed_var[c]) for c in confs]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars1 = ax.bar(x - width / 2, baseline, width, label="Baseline Parametric VaR", color="#4C78A8")
    bars2 = ax.bar(x + width / 2, stressed, width, label=f"Stressed VaR (rho = {rho:.2f})", color="#E45756")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"${h:,.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_title(f"Parametric VaR: Baseline vs Correlation Spike (rho = {rho:.2f})")
    ax.set_xlabel("Confidence Level")
    ax.set_ylabel("1-Day VaR Loss (USD)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt_signed_usd))
    ax.legend(loc="upper left", fontsize=9, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
