"""Deterministic formatting, FACTS block builder, grounding check, and template fallback."""

from __future__ import annotations

import re
from typing import Any

_DOLLAR_RE = re.compile(r"\$\s?([\d,]+(?:\.\d+)?)\s?([kKmM])?")


def format_usd(amount: float) -> str:
    """Formats a dollar amount cleanly (e.g. $28,265 or -$71,500)."""
    if amount < 0:
        return f"-${abs(amount):,.0f}"
    return f"${amount:,.0f}"


def build_facts_block(result: dict[str, Any], review: dict[str, Any]) -> str:
    """Constructs a pre-formatted, verbatim FACTS block for the report LLM."""
    meta = result["meta"]
    var_d = result["var"]
    corr = result["correlation_spike"]
    bt = result["backtest"]
    limits = review["limits"]
    m = review["metrics"]

    lines = [
        f"Portfolio Value: {format_usd(meta['portfolio_value'])}",
        "Positions: " + ", ".join(f"{t}: {format_usd(v)}" for t, v in meta["positions"].items()),
        f"Data Window: {meta['data_start']} to {meta['data_end']} ({meta['n_returns']} daily returns, source: {meta['data_source']})",
        f"Horizon: {meta['horizon_days']} day | MC Simulations: {meta['mc_simulations']} | Seed: {meta['seed']}",
        "",
        "1-Day VaR & ES:",
    ]
    for conf_key in ("0.95", "0.99"):
        c_pct = f"{float(conf_key) * 100:.0f}%"
        row = var_d[conf_key]
        lines.append(
            f"  {c_pct}: Historical VaR={format_usd(row['historical'])}, "
            f"Parametric VaR={format_usd(row['parametric'])}, "
            f"Monte Carlo VaR={format_usd(row['monte_carlo'])}, "
            f"Parametric ES={format_usd(row['parametric_es'])}, "
            f"Historical ES={format_usd(row['historical_es'])}"
        )

    lines.append("")
    lines.append("Stress Scenarios:")
    for sc in result["scenarios"]:
        lines.append(f"  {sc['name']}: {format_usd(sc['pnl'])} ({sc['pnl_pct']:+.2f}%)")

    lines.append("")
    if corr["skipped"]:
        lines.append(f"Correlation Spike: Skipped ({corr['reason']})")
    else:
        lines.append(
            f"Correlation Spike (rho={corr['rho']:.2f}, baseline avg corr={corr['baseline_avg_corr']:.2f}): "
            f"95% {format_usd(corr['baseline_var']['0.95'])} -> {format_usd(corr['stressed_var']['0.95'])} ({corr['increase_pct']['0.95']:+.2f}%), "
            f"99% {format_usd(corr['baseline_var']['0.99'])} -> {format_usd(corr['stressed_var']['0.99'])} ({corr['increase_pct']['0.99']:+.2f}%)"
        )

    lines.append("")
    if bt["skipped"]:
        lines.append(f"Rolling Backtest: Skipped ({bt['reason']})")
    else:
        lines.append(f"Rolling Backtest (window={bt['window']}d):")
        for conf_key in ("0.95", "0.99"):
            b = bt["results"][conf_key]
            c_pct = f"{float(conf_key) * 100:.0f}%"
            lines.append(
                f"  {c_pct}: tested={b['n_tested']}, breaches={b['n_breaches']} ({b['breach_rate'] * 100:.2f}% vs expected {b['expected_rate'] * 100:.2f}%), "
                f"Kupiec LR={b['kupiec_lr']:.3f}, p={b['kupiec_p']:.3f}, breaches_by_year={b['breaches_by_year']}"
            )

    lines.extend([
        "",
        f"CRO Verdict: {review['limit_status']}",
        f"Metrics vs Limits: 95% VaR={m['var95_pct']:.2f}% (limit {limits['max_var95_pct']:.2f}%), "
        f"99% ES={m['es99_pct']:.2f}% (limit {limits['max_es99_pct']:.2f}%), "
        f"Worst Stress Loss={m['worst_stress_loss_pct']:.2f}% (limit {limits['max_stress_loss_pct']:.2f}%)",
        f"Violations: {review['violations'] or ['None']}",
        f"Warnings: {review['warnings'] or ['None']}",
        f"Assumptions: {meta['assumptions']}",
        f"Unsupported: {meta['unsupported'] or ['None']}",
    ])
    return "\n".join(lines)


def _allowed_dollar_values(result: dict[str, Any]) -> list[float]:
    allowed: list[float] = [float(result["meta"]["portfolio_value"])]
    allowed.extend(float(v) for v in result["meta"]["positions"].values())
    for row in result["var"].values():
        allowed.extend(float(v) for v in row.values())
    for sc in result["scenarios"]:
        allowed.append(abs(float(sc["pnl"])))
    corr = result["correlation_spike"]
    if not corr.get("skipped"):
        allowed.extend(float(v) for v in corr["baseline_var"].values())
        allowed.extend(float(v) for v in corr["stressed_var"].values())
    return allowed


def check_narrative_grounding(narrative: str, result: dict[str, Any]) -> bool:
    """Verifies every dollar amount in an LLM narrative matches a computed figure."""
    if not narrative or not narrative.strip():
        return False
    allowed = _allowed_dollar_values(result)
    for match in _DOLLAR_RE.finditer(narrative):
        raw_num = match.group(1).replace(",", "")
        suffix = (match.group(2) or "").lower()
        try:
            val = float(raw_num)
        except ValueError:
            return False
        if suffix == "k":
            val *= 1_000.0
        elif suffix == "m":
            val *= 1_000_000.0

        if not any(abs(val - ref) <= max(1.0, 0.001 * abs(ref)) for ref in allowed):
            return False
    return True


def render_template_report(result: dict[str, Any], review: dict[str, Any], *, fallback_note: bool = False) -> str:
    """Deterministic markdown report built directly from computed result figures."""
    meta = result["meta"]
    var_d = result["var"]
    corr = result["correlation_spike"]
    bt = result["backtest"]

    lines = [
        "### Portfolio Risk & Stress Test Summary",
        f"- **Portfolio**: {format_usd(meta['portfolio_value'])} across `{', '.join(meta['tickers'])}`",
        f"- **Sample**: `{meta['data_start']}` to `{meta['data_end']}` ({meta['n_returns']} daily returns, {meta['data_source']})",
        f"- **CRO Verdict**: `{review['limit_status']}`",
        "",
        "#### 1-Day VaR & Expected Shortfall",
        "| Method | 95% | 99% |",
        "| :--- | ---: | ---: |",
        f"| Historical VaR | {format_usd(var_d['0.95']['historical'])} | {format_usd(var_d['0.99']['historical'])} |",
        f"| Parametric VaR | {format_usd(var_d['0.95']['parametric'])} | {format_usd(var_d['0.99']['parametric'])} |",
        f"| Monte Carlo VaR | {format_usd(var_d['0.95']['monte_carlo'])} | {format_usd(var_d['0.99']['monte_carlo'])} |",
        f"| Parametric ES | {format_usd(var_d['0.95']['parametric_es'])} | {format_usd(var_d['0.99']['parametric_es'])} |",
        f"| Historical ES | {format_usd(var_d['0.95']['historical_es'])} | {format_usd(var_d['0.99']['historical_es'])} |",
        "",
        "#### Stress Scenarios & Correlation Spike",
    ]
    for sc in result["scenarios"]:
        lines.append(f"- **{sc['name']}**: {format_usd(sc['pnl'])} ({sc['pnl_pct']:+.2f}%)")
    if corr["skipped"]:
        lines.append(f"- **Correlation Spike**: Skipped ({corr['reason']})")
    else:
        lines.append(
            f"- **Correlation Spike (rho={corr['rho']:.2f})**: 95% {format_usd(corr['baseline_var']['0.95'])} → "
            f"{format_usd(corr['stressed_var']['0.95'])} ({corr['increase_pct']['0.95']:+.2f}%)"
        )

    lines.append("")
    lines.append("#### Rolling Backtest & Model Risk")
    if bt["skipped"]:
        lines.append(f"- Skipped: {bt['reason']}")
    else:
        for conf_key in ("0.95", "0.99"):
            b = bt["results"][conf_key]
            lines.append(
                f"- **{float(conf_key)*100:.0f}%**: {b['n_breaches']}/{b['n_tested']} breaches "
                f"({b['breach_rate']*100:.2f}% vs {b['expected_rate']*100:.2f}% expected, Kupiec p={b['kupiec_p']:.3f})"
            )

    if review["violations"]:
        lines.append("\n**Limit Violations:** " + "; ".join(review["violations"]))
    if review["warnings"]:
        lines.append("\n**Model-Risk Warnings:** " + "; ".join(review["warnings"]))
    lines.append(
        "\n*Note: VaR is a quantile threshold, not a worst-case loss; normal assumptions understate fat-tail risk.*"
    )
    if meta["assumptions"]:
        lines.append("*Assumptions:* " + "; ".join(meta["assumptions"]))
    if meta["unsupported"]:
        lines.append("*Unsupported:* " + "; ".join(meta["unsupported"]))
    if fallback_note:
        lines.append("\n*Narrative replaced by verified deterministic template after grounding check.*")
    return "\n".join(lines)
