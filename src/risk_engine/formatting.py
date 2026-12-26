"""Deterministic formatting, tables, FACTS block, strict grounding check, and fallback."""

from __future__ import annotations

import re
from typing import Any, Optional

_DOLLAR_RE = re.compile(r"\$\s?([\d,]+(?:\.\d+)?)\s?([kKmM])?")
_PCT_RE = re.compile(r"(?<![A-Za-z0-9])([+-]?\d+(?:\.\d+)?)\s*%")
_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9.$])([+-]?\d+\.\d+)(?!\s*%)")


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
        f"Data Window: {meta['data_start']} to {meta['data_end']} ({meta['n_returns']} daily returns starting {meta.get('returns_start', meta['data_start'])}, source: {meta['data_source']})",
        f"Horizon: {meta['horizon_days']} day | MC Simulations: {meta['mc_simulations']} | Seed: {meta['seed']}",
        "Mean convention: Monte Carlo uses sample mean (mu); Parametric VaR uses zero mean (mu = 0).",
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
        lines.append(
            f"Rolling Backtest (window={bt['window']}d; note: ~{bt['window']*0.01:.1f} expected 99% tail obs per window -> low power at 99%):"
        )
        for conf_key in ("0.95", "0.99"):
            b = bt["results"][conf_key]
            c_pct = f"{float(conf_key) * 100:.0f}%"
            ind_str = (
                f", Christoffersen ind LR={b['christoffersen_lr']:.3f} p={b['christoffersen_p']:.3f}, "
                f"CC LR={b['cc_lr']:.3f} p={b['cc_p']:.3f}"
                if "christoffersen_p" in b
                else ""
            )
            lines.append(
                f"  {c_pct}: tested={b['n_tested']}, breaches={b['n_breaches']} ({b['breach_rate'] * 100:.2f}% vs expected {b['expected_rate'] * 100:.2f}%), "
                f"Kupiec LR={b['kupiec_lr']:.3f}, p={b['kupiec_p']:.3f}{ind_str}, breaches_by_year={b['breaches_by_year']}"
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


def _allowed_percent_values(result: dict[str, Any], review: Optional[dict[str, Any]]) -> list[float]:
    meta = result["meta"]
    allowed: list[float] = [1.0, 5.0, 10.0, 95.0, 99.0, 100.0]
    allowed.extend(float(w) * 100.0 for w in meta.get("weights", []))
    for sc in result["scenarios"]:
        allowed.append(abs(float(sc["pnl_pct"])))
        for sv in (sc.get("shocks") or {}).values():
            allowed.append(abs(float(sv)) * 100.0)
    corr = result["correlation_spike"]
    if not corr.get("skipped"):
        allowed.extend(abs(float(v)) for v in corr.get("increase_pct", {}).values())
    bt = result["backtest"]
    if not bt.get("skipped"):
        for b in bt.get("results", {}).values():
            allowed.append(float(b["breach_rate"]) * 100.0)
            allowed.append(float(b["expected_rate"]) * 100.0)
    if review:
        allowed.extend(float(v) for v in (review.get("metrics") or {}).values())
        allowed.extend(float(v) for v in (review.get("limits") or {}).values())
    return allowed


def _allowed_decimal_values(result: dict[str, Any], review: Optional[dict[str, Any]]) -> list[float]:
    allowed: list[float] = [0.05, 0.01, 0.95, 0.99]
    corr = result["correlation_spike"]
    if corr.get("rho") is not None:
        allowed.append(abs(float(corr["rho"])))
    if corr.get("baseline_avg_corr") is not None:
        allowed.append(abs(float(corr["baseline_avg_corr"])))
    for row in (result.get("baseline_correlation") or {}).get("matrix", []):
        for val in row:
            allowed.append(abs(float(val)))
    bt = result["backtest"]
    if not bt.get("skipped"):
        for b in bt.get("results", {}).values():
            for key in ("kupiec_lr", "kupiec_p", "christoffersen_lr", "christoffersen_p", "cc_lr", "cc_p"):
                if key in b and b[key] is not None:
                    allowed.append(abs(float(b[key])))
    if review:
        for v in (review.get("metrics") or {}).values():
            allowed.append(abs(float(v)))
        for v in (review.get("limits") or {}).values():
            allowed.append(abs(float(v)))
    return allowed


def _matches_any(val: float, allowed: list[float], *, abs_tol: float = 1.0, rel_tol: float = 0.001) -> bool:
    return any(abs(val - ref) <= max(abs_tol, rel_tol * abs(ref)) for ref in allowed)


def _check_clause_label_binding(clause: str, amount: float, result: dict[str, Any]) -> bool:
    """When a clause names a specific VaR/ES method and confidence level, verify the $ matches it."""
    cl = clause.lower()
    conf = "0.95" if "95%" in cl or "95 " in cl else ("0.99" if "99%" in cl or "99 " in cl else None)
    if conf is None or conf not in result.get("var", {}):
        return True
    row = result["var"][conf]
    method_key: Optional[str] = None
    if "expected shortfall" in cl or " es " in cl or "cvar" in cl:
        if "historical" in cl:
            method_key = "historical_es"
        elif "parametric" in cl:
            method_key = "parametric_es"
    elif "var" in cl:
        if "historical" in cl:
            method_key = "historical"
        elif "parametric" in cl:
            method_key = "parametric"
        elif "monte carlo" in cl:
            method_key = "monte_carlo"
    if method_key is None:
        return True
    expected = float(row[method_key])
    return abs(amount - expected) <= max(1.0, 0.001 * expected)


def check_narrative_grounding(
    narrative: str,
    result: dict[str, Any],
    review: Optional[dict[str, Any]] = None,
) -> bool:
    """Validates dollars (with label binding), percentages, and decimal metrics in LLM prose."""
    if not narrative or not narrative.strip():
        return False

    allowed_usd = _allowed_dollar_values(result)
    allowed_pct = _allowed_percent_values(result, review)
    allowed_dec = _allowed_decimal_values(result, review)

    for sentence in re.split(r"(?<=[.!?])\s+|\n+", narrative):
        # 1. Dollar checks + label-to-value binding
        for match in _DOLLAR_RE.finditer(sentence):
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
            if not _matches_any(val, allowed_usd, abs_tol=1.0, rel_tol=0.001):
                return False
            # Bind labels using the local window right before the dollar figure so
            # "Portfolio of $1,000,000 shows parametric 95% VaR of $28,265" validates each figure properly.
            prefix = sentence[max(0, match.start() - 48) : match.start()]
            if not _check_clause_label_binding(prefix, val, result):
                return False

        # 2. Percentage checks
        for match in _PCT_RE.finditer(sentence):
            try:
                pct = abs(float(match.group(1)))
            except ValueError:
                return False
            if not _matches_any(pct, allowed_pct, abs_tol=0.05, rel_tol=0.005):
                return False

        # 3. Standalone decimal checks (correlations, p-values, LR stats)
        stripped = _PCT_RE.sub("", _DOLLAR_RE.sub("", sentence))
        for match in _DECIMAL_RE.finditer(stripped):
            try:
                dec = abs(float(match.group(1)))
            except ValueError:
                return False
            if not _matches_any(dec, allowed_dec, abs_tol=0.01, rel_tol=0.01):
                return False

    return True


def render_deterministic_tables(result: dict[str, Any], review: dict[str, Any]) -> str:
    """Renders 100% deterministic markdown tables and modelling limits (zero LLM math)."""
    meta = result["meta"]
    var_d = result["var"]
    corr = result["correlation_spike"]
    bt = result["backtest"]

    lines = [
        f"- **Data Window (prices):** `{meta['data_start']}` to `{meta['data_end']}` "
        f"(`{meta['n_returns']}` daily returns from `{meta.get('returns_start', meta['data_start'])}`, {meta['data_source']})",
        "",
        "#### 1-Day VaR & Expected Shortfall (Deterministic)",
        "| Method | 95% | 99% |",
        "| :--- | ---: | ---: |",
        f"| Historical VaR | {format_usd(var_d['0.95']['historical'])} | {format_usd(var_d['0.99']['historical'])} |",
        f"| Parametric VaR (μ=0) | {format_usd(var_d['0.95']['parametric'])} | {format_usd(var_d['0.99']['parametric'])} |",
        f"| Monte Carlo VaR (sample μ) | {format_usd(var_d['0.95']['monte_carlo'])} | {format_usd(var_d['0.99']['monte_carlo'])} |",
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
        avg_c = corr.get("baseline_avg_corr")
        avg_c_str = f"{avg_c:.2f}" if avg_c is not None else "N/A"
        lines.append(
            f"- **Correlation Spike (ρ={corr['rho']:.2f}, baseline avg ρ={avg_c_str})**: "
            f"95% {format_usd(corr['baseline_var']['0.95'])} → {format_usd(corr['stressed_var']['0.95'])} ({corr['increase_pct']['0.95']:+.2f}%), "
            f"99% {format_usd(corr['baseline_var']['0.99'])} → {format_usd(corr['stressed_var']['0.99'])} ({corr['increase_pct']['0.99']:+.2f}%)"
        )

    lines.append("")
    lines.append("#### Rolling Backtest & Independence Tests")
    if bt["skipped"]:
        lines.append(f"- Skipped: {bt['reason']}")
    else:
        for conf_key in ("0.95", "0.99"):
            b = bt["results"][conf_key]
            ind_part = (
                f", Christoffersen ind p={b['christoffersen_p']:.3f}, CC p={b['cc_p']:.3f}"
                if "christoffersen_p" in b
                else ""
            )
            lines.append(
                f"- **{float(conf_key)*100:.0f}%**: {b['n_breaches']}/{b['n_tested']} breaches "
                f"({b['breach_rate']*100:.2f}% vs {b['expected_rate']*100:.2f}% expected, Kupiec LR={b['kupiec_lr']:.3f}, p={b['kupiec_p']:.3f}{ind_part})"
            )

    if review.get("violations"):
        lines.append("\n**Limit Violations:** " + "; ".join(review["violations"]))
    if review.get("warnings"):
        lines.append("\n**Model-Risk Warnings:** " + "; ".join(review["warnings"]))

    bt_window = int(bt.get("window", meta.get("backtest_window", 250)))
    bt_tail_99 = bt_window * 0.01
    lines.extend([
        "",
        "#### Modelling Limits & Conventions",
        "- VaR is a quantile threshold, **not** a worst-case loss; normal assumptions understate fat-tail risk.",
        "- **Monte Carlo uses the sample mean (μ)** while **Parametric VaR uses zero mean (μ = 0)**, so positive drift lowers MC VaR relative to Parametric VaR.",
        f"- **Kupiec POF has low statistical power at 99%**: a {bt_window}-day window ≈ {bt_tail_99:.1f} expected 99% tail days.",
        "- **Correlation spike direction**: when baseline average correlation already meets or exceeds target ρ, stressed VaR can equal or fall below baseline.",
    ])
    if meta.get("assumptions"):
        lines.append("- **Assumptions:** " + "; ".join(meta["assumptions"]))
    if meta.get("unsupported"):
        lines.append("- **Unsupported:** " + "; ".join(meta["unsupported"]))
    return "\n".join(lines)


def render_template_report(
    result: dict[str, Any],
    review: dict[str, Any],
    *,
    fallback_note: bool = False,
) -> str:
    """Deterministic markdown report built directly from computed result figures."""
    text = "### Portfolio Risk & Stress Test Summary\n\n" + render_deterministic_tables(result, review)
    if fallback_note:
        text += "\n\n*Narrative replaced by verified deterministic template after grounding check.*"
    return text
