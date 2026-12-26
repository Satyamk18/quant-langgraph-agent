"""Deterministic formatting, tables, FACTS block, strict grounding check, and fallback."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Optional

_DOLLAR_RE = re.compile(
    r"\$\s?([\d,]+(?:\.\d+)?)\s?([kKmM])?"
    r"|(?<![A-Za-z0-9.$])([\d,]+(?:\.\d+)?)\s?([kKmM])?\s+(?:dollars?|usd)\b",
    re.IGNORECASE,
)
_PCT_RE = re.compile(r"(?<![A-Za-z0-9])([+-]?\d+(?:\.\d+)?)\s*%")
_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9.$])([+-]?\d+\.\d+)(?!\s*%)")
_YEAR_RE = re.compile(r"(?<!\d)(20\d{2}|2100)(?!\d)")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_BARE_INT_TOKEN_RE = re.compile(r"^\d[\d,]*$")

_COUNT_KEYWORDS = frozenset({
    "breach",
    "breaches",
    "exceedance",
    "exceedances",
    "tested",
    "days",
    "day",
    "observations",
    "returns",
    "years",
    "year",
    "assets",
    "tickers",
})

_UNITS_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}
_TEENS_WORDS: dict[str, int] = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS_WORDS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


def _build_number_word_map() -> tuple[dict[str, int], re.Pattern[str]]:
    mapping: dict[str, int] = {"one hundred": 100, "dozen": 12}
    for tens_w, tens_v in _TENS_WORDS.items():
        for unit_w, unit_v in _UNITS_WORDS.items():
            if unit_v == 0:
                continue
            mapping[f"{tens_w}-{unit_w}"] = tens_v + unit_v
            mapping[f"{tens_w} {unit_w}"] = tens_v + unit_v
    mapping.update(_TENS_WORDS)
    mapping.update(_TEENS_WORDS)
    mapping.update(_UNITS_WORDS)
    # Longest phrases first so "twenty-two" / "one hundred" match before "twenty" / "one".
    ordered = sorted(mapping.keys(), key=len, reverse=True)
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in ordered) + r")\b", re.IGNORECASE)
    return mapping, pattern


_NUMBER_WORD_MAP, _NUMBER_WORD_RE = _build_number_word_map()


def _normalize_number_words(text: str) -> str:
    return _NUMBER_WORD_RE.sub(lambda m: str(_NUMBER_WORD_MAP[m.group(1).lower()]), text)


def format_usd(amount: float) -> str:
    """Formats a dollar amount cleanly (e.g. $28,265 or -$71,500)."""
    if amount < 0:
        return f"-${abs(amount):,.0f}"
    return f"${amount:,.0f}"


def build_slot_table(
    result: dict[str, Any],
    review: Optional[dict[str, Any]] = None,
) -> dict[str, str]:
    """Builds the authoritative mapping of slot names to pre-formatted verified strings.

    Only emits slots whose source value exists (omits correlation-spike slots when skipped
    or baseline_avg_corr is None, omits backtest slots when skipped, etc.).
    """
    slots: dict[str, str] = {}
    meta = result.get("meta") or {}
    if meta.get("portfolio_value") is not None:
        slots["portfolio_value"] = format_usd(float(meta["portfolio_value"]))
    if meta.get("n_returns") is not None:
        slots["n_returns"] = f"{int(meta['n_returns']):,}"
    if meta.get("data_start"):
        slots["data_start"] = str(meta["data_start"])
    if meta.get("data_end"):
        slots["data_end"] = str(meta["data_end"])

    var_d = result.get("var") or {}
    for conf_key, lvl in (("0.95", "95"), ("0.99", "99")):
        row = var_d.get(conf_key)
        if not row:
            continue
        for method in ("historical", "parametric", "monte_carlo"):
            if row.get(method) is not None:
                slots[f"var_{lvl}_{method}"] = format_usd(float(row[method]))
        for method in ("historical", "parametric"):
            es_key = f"{method}_es"
            if row.get(es_key) is not None:
                slots[f"es_{lvl}_{method}"] = format_usd(float(row[es_key]))

    for idx, sc in enumerate(result.get("scenarios") or [], start=1):
        if sc.get("name") is not None:
            slots[f"scenario_{idx}_name"] = str(sc["name"])
        if sc.get("pnl") is not None:
            slots[f"scenario_{idx}_pnl"] = format_usd(float(sc["pnl"]))
        if sc.get("pnl_pct") is not None:
            slots[f"scenario_{idx}_pnl_pct"] = f"{float(sc['pnl_pct']):.2f}%"

    corr = result.get("correlation_spike") or {}
    if not corr.get("skipped"):
        if corr.get("rho") is not None:
            slots["spike_rho"] = f"{float(corr['rho']):.2f}"
        if corr.get("baseline_avg_corr") is not None:
            slots["spike_baseline_avg_corr"] = f"{float(corr['baseline_avg_corr']):.2f}"
        for conf_key, lvl in (("0.95", "95"), ("0.99", "99")):
            b_var = (corr.get("baseline_var") or {}).get(conf_key)
            s_var = (corr.get("stressed_var") or {}).get(conf_key)
            inc = (corr.get("increase_pct") or {}).get(conf_key)
            if b_var is not None:
                slots[f"spike_baseline_var_{lvl}"] = format_usd(float(b_var))
            if s_var is not None:
                slots[f"spike_stressed_var_{lvl}"] = format_usd(float(s_var))
            if inc is not None:
                slots[f"spike_increase_pct_{lvl}"] = f"{float(inc):.2f}%"

    bt = result.get("backtest") or {}
    if not bt.get("skipped"):
        bt_results = bt.get("results") or {}
        for conf_key, lvl in (("0.95", "95"), ("0.99", "99")):
            b = bt_results.get(conf_key)
            if not b:
                continue
            if b.get("n_breaches") is not None:
                slots[f"bt_{lvl}_breaches"] = f"{int(b['n_breaches']):,}"
            if b.get("n_tested") is not None:
                slots[f"bt_{lvl}_tested"] = f"{int(b['n_tested']):,}"
            if b.get("breach_rate") is not None:
                slots[f"bt_{lvl}_rate_pct"] = f"{float(b['breach_rate']) * 100.0:.2f}%"
            if b.get("expected_rate") is not None:
                slots[f"bt_{lvl}_expected_pct"] = f"{float(b['expected_rate']) * 100.0:.2f}%"
            for src_key, slot_suffix in (
                ("kupiec_p", "kupiec_p"),
                ("christoffersen_p", "ind_p"),
                ("cc_p", "cc_p"),
            ):
                if b.get(src_key) is not None:
                    slots[f"bt_{lvl}_{slot_suffix}"] = f"{float(b[src_key]):.3f}"
            for yr, cnt in (b.get("breaches_by_year") or {}).items():
                slots[f"bt_{lvl}_breaches_{yr}"] = f"{int(cnt):,}"

    if review:
        m = review.get("metrics") or {}
        if m.get("var95_pct") is not None:
            slots["var95_pct_of_value"] = f"{float(m['var95_pct']):.2f}%"
        if m.get("es99_pct") is not None:
            slots["es99_pct_of_value"] = f"{float(m['es99_pct']):.2f}%"
        if m.get("worst_stress_loss_pct") is not None:
            slots["worst_stress_loss_pct"] = f"{float(m['worst_stress_loss_pct']):.2f}%"

        limits = review.get("limits") or {}
        if limits.get("max_var95_pct") is not None:
            slots["limit_var95_pct"] = f"{float(limits['max_var95_pct']):.2f}%"
        if limits.get("max_es99_pct") is not None:
            slots["limit_es99_pct"] = f"{float(limits['max_es99_pct']):.2f}%"
        if limits.get("max_stress_loss_pct") is not None:
            slots["limit_stress_loss_pct"] = f"{float(limits['max_stress_loss_pct']):.2f}%"

        if review.get("limit_status") is not None:
            slots["limit_status"] = str(review["limit_status"])

    return slots


def build_facts_block(result: dict[str, Any], review: dict[str, Any]) -> str:
    """Constructs a FACTS block listing every available slot as `slot_name = value`."""
    meta = result["meta"]
    bt = result["backtest"]
    corr = result["correlation_spike"]
    slots = build_slot_table(result, review)

    bt_window = int(bt.get("window", meta.get("backtest_window", 250)))
    lookback = meta.get("lookback_years")
    tickers_str = ", ".join(meta.get("tickers") or [])

    lines = [
        f"Tickers: {tickers_str}",
        f"Horizon label: 1-day | Window label: {bt_window}-day"
        + (f" | Lookback label: {lookback}-year" if lookback is not None else ""),
        f"Data source: {meta.get('data_source', 'unknown')}",
        "Mean convention: Monte Carlo uses sample mean (mu); Parametric VaR uses zero mean (mu = 0).",
        f"Correlation spike status: {'Skipped (' + str(corr.get('reason')) + ')' if corr.get('skipped') else 'Available'}",
        f"Rolling backtest status: {'Skipped (' + str(bt.get('reason')) + ')' if bt.get('skipped') else 'Available'}",
        f"Violations: {review.get('violations') or ['None']}",
        f"Warnings: {review.get('warnings') or ['None']}",
        f"Assumptions: {meta.get('assumptions') or ['None']}",
        f"Unsupported: {meta.get('unsupported') or ['None']}",
        "",
        "SLOTS (cite figures ONLY using {{slot_name}}):",
    ]
    for k, v in slots.items():
        lines.append(f"{k} = {v}")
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


def _allowed_integer_values(result: dict[str, Any]) -> set[int]:
    """Allowed exact integer counts derived strictly from the computed result."""
    meta = result.get("meta") or {}
    allowed: set[int] = {1, 95, 99}
    if meta.get("n_returns") is not None:
        allowed.add(int(meta["n_returns"]))
    if meta.get("lookback_years") is not None:
        allowed.add(int(meta["lookback_years"]))
    allowed.add(len(meta.get("tickers") or []))

    bt = result.get("backtest") or {}
    bt_window = bt.get("window", meta.get("backtest_window"))
    if bt_window is not None:
        allowed.add(int(bt_window))
    if not bt.get("skipped"):
        for b in (bt.get("results") or {}).values():
            if b.get("n_breaches") is not None:
                allowed.add(int(b["n_breaches"]))
            if b.get("n_tested") is not None:
                allowed.add(int(b["n_tested"]))
            for yr, cnt in (b.get("breaches_by_year") or {}).items():
                try:
                    allowed.add(int(yr))
                except (TypeError, ValueError):
                    pass
                allowed.add(int(cnt))
    return allowed


def _allowed_years(result: dict[str, Any]) -> set[int]:
    """Allowed 4-digit years from the data window and breaches_by_year keys."""
    meta = result.get("meta") or {}
    years: set[int] = set()
    start_s = meta.get("data_start")
    end_s = meta.get("data_end")
    if isinstance(start_s, str) and isinstance(end_s, str) and len(start_s) >= 4 and len(end_s) >= 4:
        try:
            y0, y1 = int(start_s[:4]), int(end_s[:4])
            years.update(range(min(y0, y1), max(y0, y1) + 1))
        except ValueError:
            pass
    for key in ("returns_start", "as_of"):
        val = meta.get(key)
        if isinstance(val, str) and len(val) >= 4:
            try:
                years.add(int(val[:4]))
            except ValueError:
                pass
    bt = result.get("backtest") or {}
    if not bt.get("skipped"):
        for b in (bt.get("results") or {}).values():
            for yr in (b.get("breaches_by_year") or {}).keys():
                try:
                    years.add(int(yr))
                except (TypeError, ValueError):
                    pass
    return years


def _mask_scenario_names(sentence: str, result: dict[str, Any]) -> str:
    """Masks exact computed scenario labels (e.g. '2008-style equity shock') before year/int scans."""
    out = sentence
    for sc in result.get("scenarios") or []:
        name = sc.get("name")
        if name:
            out = re.sub(re.escape(str(name)), " __SCENARIO__ ", out, flags=re.IGNORECASE)
    return out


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
    if abs(amount - expected) <= max(1.0, 0.001 * expected):
        return True
    # Allow the target of a correlation-spike range phrasing: "raises 95% Parametric VaR from $28,265 to $30,025".
    corr = result.get("correlation_spike") or {}
    if not corr.get("skipped") and conf in (corr.get("stressed_var") or {}):
        if re.search(r"\bfrom\s+\$[\d,.]+[kKmM]?\s+to\s*$", cl):
            stressed = float(corr["stressed_var"][conf])
            if abs(amount - stressed) <= max(1.0, 0.001 * stressed):
                return True
    return False


_SLOT_TOKEN_RE = re.compile(r"\{\{([^}]*)\}\}")
_VALID_SLOT_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")
_SMALL_INT_WORDS: dict[int, str] = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}
_ALLOWED_NON_ASCII = frozenset("ρμσΣ→—–’‘“”…≥≤≈×±·•§°")
_FRACTION_THIRD_RE = re.compile(r"\b(?:a|one|two)\s+third\b", re.IGNORECASE)

_BANNED_NUMBER_WORDS_RE = re.compile(
    r"\b("
    # Cardinals & counts
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million|billion|dozen|once|twice|thrice|"
    r"percent|pct|"
    # Ordinals fourth..hundredth (first/second/third remain allowed as discourse markers)
    r"fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|"
    r"thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|"
    r"twentieth|thirtieth|fortieth|fiftieth|sixtieth|seventieth|eightieth|ninetieth|hundredth|"
    # Fractions & multipliers
    r"half|halves|quarter|quarters|thirds|fifths|tenths|"
    r"double|doubled|doubling|triple|tripled|quadruple|quadrupled|[a-z]+fold|"
    # Common ASCII Spanish number words (defence alongside non-ASCII letter rejection)
    r"cero|uno|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|doce|"
    r"veinte|treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa|cien|ciento|mil|millon|millones"
    r")\b",
    re.IGNORECASE,
)


# Authoritative slot-family affinity table (E1): each slot name must match a family regex,
# and the nearest preceding family keyword in the sentence must belong to that slot's family.
_SLOT_AFFINITY: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"^var_\d+_", ("var", "value-at-risk", "value at risk")),
    (r"^es_\d+_", ("es", "expected shortfall", "cvar", "shortfall")),
    (r"^scenario_\d+_(?:name|pnl|pnl_pct)$", ("scenario", "stress", "shock", "drawdown", "p&l", "pnl")),
    (r"^bt_\d+_breaches(?:_\d{4})?$", ("breach", "breaches", "exceedance", "exceedances", "exceeded")),
    (r"^(?:bt_\d+_tested|n_returns)$", ("tested", "days", "observations", "sample", "returns")),
    (r"^bt_\d+_rate_pct$", ("rate", "frequency", "proportion", "share")),
    (r"^bt_\d+_expected_pct$", ("expected", "target")),
    (r"^bt_\d+_(?:kupiec_p|ind_p|cc_p)$", ("p-value", "p value", "kupiec", "christoffersen", "independence", "coverage")),
    (r"^(?:spike_(?:baseline|stressed)_var_\d+|spike_increase_pct_\d+)$", ("spike", "correlation", "stressed", "baseline")),
    (r"^spike_(?:rho|baseline_avg_corr)$", ("correlation", "rho")),
    (r"^(?:var95_pct_of_value|es99_pct_of_value|worst_stress_loss_pct|limit_.*)$", ("limit", "limits", "policy", "cro", "verdict", "nav")),
    (r"^portfolio_value$", ("portfolio", "value", "nav")),
    (r"^data_(?:start|end)$", ("data", "window", "sample", "period", "from", "to", "through")),
)

_COMPILED_SLOT_AFFINITY: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = tuple(
    (re.compile(pat), frozenset(kws)) for pat, kws in _SLOT_AFFINITY
)
_ALL_AFFINITY_KEYWORDS: tuple[str, ...] = tuple(
    sorted({kw for _, kws in _SLOT_AFFINITY for kw in kws}, key=len, reverse=True)
)
_AFFINITY_KEYWORD_RE = re.compile(
    r"(?<![A-Za-z0-9&])(" + "|".join(re.escape(k) for k in _ALL_AFFINITY_KEYWORDS) + r")(?![A-Za-z0-9&])",
    re.IGNORECASE,
)
_DATE_ONLY_PREPOSITIONS = frozenset({"from", "to", "through"})
_DATA_FAMILY_IDX = len(_SLOT_AFFINITY) - 1
_COMPARATIVE_CONNECTOR_RE = re.compile(
    r"^\s*(?:against|versus|vs\.?|and|or|to|from|through|[,;:()\-—–])*\s*$",
    re.IGNORECASE,
)


def _slot_affinity_family(slot_name: str) -> Optional[tuple[int, frozenset[str]]]:
    for idx, (pat, kws) in enumerate(_COMPILED_SLOT_AFFINITY):
        if pat.match(slot_name):
            return idx, kws
    return None


def _check_slot_affinity(sentence: str) -> bool:
    """Enforces the E1 nearest-preceding-keyword rule for every slot in a sentence."""
    matches = list(_SLOT_TOKEN_RE.finditer(sentence))
    prev_end = 0
    prev_family_idx: Optional[int] = None

    for m in matches:
        slot_name = m.group(1).strip()
        fam = _slot_affinity_family(slot_name)
        if fam is None:
            return False
        fam_idx, allowed_kws = fam
        seg = sentence[prev_end : m.start()]

        # If consecutive slots share the same family and only a comparative/range connector
        # separates them (e.g. "VaR is {{var_95_parametric}} against {{var_95_historical}}" or
        # "moves from {{spike_baseline_var_95}} to {{spike_stressed_var_95}}"), inherit the family.
        if prev_family_idx == fam_idx and _COMPARATIVE_CONNECTOR_RE.match(seg):
            prev_end = m.end()
            continue

        found = [km.group(1).lower() for km in _AFFINITY_KEYWORD_RE.finditer(seg)]
        if not found:
            return False
        # Bare prepositions ("from"/"to"/"through") belong to data_(start|end), so do not let
        # them override an explicit domain keyword earlier in the same clause (e.g. "ES climbs to {{es_99_historical}}").
        strong_found = [k for k in found if k not in _DATE_ONLY_PREPOSITIONS]
        if strong_found and fam_idx != _DATA_FAMILY_IDX:
            last_kw = strong_found[-1]
        elif prev_family_idx == fam_idx and all(k in _DATE_ONLY_PREPOSITIONS for k in found):
            prev_end = m.end()
            continue
        else:
            last_kw = found[-1]
        if last_kw not in allowed_kws:
            return False

        prev_end = m.end()
        prev_family_idx = fam_idx

    return True


def _check_slot_misbinding(sentence: str) -> bool:
    """Rejects sentences naming only 95% or only 99% while using a slot from the other level."""
    has_95 = bool(re.search(r"(?<!\d)95%", sentence))
    has_99 = bool(re.search(r"(?<!\d)99%", sentence))
    if has_95 == has_99:
        return True
    slot_names = [m.group(1).strip() for m in _SLOT_TOKEN_RE.finditer(sentence)]
    if has_95 and any("_99_" in s for s in slot_names):
        return False
    if has_99 and any("_95_" in s for s in slot_names):
        return False
    return True


def ground_narrative(
    candidate: str,
    result: dict[str, Any],
    review: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """Fail-closed slot-based validator.

    The LLM writes prose referencing figures exclusively via `{{slot_name}}` placeholders
    from `build_slot_table`. Any unknown slot, unmasked digit, number word, `"percent"`/`"pct"`,
    or confidence-level slot misbinding rejects the narrative and returns `None`.
    """
    if not candidate or not candidate.strip():
        return None

    slots = build_slot_table(result, review)
    meta = result.get("meta") or {}
    bt = result.get("backtest") or {}

    # 1. Validate every {{...}} placeholder exists in the authoritative slot table.
    raw_slots = list(_SLOT_TOKEN_RE.finditer(candidate))
    for m in raw_slots:
        name = m.group(1).strip()
        if not _VALID_SLOT_NAME_RE.match(name) or name not in slots:
            return None
    # Reject stray unmatched braces (e.g. unclosed "{{" or orphan "}}").
    without_valid_slots = _SLOT_TOKEN_RE.sub(" __SLOT__ ", candidate)
    if "{" in without_valid_slots or "}" in without_valid_slots:
        return None

    # 2. Mask allowed material in a working copy.
    masked = without_valid_slots
    masked = re.sub(r"(?<!\d)(?:95|99)%", " __CONF__ ", masked)
    masked = re.sub(r"\b1-day\b", " __HORIZON__ ", masked, flags=re.IGNORECASE)

    bt_window = bt.get("window", meta.get("backtest_window"))
    if bt_window is not None:
        masked = re.sub(rf"\b{int(bt_window)}-day\b", " __WINDOW__ ", masked, flags=re.IGNORECASE)
    lookback = meta.get("lookback_years")
    if lookback is not None:
        masked = re.sub(rf"\b{int(lookback)}-year\b", " __LOOKBACK__ ", masked, flags=re.IGNORECASE)

    for sc in result.get("scenarios") or []:
        sc_name = sc.get("name")
        if sc_name:
            masked = re.sub(re.escape(str(sc_name)), " __SCENARIO__ ", masked, flags=re.IGNORECASE)

    for ticker in meta.get("tickers") or []:
        if ticker:
            masked = re.sub(rf"\b{re.escape(str(ticker))}\b", " __TICKER__ ", masked)

    # Structural phrases derived strictly from the real counts in `result`.
    var_d = result.get("var") or {}
    if var_d:
        first_row = next(iter(var_d.values()))
        if all(k in first_row for k in ("historical", "parametric", "monte_carlo")):
            masked = re.sub(r"\bthree methods\b", " __METHODS__ ", masked, flags=re.IGNORECASE)
    if len(var_d) == 2:
        masked = re.sub(r"\btwo confidence levels\b", " __CONFS__ ", masked, flags=re.IGNORECASE)

    n_assets = len(meta.get("tickers") or [])
    if n_assets in _SMALL_INT_WORDS:
        n_word = _SMALL_INT_WORDS[n_assets]
        masked = re.sub(
            rf"\b{n_word}\s+(?:holdings|stocks|assets|tickers)\b",
            " __ASSETS__ ",
            masked,
            flags=re.IGNORECASE,
        )

    n_scenarios = len(result.get("scenarios") or [])
    if n_scenarios in _SMALL_INT_WORDS:
        s_word = _SMALL_INT_WORDS[n_scenarios]
        masked = re.sub(
            rf"\b{s_word}\s+scenarios?\b",
            " __SCENARIOS__ ",
            masked,
            flags=re.IGNORECASE,
        )

    # 3. Reject any remaining digit, Unicode numeric char, non-ASCII letter, or banned quantity word.
    if re.search(r"\d", masked):
        return None
    for ch in masked:
        if unicodedata.category(ch).startswith("N"):
            return None
        if ord(ch) > 127 and ch not in _ALLOWED_NON_ASCII and unicodedata.category(ch).startswith("L"):
            return None
    if _FRACTION_THIRD_RE.search(masked):
        return None
    if _BANNED_NUMBER_WORDS_RE.search(masked):
        return None

    # 4. Misbinding + E1 slot-affinity guards inside each sentence.
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", candidate):
        if not _check_slot_misbinding(sentence):
            return None
        if not _check_slot_affinity(sentence):
            return None

    # 5. Substitute every slot with its verified formatted value.
    substituted = _SLOT_TOKEN_RE.sub(lambda m: slots[m.group(1).strip()], candidate)

    # 6. Second gate (defence in depth).
    if not check_narrative_grounding(substituted, result, review):
        return None

    return substituted


def check_narrative_grounding(
    narrative: str,
    result: dict[str, Any],
    review: Optional[dict[str, Any]] = None,
) -> bool:
    """Validates dollars (with label binding), percentages, decimals, years, and integer counts in prose."""
    if not narrative or not narrative.strip():
        return False

    allowed_usd = _allowed_dollar_values(result)
    allowed_pct = _allowed_percent_values(result, review)
    allowed_dec = _allowed_decimal_values(result, review)
    allowed_ints = _allowed_integer_values(result)
    allowed_years = _allowed_years(result)

    for sentence in re.split(r"(?<=[.!?])\s+|\n+", narrative):
        # 1. Dollar checks ($X, X dollars, X USD) + label-to-value binding
        for match in _DOLLAR_RE.finditer(sentence):
            raw_num = (match.group(1) or match.group(3)).replace(",", "")
            suffix = (match.group(2) or match.group(4) or "").lower()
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
            prefix = sentence[max(0, match.start() - 48) : match.start()]
            # If an earlier dollar figure appears in prefix and this is NOT a "from $X to $Y"
            # correlation-spike transition, trim prefix to start after that earlier figure so
            # labels like "Parametric 95% VaR is $28,265 against $26,595 historical" don't bleed.
            if not re.search(r"\bfrom\s+\$[\d,.]+[kKmM]?\s+to\s*$", prefix, re.IGNORECASE):
                prev_dollars = list(_DOLLAR_RE.finditer(prefix))
                if prev_dollars:
                    prefix = prefix[prev_dollars[-1].end() :]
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
        stripped = _PCT_RE.sub(" __NUM__ ", _DOLLAR_RE.sub(" __NUM__ ", sentence))
        for match in _DECIMAL_RE.finditer(stripped):
            try:
                dec = abs(float(match.group(1)))
            except ValueError:
                return False
            if not _matches_any(dec, allowed_dec, abs_tol=0.01, rel_tol=0.01):
                return False

        # 4. Year checks (2000..2100 must be in data window or breaches_by_year; scenario labels masked)
        masked = _mask_scenario_names(sentence, result)
        for ym in _YEAR_RE.finditer(masked):
            yr = int(ym.group(1))
            if yr not in allowed_years:
                return False

        # 5. Bare integer checks (including normalized number words) near count keywords
        cleaned = _DECIMAL_RE.sub(
            " __NUM__ ",
            _PCT_RE.sub(
                " __NUM__ ",
                _DOLLAR_RE.sub(" __NUM__ ", _ISO_DATE_RE.sub(" __DATE__ ", masked)),
            ),
        )
        cleaned = _normalize_number_words(cleaned)
        tokens = re.findall(r"[A-Za-z0-9,]+", cleaned)
        for i, tok in enumerate(tokens):
            if not _BARE_INT_TOKEN_RE.match(tok):
                continue
            start_idx = max(0, i - 3)
            end_idx = min(len(tokens), i + 4)
            neighbors = [tokens[j].lower() for j in range(start_idx, end_idx) if j != i]
            if any(nb in _COUNT_KEYWORDS for nb in neighbors):
                n_val = int(tok.replace(",", ""))
                if n_val not in allowed_ints:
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
    bt_99 = (bt.get("results") or {}).get("0.99") if not bt.get("skipped") else None
    if bt_99 and bt_99.get("n_tested") is not None:
        bt_tested_99 = int(bt_99["n_tested"])
        kupiec_power_line = (
            f"- **Kupiec power at 99%**: Kupiec's power at 99% depends on the number of tested days "
            f"(about {bt_tested_99 * 0.01:.1f} expected breaches here)."
        )
    else:
        kupiec_power_line = (
            "- **Kupiec power at 99%**: Kupiec's power at 99% depends on the number of tested days "
            "(backtest skipped for this sample)."
        )
    lines.extend([
        "",
        "#### Modelling Limits & Conventions",
        "- VaR is a quantile threshold, **not** a worst-case loss; normal assumptions understate fat-tail risk.",
        "- **Monte Carlo uses the sample mean (μ)** while **Parametric VaR uses zero mean (μ = 0)**, so positive drift lowers MC VaR relative to Parametric VaR.",
        f"- **Rolling 99% historical VaR noise**: the rolling 99% historical VaR is estimated from about {bt_tail_99:.1f} tail days per window ({bt_window}-day window), so it is noisy.",
        kupiec_power_line,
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
