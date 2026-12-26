"""Tests for numeric grounding checks in portfolio risk narratives (T2)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.risk_engine.formatting import check_narrative_grounding
from src.risk_engine.policy import evaluate_policy
from src.risk_engine.schemas import PortfolioSpec
from src.risk_engine.service import analyze_portfolio
from tests.risk_engine.conftest import FIXTURE_PRICES_PATH


@pytest.fixture(scope="module")
def golden_result_and_review() -> tuple[dict, dict]:
    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    spec = PortfolioSpec(tickers=["AAPL", "GOOGL", "MSFT"], weights=[0.40, 0.35, 0.25])
    result = analyze_portfolio(spec, prices=prices, data_source="Fixture")
    review = evaluate_policy(result)
    return result, review


MUST_PASS_QUALITATIVE_NARRATIVES = [
    (
        "The portfolio remains within CRO limits on a 1-day horizon, though tail risk warrants close attention. "
        "At 95% confidence, Historical VaR is $26,595 while Parametric VaR is $28,265 and Monte Carlo VaR is $27,029. "
        "Monte Carlo uses the sample mean, so positive historical drift lowers its loss estimate relative to zero-mean Parametric VaR. "
        "At the 99% level, Historical VaR of $44,694 exceeds Parametric VaR of $39,976 because equity returns exhibit fat tails "
        "that normality assumptions understate. Historical ES reaches $61,539 versus Parametric ES of $45,799."
    ),
    (
        "Stress scenarios indicate a loss of -$71,500 (-7.15%) under the 2008-style equity shock and -$100,000 (-10.00%) "
        "under a uniform drawdown (-10%). Pushing pairwise correlation to 0.85 raises 95% Parametric VaR from $28,265 to "
        "$30,025 (+6.23%). Because baseline average correlation is 0.70, diversification erodes materially during market selloffs. "
        "Note that VaR is a quantile threshold, not a worst-case loss."
    ),
    (
        "Across 1509 daily returns from 2019 to 2024, the rolling 250-day backtest covered 1259 tested days. "
        "At 95% confidence there were 72 breaches (5.72% vs 5.00% expected; Kupiec p=0.252, Christoffersen ind p=0.166). "
        "At 99% confidence there were 22 breaches (1.75% vs 1.00% expected; Kupiec p=0.016), with clustering notably higher "
        "in 2020 (20 breaches at 95%) and 2022 (29 breaches at 95% and 13 breaches at 99%), while 2019 recorded 0 breaches. "
        "Remember that Kupiec has low statistical power at 99% over a 250-day rolling window."
    ),
]


@pytest.mark.parametrize(
    "narrative,expected",
    [
        ("The 95% backtest recorded 40 breaches over the sample.", False),
        ("There were only forty breaches at 95%.", False),
        ("The backtest covered 900 tested days.", False),
        ("In 2022 there were 2 breaches at the 95% level.", False),
        ("Historical 99% VaR is 12,000 dollars.", False),
        ("Parametric 95% VaR is 12,000 USD.", False),
        ("There were a dozen breaches at 95%.", False),
        ("In 2015 there were 22 breaches at the 99% level.", False),
        ("The 95% backtest recorded 72 breaches.", True),
        ("Historical 99% VaR is 44,694 dollars.", True),
        ("Parametric 95% VaR is 28,265 USD.", True),
        (
            "At the 95% and 99% confidence levels the methods differ because returns are fat-tailed. "
            "A 250-day window is short.",
            True,
        ),
        (MUST_PASS_QUALITATIVE_NARRATIVES[0], True),
        (MUST_PASS_QUALITATIVE_NARRATIVES[1], True),
        (MUST_PASS_QUALITATIVE_NARRATIVES[2], True),
    ],
)
def test_t2_numeric_grounding_checks(
    golden_result_and_review: tuple[dict, dict], narrative: str, expected: bool
):
    result, review = golden_result_and_review
    assert check_narrative_grounding(narrative, result, review) is expected


def test_a1_slot_table_facts_block_and_prompt(golden_result_and_review: tuple[dict, dict]) -> None:
    from src.prompts import PORTFOLIO_REPORT_PROMPT
    from src.risk_engine.formatting import build_facts_block, build_slot_table

    result, review = golden_result_and_review
    slots = build_slot_table(result, review)

    assert slots["portfolio_value"] == "$1,000,000"
    assert slots["var_95_parametric"] == "$28,265"
    assert slots["var_95_historical"] == "$26,595"
    assert slots["var_99_historical"] == "$44,694"
    assert slots["es_99_historical"] == "$61,539"
    assert slots["scenario_1_name"] == "2008-style equity shock"
    assert slots["scenario_1_pnl"] == "-$71,500"
    assert slots["scenario_1_pnl_pct"] == "-7.15%"
    assert slots["spike_rho"] == "0.85"
    assert slots["spike_baseline_avg_corr"] == "0.70"
    assert slots["spike_stressed_var_95"] == "$30,025"
    assert slots["spike_increase_pct_95"] == "6.23%"
    assert slots["bt_95_breaches"] == "72"
    assert slots["bt_95_tested"] == "1,259"
    assert slots["bt_95_rate_pct"] == "5.72%"
    assert slots["bt_95_expected_pct"] == "5.00%"
    assert slots["bt_95_kupiec_p"] == "0.252"
    assert slots["bt_99_breaches_2022"] == "13"
    assert slots["n_returns"] == "1,509"
    assert slots["data_start"] == "2019-01-02"
    assert slots["data_end"] == "2024-12-31"
    assert slots["limit_status"] == review["limit_status"]

    # Skipped sections must omit their slots
    skipped = {
        **result,
        "correlation_spike": {"skipped": True, "reason": "single asset", "baseline_avg_corr": None},
        "backtest": {"skipped": True, "reason": "short", "window": 250, "results": {}},
    }
    skipped_slots = build_slot_table(skipped, review)
    assert not any(k.startswith("spike_") for k in skipped_slots)
    assert not any(k.startswith("bt_") for k in skipped_slots)

    # Facts block lists slots as "slot_name = value"
    facts = build_facts_block(result, review)
    assert "var_95_parametric = $28,265" in facts
    assert "bt_95_breaches = 72" in facts

    # Prompt instructs slot-only numbers
    assert "{{slot_name}}" in PORTFOLIO_REPORT_PROMPT
    assert "never type a digit" in PORTFOLIO_REPORT_PROMPT.lower()


# ==================== A2: SLOT-BASED NARRATIVE GROUNDING ====================

@pytest.mark.parametrize(
    "leak",
    [
        "The 95% VaR was exceeded 40 times.",
        "On 40 occasions the loss exceeded the 95% VaR.",
        "The 95% breach rate was about 3 percent.",
        "Historical 99% VaR is about twelve thousand dollars.",
        "Average pairwise correlation is 0.95.",
        "The analysis uses 800 data points.",
        "Monte Carlo used 10,000 simulations.",
        "There were only forty breaches at 95%.",
        "In 2022 there were 2 breaches.",
        "The 95% parametric VaR is {{var_99_parametric}}.",
        "The 95% VaR is {{var_95_unknown}}.",
        "The 95% backtest recorded {{bt_95_breaches}} breaches, twice the expected number.",
        "Estimated loss was 5k in tail events.",
        "The analysis uses 3 pct buffer.",
    ],
)
def test_a2_ground_narrative_rejects_leaks(
    golden_result_and_review: tuple[dict, dict], leak: str
) -> None:
    from src.risk_engine.formatting import ground_narrative

    result, review = golden_result_and_review
    assert ground_narrative(leak, result, review) is None


def test_a2_ground_narrative_substitutes_exact_values(
    golden_result_and_review: tuple[dict, dict],
) -> None:
    from src.risk_engine.formatting import ground_narrative

    result, review = golden_result_and_review
    out = ground_narrative(
        "Parametric 95% VaR is {{var_95_parametric}} against {{var_95_historical}} historical.",
        result,
        review,
    )
    assert out is not None
    assert "$28,265" in out
    assert "$26,595" in out
    assert "{{" not in out


def test_a2_accept_corpus_and_random_mutation_property(
    golden_result_and_review: tuple[dict, dict],
) -> None:
    import random
    from pathlib import Path

    from src.risk_engine.formatting import ground_narrative

    result, review = golden_result_and_review
    corpus_dir = Path(__file__).resolve().parent.parent / "fixtures" / "narratives"
    files = sorted(corpus_dir.glob("accept_*.txt"))
    assert len(files) >= 10

    rng = random.Random(42)
    injections = ["7", "42", "3", "twelve", "forty", "hundred", "thousand", "twice", "dozen", "percent"]

    for f in files:
        text = f.read_text(encoding="utf-8")
        grounded = ground_narrative(text, result, review)
        assert grounded is not None, f"Accept fixture failed: {f.name}\n{text}"
        assert "{{" not in grounded

        words = text.split()
        for _ in range(5):
            idx = rng.randint(0, len(words))
            tok = rng.choice(injections)
            mutated = " ".join(words[:idx] + [tok] + words[idx:])
            assert ground_narrative(mutated, result, review) is None, (
                f"Mutation {tok!r} at {idx} in {f.name} was not rejected:\n{mutated}"
            )


# ==================== E1: SLOT AFFINITY ====================

@pytest.mark.parametrize(
    "misbound",
    [
        "The 95% backtest recorded {{bt_95_tested}} breaches.",
        "The Kupiec p-value at 95% was {{bt_95_rate_pct}}.",
        "The backtest covered {{bt_95_breaches}} tested days.",
        "The worst stress loss was {{var_95_historical}}.",
        "The 95% VaR is {{es_95_historical}}.",
        "Parametric 95% VaR is {{scenario_1_pnl_pct}}.",
        "VaR is {{es_95_historical}} and expected shortfall is {{var_95_historical}}.",
    ],
)
def test_e1_slot_affinity_rejects_wrong_meaning(
    golden_result_and_review: tuple[dict, dict], misbound: str
) -> None:
    from src.risk_engine.formatting import ground_narrative

    result, review = golden_result_and_review
    assert ground_narrative(misbound, result, review) is None


@pytest.mark.parametrize(
    "ok_text,bad_text",
    [
        ("The 95% VaR is {{var_95_historical}}.", "The 95% VaR is {{es_95_historical}}."),
        ("The 95% expected shortfall is {{es_95_historical}}.", "The 95% expected shortfall is {{var_95_historical}}."),
        ("The stress scenario loss is {{scenario_1_pnl}}.", "The stress scenario loss is {{var_95_historical}}."),
        ("The 95% breaches totaled {{bt_95_breaches}}.", "The 95% breaches totaled {{bt_95_tested}}."),
        ("Out-of-sample tested days totaled {{bt_95_tested}}.", "Out-of-sample tested days totaled {{bt_95_breaches}}."),
        ("The 95% breach rate was {{bt_95_rate_pct}}.", "The 95% breach rate was {{bt_95_kupiec_p}}."),
        ("The 95% expected target was {{bt_95_expected_pct}}.", "The 95% expected target was {{bt_95_rate_pct}}."),
        ("The 95% Kupiec p-value was {{bt_95_kupiec_p}}.", "The 95% Kupiec p-value was {{bt_95_rate_pct}}."),
        ("The 95% Christoffersen independence p-value was {{bt_95_ind_p}}.", "The 95% Christoffersen independence p-value was {{bt_95_cc_p}}."),
        ("The 95% conditional coverage p-value was {{bt_95_cc_p}}.", "The 95% conditional coverage p-value was {{bt_95_ind_p}}."),
        ("Under the correlation spike, stressed 95% level was {{spike_stressed_var_95}}.", "Under the correlation spike, stressed 95% level was {{es_95_historical}}."),
        ("Under the correlation spike, increase was {{spike_increase_pct_95}}.", "Under the correlation spike, increase was {{bt_95_kupiec_p}}."),
        ("Target correlation rho is {{spike_rho}}.", "Target correlation rho is {{bt_95_kupiec_p}}."),
        ("Portfolio 95% VaR is {{var95_pct_of_value}} of NAV.", "Portfolio 95% VaR is {{bt_95_rate_pct}} of NAV."),
        ("Portfolio 99% expected shortfall is {{es99_pct_of_value}} of NAV.", "Portfolio 99% expected shortfall is {{bt_99_rate_pct}} of NAV."),
        ("Worst stress loss is {{worst_stress_loss_pct}} of portfolio.", "Worst stress loss is {{bt_95_kupiec_p}} of portfolio."),
        ("The CRO policy limit is {{limit_var95_pct}}.", "The 95% VaR was {{limit_var95_pct}}."),
        ("The CRO verdict is {{limit_status}}.", "The 95% VaR is {{limit_status}}."),
        ("The portfolio value is {{portfolio_value}}.", "The portfolio value is {{var_95_historical}}."),
        ("The data window starts on {{data_start}}.", "The data window starts on {{var_95_historical}}."),
    ],
)
def test_e1_slot_affinity_matrix_per_family(
    golden_result_and_review: tuple[dict, dict], ok_text: str, bad_text: str
) -> None:
    from src.risk_engine.formatting import ground_narrative

    result, review = golden_result_and_review
    assert ground_narrative(ok_text, result, review) is not None, f"Expected accept: {ok_text}"
    assert ground_narrative(bad_text, result, review) is None, f"Expected reject: {bad_text}"


# ==================== E2: QUANTITY WORDS, UNICODE & ENGLISH ONLY ====================

@pytest.mark.parametrize(
    "leak",
    [
        "This was the fifteenth breach of the year.",
        "Roughly a quarter of days breached the limit.",
        "Stressed VaR is double the baseline.",
        "The tail is tenfold worse than normal.",
        "About \u00bd of the breaches were in a single year.",
        "Hubo cuarenta incumplimientos al 95%.",
        "A third of breaches clustered together.",
        "The metric used \u00e9valuation notes.",
    ],
)
def test_e2_rejects_quantity_words_unicode_and_non_english(
    golden_result_and_review: tuple[dict, dict], leak: str
) -> None:
    from src.risk_engine.formatting import ground_narrative

    result, review = golden_result_and_review
    assert ground_narrative(leak, result, review) is None


def test_e2_allows_discourse_first_and_finance_symbols(
    golden_result_and_review: tuple[dict, dict],
) -> None:
    from src.prompts import PORTFOLIO_REPORT_PROMPT
    from src.risk_engine.formatting import ground_narrative

    result, review = golden_result_and_review
    assert ground_narrative("First, the three methods differ because returns are fat-tailed.", result, review) is not None
    assert ground_narrative("Correlation ρ shifts tail risk — VaR is not a worst-case loss.", result, review) is not None
    assert "write in english" in PORTFOLIO_REPORT_PROMPT.lower()


# ==================== F1: BIDIRECTIONAL AFFINITY & CORPORA ====================

def test_f1_bidirectional_inheritance_possessive_and_pvalue_split(
    golden_result_and_review: tuple[dict, dict],
) -> None:
    from src.risk_engine.formatting import diagnose_grounding, ground_narrative

    result, review = golden_result_and_review
    # Keyword both after and before slot
    assert ground_narrative("{{bt_95_breaches}} breaches occurred at 95%.", result, review) is not None
    assert ground_narrative("Breaches: {{bt_95_breaches}} at 95%.", result, review) is not None
    # Inheritance across comparative wording
    assert ground_narrative("VaR is {{var_95_parametric}}, while the historical figure is {{var_95_historical}}.", result, review) is not None
    # Possessive handling (ASCII and typographic apostrophe)
    assert ground_narrative("Kupiec's test gives a p-value of {{bt_95_kupiec_p}} for the 95% level.", result, review) is not None
    assert ground_narrative("Kupiec\u2019s test gives a p-value of {{bt_95_kupiec_p}} for the 95% level.", result, review) is not None
    # Non-interchangeable p-value slots
    assert diagnose_grounding("The Kupiec p-value at 95% was {{bt_95_ind_p}}.", result, review) == (None, "affinity")
    assert diagnose_grounding("The Christoffersen independence p-value was {{bt_95_cc_p}}.", result, review) == (None, "affinity")
    # Conditional coverage must not match inside unconditional coverage
    assert diagnose_grounding("Unconditional coverage p-value at 95% was {{bt_95_cc_p}}.", result, review) == (None, "affinity")
    assert ground_narrative("Unconditional coverage p-value at 95% was {{bt_95_kupiec_p}}.", result, review) is not None
    # All 6 natural sentences
    natural = [
        "The 95% parametric VaR is {{var_95_parametric}}, while the historical figure is {{var_95_historical}}.",
        "The 95% backtest recorded {{bt_95_breaches}} breaches over {{bt_95_tested}} tested days, a breach rate of {{bt_95_rate_pct}} versus {{bt_95_expected_pct}} expected.",
        "The Kupiec p-value at 95% was {{bt_95_kupiec_p}}, and the Christoffersen independence p-value was {{bt_95_ind_p}}.",
        "Under the correlation spike the stressed 99% VaR rises from {{spike_baseline_var_99}} to {{spike_stressed_var_99}}.",
        "Expected shortfall at 99% is {{es_99_historical}} historically and {{es_99_parametric}} parametrically.",
        "Kupiec's test gives a p-value of {{bt_95_kupiec_p}} for the 95% level.",
    ]
    for s in natural:
        assert ground_narrative(s, result, review) is not None, f"Natural sentence rejected: {s}"


def test_f1_honest_and_reject_corpora_and_restored_originals(
    golden_result_and_review: tuple[dict, dict],
) -> None:
    import subprocess
    from pathlib import Path

    from src.risk_engine.formatting import diagnose_grounding

    result, review = golden_result_and_review
    d = Path(__file__).resolve().parent.parent / "fixtures" / "narratives"
    honest = sorted(d.glob("honest_*.txt")) + sorted(d.glob("accept_*.txt"))
    reject = sorted(d.glob("reject_*.txt"))
    assert len(honest) >= 30
    assert len(reject) >= 25

    leaks = [
        p.name
        for p in reject
        if diagnose_grounding(p.read_text(encoding="utf-8").strip(), result, review)[0] is not None
    ]
    assert not leaks, f"Reject corpus leaked: {leaks}"

    rejected_honest = []
    for p in honest:
        g, reason = diagnose_grounding(p.read_text(encoding="utf-8").strip(), result, review)
        if g is None:
            rejected_honest.append((p.name, reason))
    accept_rate = (len(honest) - len(rejected_honest)) / len(honest)
    assert accept_rate >= 0.90, f"Honest acceptance {accept_rate:.1%} < 90%; rejected={rejected_honest}"

    # Verify the 7 restored accept_* files remain byte-identical to ac548d7 and pass
    for n in ["01", "04", "05", "06", "07", "08", "10"]:
        orig_bytes = subprocess.check_output(["git", "show", f"ac548d7:tests/fixtures/narratives/accept_{n}.txt"])
        disk_bytes = (d / f"accept_{n}.txt").read_bytes()
        assert disk_bytes.replace(b"\r\n", b"\n") == orig_bytes.replace(b"\r\n", b"\n"), f"accept_{n}.txt modified from ac548d7"
        assert diagnose_grounding(orig_bytes.decode("utf-8").strip(), result, review)[0] is not None
