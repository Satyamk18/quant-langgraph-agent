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
