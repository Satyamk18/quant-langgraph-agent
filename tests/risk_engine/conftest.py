"""Shared synthetic and fixture helpers for risk_engine unit tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FIXTURE_PRICES_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "prices_aapl_googl_msft.csv"


@pytest.fixture
def synthetic_returns() -> pd.DataFrame:
    """Seeded multivariate normal daily returns for 3 synthetic assets."""
    rng = np.random.default_rng(123)
    mu = np.array([0.0005, 0.0004, 0.0006])
    vols = np.array([0.02, 0.018, 0.015])
    corr = np.array(
        [
            [1.0, 0.55, 0.50],
            [0.55, 1.0, 0.60],
            [0.50, 0.60, 1.0],
        ]
    )
    cov = np.diag(vols) @ corr @ np.diag(vols)
    data = rng.multivariate_normal(mu, cov, size=600)
    dates = pd.bdate_range("2020-01-01", periods=600)
    return pd.DataFrame(data, index=dates, columns=["AAPL", "GOOGL", "MSFT"])


@pytest.fixture
def default_weights() -> np.ndarray:
    """Default portfolio weights (40/35/25)."""
    return np.array([0.40, 0.35, 0.25])


@pytest.fixture
def golden_prices() -> pd.DataFrame:
    """Loads the 2019-2024 AAPL/GOOGL/MSFT adjusted-close fixture."""
    return pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
