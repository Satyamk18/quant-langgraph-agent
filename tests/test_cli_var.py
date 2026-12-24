"""CLI --var --offline smoke test using a pre-seeded hashed price cache (Section 8 #9)."""

from __future__ import annotations

import os
import subprocess
import sys

import pandas as pd

from src.risk_engine.market_data import _atomic_write_series_csv, _cache_file_path, resolve_window
from tests.risk_engine.conftest import FIXTURE_PRICES_PATH


def test_cli_var_offline_smoke_no_api_key(tmp_path):
    # Pre-seed hashed cache inside tmp_path/data/price_cache matching default 5y window
    cache_dir = tmp_path / "data" / "price_cache"
    start, end = resolve_window(5)
    prices = pd.read_csv(FIXTURE_PRICES_PATH, index_col=0, parse_dates=True)
    for ticker in ("AAPL", "GOOGL", "MSFT"):
        s = prices[ticker].copy()
        s.name = ticker
        _atomic_write_series_csv(s, _cache_file_path(ticker, start, end, cache_dir))

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env = os.environ.copy()
    env.pop("GEMINI_API_KEY", None)
    env.pop("GOOGLE_API_KEY", None)
    env.pop("OPENAI_API_KEY", None)
    env["PYTHONPATH"] = repo_root

    proc = subprocess.run(
        [
            sys.executable,
            os.path.join(repo_root, "main.py"),
            "--var",
            "--offline",
            "--tickers",
            "AAPL,GOOGL,MSFT",
            "--weights",
            "0.4,0.35,0.25",
            "--thread-id",
            "cli-var-smoke",
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "1-Day Portfolio VaR" in proc.stdout
    assert "CRO Portfolio Limit Check" in proc.stdout
    assert "$28,265" in proc.stdout or "$26,595" in proc.stdout
