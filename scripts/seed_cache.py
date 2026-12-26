"""Seeds the local price cache from the committed golden fixture for offline runs (Workstream E8 / C3).

Usage:
    python scripts/seed_cache.py [--cache-dir data/price_cache] [--lookback-years 5]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.risk_engine.market_data import (
    DEFAULT_CACHE_DIR,
    _atomic_write_series_csv,
    _cache_file_path,
    resolve_window,
)

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "prices_aapl_googl_msft.csv"


def seed_cache(cache_dir: str | Path = DEFAULT_CACHE_DIR, lookback_years: int = 5) -> list[str]:
    prices = pd.read_csv(FIXTURE_PATH, index_col=0, parse_dates=True)
    start_s, end_s = resolve_window(lookback_years)
    written: list[str] = []
    for ticker in prices.columns:
        series = prices[ticker].dropna().copy()
        series.index.name = "Date"
        series.name = ticker
        target = _cache_file_path(ticker, start_s, end_s, cache_dir)
        _atomic_write_series_csv(series, target)
        written.append(f"{ticker} -> {target}")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed local price cache from test fixture.")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--lookback-years", type=int, default=5)
    args = parser.parse_args()
    for line in seed_cache(args.cache_dir, args.lookback_years):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
