"""Market data extraction, hashed caching, TTL, offline, and inner-join tests (Section 8 #3)."""

from __future__ import annotations

import os
import time
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.risk_engine.market_data import (
    DataError,
    _cache_file_path,
    _extract_price_frame,
    cleanup_price_cache,
    compute_returns,
    fetch_price_history,
)


def test_extract_price_frame_multiindex_and_flat() -> None:
    dates = pd.bdate_range("2024-01-01", periods=5)
    # MultiIndex (field, ticker)
    cols = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Close", "MSFT"), ("Open", "AAPL"), ("Open", "MSFT")])
    df_mi = pd.DataFrame(np.ones((5, 4)) * 100.0, index=dates, columns=cols)
    out = _extract_price_frame(df_mi, ["AAPL", "MSFT"])
    assert list(out.columns) == ["AAPL", "MSFT"]

    # Flat single ticker
    df_flat = pd.DataFrame({"Close": [100.0, 101.0, 102.0]}, index=dates[:3])
    out_flat = _extract_price_frame(df_flat, ["NVDA"])
    assert list(out_flat.columns) == ["NVDA"]


def test_empty_ticker_in_download_raises_naming_ticker(tmp_path) -> None:
    dates = pd.bdate_range("2023-01-01", periods=120)
    cols = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Close", "BADT")])
    data = np.column_stack([np.linspace(100, 150, 120), np.full(120, np.nan)])
    raw = pd.DataFrame(data, index=dates, columns=cols)

    with patch("yfinance.download", return_value=raw):
        with pytest.raises(DataError, match="BADT"):
            fetch_price_history(["AAPL", "BADT"], "2023-01-01", "2023-07-01", cache_dir=tmp_path, offline=False)


def test_cache_filename_hashed_and_atomic_write(tmp_path) -> None:
    dates = pd.bdate_range("2023-01-01", periods=120)
    raw = pd.DataFrame({"Close": np.linspace(100, 150, 120)}, index=dates)

    with patch("yfinance.download", return_value=raw):
        prices, src = fetch_price_history(["AAPL"], "2023-01-01", "2023-07-01", cache_dir=tmp_path, offline=False)

    assert src == "Yahoo Finance (live)"
    assert len(prices) == 120
    files = list(tmp_path.iterdir())
    assert len(files) == 1
    assert "AAPL" not in files[0].name
    assert files[0].name.endswith(".csv")

    # Second call hits local cache without calling yfinance
    with patch("yfinance.download", side_effect=AssertionError("Should not call yfinance on cache hit")):
        _, src2 = fetch_price_history(["AAPL"], "2023-01-01", "2023-07-01", cache_dir=tmp_path, offline=False)
    assert src2 == "Local cache"


def test_cache_ttl_recent_vs_historical_and_offline_error(tmp_path) -> None:
    recent_end = date.today().isoformat()
    recent_start = (date.today() - timedelta(days=200)).isoformat()
    dates = pd.bdate_range(end=recent_end, periods=120)
    raw = pd.DataFrame({"Close": np.linspace(100, 150, 120)}, index=dates)

    with patch("yfinance.download", return_value=raw):
        fetch_price_history(["MSFT"], recent_start, recent_end, cache_dir=tmp_path, offline=False)

    cpath = _cache_file_path("MSFT", recent_start, recent_end, tmp_path)
    # Age file > 24 hours -> should re-fetch when online, but still work offline
    old_time = time.time() - 25 * 3600
    os.utime(cpath, (old_time, old_time))

    _, src_off = fetch_price_history(["MSFT"], recent_start, recent_end, cache_dir=tmp_path, offline=True)
    assert src_off == "Local cache"

    with patch("yfinance.download", return_value=raw) as mock_dl:
        _, src_on = fetch_price_history(["MSFT"], recent_start, recent_end, cache_dir=tmp_path, offline=False, ttl_hours=12.0)
        assert mock_dl.called
        assert src_on == "Yahoo Finance (live)"

    # Missing ticker in offline mode raises DataError
    with pytest.raises(DataError, match="Offline mode.*NVDA"):
        fetch_price_history(["NVDA"], recent_start, recent_end, cache_dir=tmp_path, offline=True)


def test_inner_join_shortening_note_and_min_returns_floor(tmp_path) -> None:
    long_dates = pd.bdate_range("2020-01-01", periods=300)
    short_dates = long_dates[-120:]
    cols = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Close", "NEWCO")])
    s1 = pd.Series(np.linspace(100, 200, 300), index=long_dates)
    s2 = pd.Series(np.linspace(50, 80, 120), index=short_dates)
    raw = pd.concat({("Close", "AAPL"): s1, ("Close", "NEWCO"): s2}, axis=1)
    raw.columns = cols

    with patch("yfinance.download", return_value=raw):
        prices, _ = fetch_price_history(["AAPL", "NEWCO"], "2020-01-01", "2021-06-01", cache_dir=tmp_path, offline=False)

    assert len(prices) == 120
    assert "shortened_note" in prices.attrs

    with pytest.raises(DataError, match="100"):
        compute_returns(prices.iloc[:50])


def test_cleanup_price_cache_evicts_old_and_excess(tmp_path) -> None:
    now = time.time()
    old_file = tmp_path / "old.csv"
    old_file.write_text("date,price\n2020-01-01,100\n", encoding="utf-8")
    os.utime(old_file, (now - 40 * 86400, now - 40 * 86400))

    kept = []
    for idx in range(4):
        p = tmp_path / f"f{idx}.csv"
        p.write_text("date,price\n2024-01-01,100\n", encoding="utf-8")
        ts = now - (4 - idx) * 60
        os.utime(p, (ts, ts))
        kept.append(p)

    # Evict old.csv (age > 30d) + oldest 2 files (max_files=2)
    removed = cleanup_price_cache(tmp_path, max_age_days=30.0, max_files=2)
    assert removed == 3
    assert not old_file.exists()
    assert sorted(p.name for p in tmp_path.glob("*.csv")) == ["f2.csv", "f3.csv"]
