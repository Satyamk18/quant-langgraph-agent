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


def test_t6_cache_protect_mtime_touch_and_env_limits(tmp_path, monkeypatch) -> None:
    from src.risk_engine.market_data import _read_cached_series

    now = time.time()
    # 1. File older than age limit in `protect` survives
    pinned = tmp_path / "pinned.csv"
    pinned.write_text("Date,price\n2020-01-02,100.0\n2020-01-03,101.0\n", encoding="utf-8")
    os.utime(pinned, (now - 90 * 86400, now - 90 * 86400))

    stale = tmp_path / "stale.csv"
    stale.write_text("Date,price\n2020-01-02,50.0\n", encoding="utf-8")
    os.utime(stale, (now - 90 * 86400, now - 90 * 86400))

    removed = cleanup_price_cache(tmp_path, max_age_days=30.0, max_files=200, protect={pinned})
    assert removed == 1
    assert pinned.exists()
    assert not stale.exists()

    # 2. Reading a cached file refreshes its modification time (best-effort)
    before_mtime = pinned.stat().st_mtime
    _read_cached_series(pinned, "AAPL")
    assert pinned.stat().st_mtime > before_mtime + 1000

    # 3. ALPHA_CACHE_MAX_AGE_DAYS=-1 disables age eviction; ALPHA_CACHE_MAX_FILES=2 trims oldest
    monkeypatch.setenv("ALPHA_CACHE_MAX_AGE_DAYS", "-1")
    monkeypatch.setenv("ALPHA_CACHE_MAX_FILES", "2")
    extra_files = []
    for i in range(3):
        p = tmp_path / f"k{i}.csv"
        p.write_text("Date,price\n2020-01-02,100.0\n", encoding="utf-8")
        ts = now - (100 - i) * 86400  # all older than 30d
        os.utime(p, (ts, ts))
        extra_files.append(p)
    # 4 files total (pinned + k0, k1, k2); age disabled so only count trims to 2 newest (pinned, k2)
    removed2 = cleanup_price_cache(tmp_path)
    assert removed2 == 2
    assert pinned.exists()
    assert extra_files[2].exists()

    # 4. Both -1 disables all eviction
    monkeypatch.setenv("ALPHA_CACHE_MAX_AGE_DAYS", "-1")
    monkeypatch.setenv("ALPHA_CACHE_MAX_FILES", "-1")
    os.utime(pinned, (now - 200 * 86400, now - 200 * 86400))
    assert cleanup_price_cache(tmp_path) == 0
    assert pinned.exists()


def test_t6_old_seeded_cache_survives_online_run_using_it(tmp_path) -> None:
    """90-day-old pinned historical cache used in an online run must NOT be evicted."""
    start, end = "2019-01-02", "2024-12-31"
    dates = pd.bdate_range("2023-01-02", periods=120)
    aapl = pd.Series(np.linspace(100, 150, 120), index=dates, name="price")
    aapl_path = _cache_file_path("AAPL", start, end, tmp_path)
    aapl.to_frame().to_csv(aapl_path)
    old_ts = time.time() - 90 * 86400
    os.utime(aapl_path, (old_ts, old_ts))

    raw_msft = pd.DataFrame({"Close": np.linspace(200, 260, 120)}, index=dates)
    with patch("yfinance.download", return_value=raw_msft):
        df, src = fetch_price_history(["AAPL", "MSFT"], start, end, cache_dir=tmp_path, offline=False)

    assert src == "Mixed (cache + live)"
    assert aapl_path.exists()
    assert len(df) == 120


# ==================== E4: YAHOO SHARE-CLASS TICKERS ====================

def test_e4_share_class_mapping_cache_sharing_and_duplicate_reject(tmp_path) -> None:
    from src.risk_engine.market_data import yahoo_symbol
    from src.risk_engine.schemas import PortfolioSpec

    assert yahoo_symbol("BRK.B") == "BRK-B"
    assert yahoo_symbol("BF.B") == "BF-B"
    assert yahoo_symbol("AAPL") == "AAPL"

    assert _cache_file_path("BRK.B", "2020-01-01", "2024-12-31", tmp_path) == _cache_file_path(
        "BRK-B", "2020-01-01", "2024-12-31", tmp_path
    )

    with pytest.raises(ValueError, match="Duplicate"):
        PortfolioSpec(tickers=["BRK.B", "BRK-B"])

    dates = pd.bdate_range("2023-01-02", periods=120)
    cols = pd.MultiIndex.from_tuples([("Close", "BF-B"), ("Close", "BRK-B")])
    raw = pd.DataFrame(
        np.column_stack([np.linspace(50, 70, 120), np.linspace(300, 420, 120)]),
        index=dates,
        columns=cols,
    )
    called_symbols: list[str] = []

    def _fake_download(syms, **kwargs):
        called_symbols.extend(syms)
        return raw

    with patch("yfinance.download", side_effect=_fake_download):
        df, src = fetch_price_history(["BRK.B", "BF.B"], "2023-01-02", "2023-07-01", cache_dir=tmp_path, offline=False)

    assert called_symbols == ["BRK-B", "BF-B"]
    assert list(df.columns) == ["BRK.B", "BF.B"]
    assert src == "Yahoo Finance (live)"


# ==================== E3: DROP INCOMPLETE SESSION ====================

def test_e3_drop_incomplete_session_and_cache_hygiene(tmp_path) -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.risk_engine import market_data as md
    from src.risk_engine.schemas import PortfolioSpec, RiskRunOptions
    from src.risk_engine.service import analyze_portfolio

    ny = ZoneInfo("America/New_York")
    today_ny = datetime(2024, 12, 31, 10, 0, tzinfo=ny)
    after_close_ny = datetime(2024, 12, 31, 17, 0, tzinfo=ny)
    dates = pd.bdate_range("2024-07-01", "2024-12-31")
    raw = pd.DataFrame({"Close": np.linspace(100, 150, len(dates))}, index=dates)

    # 10:00 NY -> today's row dropped
    dropped = md._drop_incomplete_session(raw, now=today_ny)
    assert pd.Timestamp("2024-12-31") not in dropped.index
    assert dropped.index.max() == pd.Timestamp("2024-12-30")

    # 17:00 NY -> today's row kept
    kept = md._drop_incomplete_session(raw, now=after_close_ny)
    assert kept.index.max() == pd.Timestamp("2024-12-31")

    # Yesterday's last row untouched even before close
    yest_only = raw.loc[:"2024-12-30"]
    assert md._drop_incomplete_session(yest_only, now=today_ny).index.max() == pd.Timestamp("2024-12-30")

    # Only today's row before close -> DataError
    only_today = raw.loc[["2024-12-31"]]
    with pytest.raises(DataError):
        md._drop_incomplete_session(only_today, now=today_ny)

    # Cached file written before close must NOT contain today's bar
    with patch.object(md, "_now_ny", return_value=today_ny), patch("yfinance.download", return_value=raw):
        px, _ = fetch_price_history(["AAPL"], "2024-07-01", "2024-12-31", cache_dir=tmp_path, offline=False)
    assert px.index.max() == pd.Timestamp("2024-12-30")
    cached_df = pd.read_csv(_cache_file_path("AAPL", "2024-07-01", "2024-12-31", tmp_path), index_col=0, parse_dates=True)
    assert pd.Timestamp("2024-12-31") not in cached_df.index

    # Service result as_of equals last completed session
    res = analyze_portfolio(
        PortfolioSpec(tickers=["AAPL"], weights=[1.0]),
        prices=px,
        options=RiskRunOptions(mc_simulations=2_000, backtest_window=50),
    )
    assert res["meta"]["as_of"] == "2024-12-30"


# ==================== F3: INCOMPLETE SESSION ON CACHE READ ====================

def test_f3_incomplete_session_filtered_on_cache_read(tmp_path) -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from src.risk_engine import market_data as md
    from src.risk_engine.market_data import _atomic_write_series_csv, _read_cached_series

    ny = ZoneInfo("America/New_York")
    dates = pd.bdate_range("2024-07-01", "2024-12-31")
    series = pd.Series(np.linspace(100, 150, len(dates)), index=dates, name="AAPL")
    series.index.name = "Date"
    cpath = tmp_path / "cached_aapl.csv"

    # 1. Last row is today, read at 10:00 NY -> row dropped
    _atomic_write_series_csv(series, cpath)
    ts_1705 = datetime(2024, 12, 31, 17, 5, tzinfo=ny).timestamp()
    os.utime(cpath, (ts_1705, ts_1705))
    with patch.object(md, "_now_ny", return_value=datetime(2024, 12, 31, 10, 0, tzinfo=ny)):
        s_morning = _read_cached_series(cpath, "AAPL", touch_mtime=False)
    assert pd.Timestamp("2024-12-31") not in s_morning.index
    assert s_morning.index.max() == pd.Timestamp("2024-12-30")

    # 2. Read at 17:00 NY with file modified at 17:05 NY -> row kept
    os.utime(cpath, (ts_1705, ts_1705))
    with patch.object(md, "_now_ny", return_value=datetime(2024, 12, 31, 17, 0, tzinfo=ny)):
        s_after_fresh = _read_cached_series(cpath, "AAPL", touch_mtime=False)
    assert s_after_fresh.index.max() == pd.Timestamp("2024-12-31")

    # 3. Read at 17:00 NY with file modified at 10:00 NY -> partial bar dropped!
    ts_1000 = datetime(2024, 12, 31, 10, 0, tzinfo=ny).timestamp()
    os.utime(cpath, (ts_1000, ts_1000))
    with patch.object(md, "_now_ny", return_value=datetime(2024, 12, 31, 17, 0, tzinfo=ny)):
        s_after_stale = _read_cached_series(cpath, "AAPL", touch_mtime=False)
    assert pd.Timestamp("2024-12-31") not in s_after_stale.index
    assert s_after_stale.index.max() == pd.Timestamp("2024-12-30")

    # 4. Cache whose last row is yesterday is untouched
    yest_series = series.loc[:"2024-12-30"]
    cpath_y = tmp_path / "cached_yest.csv"
    _atomic_write_series_csv(yest_series, cpath_y)
    os.utime(cpath_y, (ts_1000, ts_1000))
    with patch.object(md, "_now_ny", return_value=datetime(2024, 12, 31, 10, 0, tzinfo=ny)):
        s_yest = _read_cached_series(cpath_y, "AAPL", touch_mtime=False)
    assert s_yest.index.max() == pd.Timestamp("2024-12-30")

    # 5. Only today's row in cache with pre-close mtime -> DataError
    only_today_path = tmp_path / "only_today.csv"
    _atomic_write_series_csv(series.loc[["2024-12-31"]], only_today_path)
    os.utime(only_today_path, (ts_1000, ts_1000))
    with patch.object(md, "_now_ny", return_value=datetime(2024, 12, 31, 17, 0, tzinfo=ny)):
        with pytest.raises(DataError):
            _read_cached_series(only_today_path, "AAPL", touch_mtime=False)
