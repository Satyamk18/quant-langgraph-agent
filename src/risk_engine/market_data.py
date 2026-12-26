"""Market data fetching, hashed CSV caching, cleaning, and simple-return computation."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import time
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Optional, Sequence
from zoneinfo import ZoneInfo

import pandas as pd

from .schemas import validate_ticker_symbol

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = os.path.join("data", "price_cache")
DEFAULT_CACHE_MAX_AGE_DAYS = 30.0
DEFAULT_CACHE_MAX_FILES = 200


class DataError(Exception):
    """Raised when market data cannot be fetched, loaded, or validated."""


def validate_ticker(s: str) -> str:
    """Validates and normalizes a single ticker symbol."""
    return validate_ticker_symbol(s)


def yahoo_symbol(ticker: str) -> str:
    """Maps a share-class ticker (e.g. BRK.B, BF.B) to Yahoo Finance's hyphenated symbol."""
    return ticker.strip().upper().replace(".", "-")


def _now_ny() -> datetime:
    """Injectable New York clock used to drop incomplete intraday sessions."""
    return datetime.now(ZoneInfo("America/New_York"))


def _drop_incomplete_session(
    prices: pd.DataFrame,
    now: Optional[datetime] = None,
    tz: str = "America/New_York",
    close_buffer: dt_time = dt_time(16, 30),
) -> pd.DataFrame:
    """Drops today's intraday row when fetched before US market close + buffer."""
    if prices is None or prices.empty:
        raise DataError("Price DataFrame is empty.")
    df = prices.copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx

    zone = ZoneInfo(tz)
    cur = (now.astimezone(zone) if now.tzinfo is not None else now.replace(tzinfo=zone)) if now is not None else _now_ny().astimezone(zone)
    if cur.timetz().replace(tzinfo=None) < close_buffer:
        today_ny = cur.date()
        last_date = df.index.max().date()
        if last_date == today_ny:
            logger.info("Dropping incomplete intraday session bar for %s (%s < %s).", today_ny, cur.strftime("%H:%M"), close_buffer.strftime("%H:%M"))
            df = df[df.index.date < today_ny]

    if df.empty:
        raise DataError("No completed daily trading sessions remain after dropping today's incomplete bar.")
    return df


def resolve_window(lookback_years: int, today: Optional[date] = None) -> tuple[str, str]:
    """Resolves inclusive ``(start, end)`` ISO dates for a lookback window in years."""
    if lookback_years < 1 or lookback_years > 15:
        raise ValueError(f"lookback_years must be between 1 and 15, got {lookback_years}.")
    end_dt = today or date.today()
    try:
        start_dt = end_dt.replace(year=end_dt.year - lookback_years)
    except ValueError:
        # Handle Feb 29 on leap years
        start_dt = end_dt.replace(year=end_dt.year - lookback_years, day=28)
    return start_dt.isoformat(), end_dt.isoformat()


def _cache_file_path(ticker: str, start: str, end: str, cache_dir: str | Path) -> Path:
    digest = hashlib.sha256(f"{yahoo_symbol(ticker)}|{start}|{end}".encode("utf-8")).hexdigest()[:24]
    return Path(cache_dir) / f"{digest}.csv"


def _is_cache_fresh(path: Path, end: str, ttl_hours: float, offline: bool) -> bool:
    if not path.exists():
        return False
    if offline:
        return True
    end_dt = date.fromisoformat(end)
    if (date.today() - end_dt).days > 2:
        return True
    age_hours = (time.time() - path.stat().st_mtime) / 3600.0
    return age_hours <= ttl_hours


def _read_int_or_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using default %s.", name, raw, default)
        return default


def cleanup_price_cache(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    *,
    max_age_days: Optional[float] = None,
    max_files: Optional[int] = None,
    protect: Optional[set[Path]] = None,
) -> int:
    """Evicts expired or excess hashed CSV cache files so disk usage stays bounded.

    Removes ``.csv`` files older than ``max_age_days`` and trims oldest files if
    more than ``max_files`` remain. A limit of ``-1`` disables that eviction rule.
    Paths in ``protect`` are never removed. Never deletes active temporary files.

    Returns:
        Number of cache files removed.
    """
    root = Path(cache_dir)
    if not root.exists():
        return 0

    resolved_max_age = (
        max_age_days
        if max_age_days is not None
        else _read_int_or_float_env("ALPHA_CACHE_MAX_AGE_DAYS", DEFAULT_CACHE_MAX_AGE_DAYS)
    )
    resolved_max_files = (
        max_files
        if max_files is not None
        else int(_read_int_or_float_env("ALPHA_CACHE_MAX_FILES", float(DEFAULT_CACHE_MAX_FILES)))
    )
    protected_resolved = {p.resolve() for p in (protect or set())}

    now = time.time()
    max_age_sec = resolved_max_age * 86400.0
    removed = 0
    entries: list[tuple[float, Path]] = []

    for p in root.iterdir():
        if not p.is_file() or p.suffix != ".csv" or p.name.startswith(".tmp_price_"):
            continue
        is_protected = p.resolve() in protected_resolved
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        if not is_protected and resolved_max_age >= 0 and (now - mtime) > max_age_sec:
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
        else:
            entries.append((mtime, p))

    if resolved_max_files >= 0 and len(entries) > resolved_max_files:
        entries.sort(key=lambda item: item[0])  # oldest first
        excess = len(entries) - resolved_max_files
        for _, p in entries:
            if excess <= 0:
                break
            if p.resolve() in protected_resolved:
                continue
            try:
                p.unlink()
                removed += 1
                excess -= 1
            except OSError:
                pass

    return removed


def _atomic_write_series_csv(series: pd.Series, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(target_path.parent),
            prefix=".tmp_price_",
            suffix=".csv",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            series.to_frame(name="price").to_csv(tmp)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _read_cached_series(path: Path, ticker: str, *, touch_mtime: bool = True) -> pd.Series:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.empty:
        raise DataError(f"Cached price file for {ticker} is empty.")
    col = "price" if "price" in df.columns else df.columns[0]
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    s.index = pd.to_datetime(s.index)
    if getattr(s.index, "tz", None) is not None:
        s.index = s.index.tz_localize(None)
    s.index.name = "Date"
    s.name = ticker
    if s.empty:
        raise DataError(f"Cached price file for {ticker} has no valid numeric rows.")

    # F3: Never trust an intraday bar dated today if read before 16:30 NY OR written before 16:30 NY.
    ny = ZoneInfo("America/New_York")
    close_buffer = dt_time(16, 30)
    now_ny = _now_ny().astimezone(ny)
    last_date = s.index.max().date()
    if last_date == now_ny.date():
        file_mtime_ny = datetime.fromtimestamp(path.stat().st_mtime, tz=ny)
        written_before_close = (
            file_mtime_ny.date() == last_date
            and file_mtime_ny.timetz().replace(tzinfo=None) < close_buffer
        )
        if now_ny.timetz().replace(tzinfo=None) < close_buffer or written_before_close:
            logger.info("Dropping potentially incomplete cached bar for %s on %s.", ticker, last_date)
            s = s[s.index.date < last_date]
            if s.empty:
                raise DataError(
                    f"No completed daily trading sessions remain in cache for {ticker} after dropping {last_date}."
                )

    if touch_mtime:
        try:
            os.utime(path)
        except OSError:
            pass
    return s


def _extract_price_frame(raw: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Extract adjusted close (or close) prices for ``tickers`` from yfinance output."""
    if raw is None or raw.empty:
        raise DataError("Downloaded DataFrame is empty.")

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        level1 = raw.columns.get_level_values(1)

        for field in ("Adj Close", "Close"):
            if field in level0:
                prices = raw[field].copy()
                break
        else:
            for field in ("Adj Close", "Close"):
                if field in level1:
                    prices = raw.xs(field, axis=1, level=1).copy()
                    break
            else:
                raise DataError(
                    "Neither 'Adj Close' nor 'Close' column found in downloaded data."
                )
    else:
        if "Adj Close" in raw.columns and len(tickers) == 1:
            prices = raw[["Adj Close"]].rename(columns={"Adj Close": tickers[0]}).copy()
        elif "Close" in raw.columns and len(tickers) == 1:
            prices = raw[["Close"]].rename(columns={"Close": tickers[0]}).copy()
        elif all(t in raw.columns for t in tickers):
            prices = raw[list(tickers)].copy()
        else:
            raise DataError(
                f"Expected ticker columns {list(tickers)} or 'Adj Close'/'Close', "
                f"got {list(raw.columns)}."
            )

    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise DataError(f"Missing required ticker(s) in data: {', '.join(missing)}.")

    return prices[list(tickers)].copy()


def clean_prices(prices: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Clean and validate an aligned price DataFrame."""
    if prices is None or prices.empty:
        raise DataError("Price DataFrame is empty.")

    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        raise DataError(f"Missing required ticker(s): {', '.join(missing)}.")

    df = prices[list(tickers)].copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"

    df = df.sort_index()
    dup_count = int(df.index.duplicated(keep="last").sum())
    if dup_count > 0:
        logger.warning("Dropped %d duplicate date row(s).", dup_count)
        df = df[~df.index.duplicated(keep="last")]

    df = df.apply(pd.to_numeric, errors="coerce")
    nan_rows = int(df.isna().any(axis=1).sum())
    if nan_rows > 0:
        logger.info("Dropped %d row(s) containing NaN prices.", nan_rows)
        df = df.dropna(how="any")

    if len(df) < 2:
        raise DataError(
            f"At least 2 valid price rows are required to compute returns, got {len(df)}."
        )

    if (df <= 0).any().any():
        bad_cols = [col for col in df.columns if (df[col] <= 0).any()]
        raise DataError(
            f"Non-positive prices detected for ticker(s): {', '.join(bad_cols)}."
        )

    return df


def fetch_price_history(
    tickers: Sequence[str],
    start: str,
    end: str,
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    offline: Optional[bool] = None,
    ttl_hours: float = 12.0,
) -> tuple[pd.DataFrame, str]:
    """Fetch daily adjusted close prices with hashed per-ticker CSV caching."""
    norm_tickers = [validate_ticker(t) for t in tickers]
    is_offline = (
        offline
        if offline is not None
        else os.getenv("ALPHA_OFFLINE", "0").strip().lower() in ("1", "true", "yes")
    )

    cached_series: dict[str, pd.Series] = {}
    used_paths: set[Path] = set()
    misses: list[str] = []

    is_historical_window = (date.today() - date.fromisoformat(end)).days > 2
    for t in norm_tickers:
        cpath = _cache_file_path(t, start, end, cache_dir)
        used_paths.add(cpath)
        if _is_cache_fresh(cpath, end, ttl_hours, is_offline):
            try:
                # Only refresh mtime for pinned historical windows so recent windows keep accurate TTL age
                s = _read_cached_series(cpath, t, touch_mtime=is_historical_window)
                if not s.empty:
                    cached_series[t] = s
                    continue
            except Exception as exc:
                logger.warning("Ignoring unreadable cache for %s: %s", t, exc)
        misses.append(t)

    if misses and is_offline:
        raise DataError(
            f"Offline mode: no cached prices for {', '.join(misses)}. "
            "Internet access is required once to populate the price cache."
        )

    if misses:
        end_exclusive = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
        yahoo_misses = [yahoo_symbol(t) for t in misses]
        try:
            import yfinance as yf

            raw = yf.download(
                yahoo_misses,
                start=start,
                end=end_exclusive,
                auto_adjust=True,
                progress=False,
            )
            extracted = _extract_price_frame(raw, yahoo_misses)
        except DataError:
            raise
        except Exception as exc:
            raise DataError(
                f"Failed to download prices for {', '.join(misses)} from Yahoo Finance: {exc}. "
                "Internet access is required once or pre-seed the local cache."
            ) from exc

        for t, ysym in zip(misses, yahoo_misses):
            s = pd.to_numeric(extracted[ysym], errors="coerce").dropna()
            if s.empty:
                raise DataError(f"No price data returned for ticker '{t}'.")
            s.index = pd.to_datetime(s.index)
            if getattr(s.index, "tz", None) is not None:
                s.index = s.index.tz_localize(None)
            s.index.name = "Date"
            s.name = t
            # Drop today's incomplete intraday bar BEFORE caching so partial bars never persist.
            s_df = _drop_incomplete_session(s.to_frame(name=t))
            s_clean = s_df[t]
            _atomic_write_series_csv(s_clean, _cache_file_path(t, start, end, cache_dir))
            cached_series[t] = s_clean

        cleanup_price_cache(cache_dir, protect=used_paths)

    max_len = max(len(s) for s in cached_series.values())
    joined = pd.concat([cached_series[t] for t in norm_tickers], axis=1, join="inner")
    cleaned = clean_prices(joined, norm_tickers)

    if max_len > 0 and len(cleaned) < 0.9 * max_len:
        cleaned.attrs["shortened_note"] = (
            f"Inner join aligned sample to {len(cleaned)} common trading days "
            f"(shortest overlapping history; longest single series had {max_len} days)"
        )

    if len(cached_series) == len(misses):
        source = "Yahoo Finance (live)"
    elif not misses:
        source = "Local cache"
    else:
        source = "Mixed (cache + live)"

    return cleaned, source


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily simple percentage returns and enforce the >= 100 returns floor."""
    if prices is None or len(prices) < 2:
        raise DataError("At least 2 price rows are required to compute returns.")
    returns = prices.pct_change().dropna(how="any")
    if returns.empty:
        raise DataError("Computed returns DataFrame is empty.")
    if len(returns) < 100:
        raise DataError(
            f"At least 100 aligned daily returns are required for reliable VaR estimation, got {len(returns)}."
        )
    return returns
