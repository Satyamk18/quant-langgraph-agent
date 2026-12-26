"""Validated Pydantic schemas and run options for the portfolio risk engine."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

TICKER_RE = re.compile(r"^[A-Z][A-Z0-9]{0,9}([.\-][A-Z0-9]{1,3})?$")


_TRAILING_HINT_RE = re.compile(
    r"\s*Please\s+(?:clarify|restate)[^.]*\.?\s*$",
    re.IGNORECASE,
)


def format_validation_error(exc: Exception) -> str:
    """Formats a pydantic ValidationError into a single clean user-facing line."""
    if not isinstance(exc, ValidationError):
        single = " ".join(str(exc).split())
        single = _TRAILING_HINT_RE.sub("", single).strip()
        if single and not single.endswith("."):
            single += "."
        return f"{single} Please restate your portfolio.".strip()

    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ()) if p != "")
        msg = str(err.get("msg", "")).strip()
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, ") :].strip()
        msg = " ".join(msg.split())
        msg = _TRAILING_HINT_RE.sub("", msg).strip()
        if loc:
            if msg.lower().startswith(loc.lower()):
                parts.append(msg)
            else:
                parts.append(f"{loc}: {msg}")
        else:
            parts.append(msg)
    joined = "; ".join(p.rstrip(".") for p in parts if p) if parts else "Invalid portfolio specification"
    return f"{joined}. Please restate your portfolio."


def validate_ticker_symbol(raw: str) -> str:
    """Normalizes and validates a stock ticker symbol against a strict allowlist regex."""
    if not isinstance(raw, str):
        raise ValueError(f"Ticker must be a string, got {type(raw).__name__}.")
    cleaned = raw.strip().upper()
    if not TICKER_RE.match(cleaned):
        raise ValueError(
            f"Invalid ticker symbol '{raw}'. Use standard uppercase symbols like AAPL, BRK-B, or BF.B."
        )
    return cleaned


@dataclass(frozen=True)
class RiskRunOptions:
    """Immutable engine resource caps (never controllable by LLM/user prompt)."""

    conf_levels: tuple[float, ...] = (0.95, 0.99)
    seed: int = 42
    mc_simulations: int = 500_000
    backtest_window: int = 250


class PortfolioSpec(BaseModel):
    """Trust-boundary schema validating portfolio parameters from LLM or CLI/MCP."""

    tickers: list[str] = Field(..., min_length=1, max_length=10)
    weights: Optional[list[float]] = None
    portfolio_value: float = 1_000_000.0
    lookback_years: int = 5
    shocks: Optional[dict[str, float]] = None
    corr_rho: float = 0.85
    horizon_days: int = 1
    unsupported: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)

    @field_validator("tickers")
    @classmethod
    def _validate_tickers(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("At least 1 ticker symbol is required.")
        if len(v) > 10:
            raise ValueError(f"At most 10 tickers are supported, got {len(v)}.")
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in v:
            sym = validate_ticker_symbol(raw)
            canon = sym.replace(".", "-")
            if canon in seen:
                raise ValueError(f"Duplicate ticker '{sym}' is not allowed.")
            seen.add(canon)
            normalized.append(sym)
        return normalized

    @field_validator("portfolio_value")
    @classmethod
    def _validate_portfolio_value(cls, v: float) -> float:
        val = float(v)
        if not math.isfinite(val) or val <= 0.0 or val > 1e12:
            raise ValueError(
                f"portfolio_value must be finite and in (0, 1e12], got {v}."
            )
        return val

    @field_validator("lookback_years")
    @classmethod
    def _validate_lookback_years(cls, v: int) -> int:
        if v < 1 or v > 15:
            raise ValueError(f"lookback_years must be between 1 and 15, got {v}.")
        return int(v)

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "PortfolioSpec":
        k = len(self.tickers)

        # Weights validation (never silently normalize arbitrary sums)
        if self.weights is not None:
            if len(self.weights) != k:
                raise ValueError(
                    f"Number of weights ({len(self.weights)}) must match number of tickers ({k})."
                )
            w_floats: list[float] = []
            for idx, w in enumerate(self.weights):
                wf = float(w)
                if not math.isfinite(wf) or wf <= 0.0:
                    raise ValueError(
                        f"Weight for {self.tickers[idx]} must be > 0 (long-only in v1), got {w}."
                    )
                w_floats.append(wf)

            total = sum(w_floats)
            if abs(total - 1.0) <= 1e-6:
                self.weights = w_floats
            elif abs(total - 100.0) <= 0.01:
                self.weights = [w / 100.0 for w in w_floats]
                msg = "Weights interpreted as percentages"
                if msg not in self.assumptions:
                    self.assumptions.append(msg)
            else:
                raise ValueError(
                    f"Portfolio weights must sum to 1.0 (or 100%), got {total:.4f}. "
                    "Please clarify your target allocation."
                )

        # Shocks validation
        if self.shocks is not None:
            norm_shocks: dict[str, float] = {}
            ticker_set = set(self.tickers)
            for raw_k, raw_v in self.shocks.items():
                sym = validate_ticker_symbol(raw_k)
                if sym not in ticker_set:
                    raise ValueError(
                        f"Shock ticker '{sym}' is not in the portfolio {self.tickers}."
                    )
                sv = float(raw_v)
                if not math.isfinite(sv) or sv < -1.0 or sv > 1.0:
                    raise ValueError(
                        f"Shock for {sym} must be in [-1.0, 1.0], got {raw_v}."
                    )
                norm_shocks[sym] = sv
            self.shocks = norm_shocks

        # Correlation spike rho validation
        rho = float(self.corr_rho)
        if not math.isfinite(rho):
            raise ValueError(f"corr_rho must be finite, got {self.corr_rho}.")
        if k >= 2:
            lower = -1.0 / (k - 1)
            if not (lower < rho <= 1.0):
                raise ValueError(
                    f"corr_rho must lie in ({lower:.4f}, 1.0] for {k} assets, got {rho}."
                )
        self.corr_rho = rho

        # Horizon days: only 1-day supported in v1
        if self.horizon_days != 1:
            note = f"{self.horizon_days}-day horizon requested; ran 1-day (only 1-day supported in v1)"
            if note not in self.unsupported:
                self.unsupported.append(note)
            self.horizon_days = 1

        return self

    def resolved_weights(self) -> list[float]:
        """Returns explicit weights or equal weights without mutating self."""
        if self.weights is not None:
            return list(self.weights)
        k = len(self.tickers)
        return [1.0 / k] * k
