"""Pydantic v2 schemas for the AlphaAgent FastAPI web layer."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class AgentRunRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    thread_id: Optional[str] = Field(default=None, max_length=128)
    resume: bool = False


class RiskAnalyzeRequest(BaseModel):
    tickers: list[str] = Field(..., min_length=1, max_length=10)
    weights: Optional[list[float]] = None
    portfolio_value: float = 1_000_000.0
    lookback_years: int = 5
    shocks: Optional[dict[str, float]] = None
    corr_rho: float = 0.85
    horizon_days: int = 1
    offline: Optional[bool] = None
    include_plots: bool = False


class FilingSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    ticker: Optional[str] = Field(default=None, max_length=16)
    top_k: int = Field(default=4, ge=1, le=12)


class StatusResponse(BaseModel):
    status: str = "ok"
    llm_configured: bool
    llm_provider: str
    model_name: str
    offline_default: bool
    docker_available: bool
    limits: dict[str, Any]
    observability: dict[str, Any]
    filings_count: int
