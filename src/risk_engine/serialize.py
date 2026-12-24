"""JSON-safe serialization boundary for LangGraph state & SQLite checkpointing."""

from __future__ import annotations

import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def to_jsonable(obj: Any) -> Any:
    """Recursively converts numpy/date/Path objects to plain JSON-safe Python primitives.

    Raises:
        TypeError: If a pandas DataFrame or Series is passed (must never enter AgentState).
    """
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        raise TypeError(
            f"Refusing to serialize {type(obj).__name__} into LangGraph state; "
            "convert to plain dicts/lists first."
        )
    if obj is None:
        return None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [to_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(x) for x in obj]
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON-serializable.")
