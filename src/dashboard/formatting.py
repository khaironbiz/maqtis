from datetime import datetime, timedelta, timezone

import pandas as pd

from src.features.pipeline import TIMEFRAME_SECONDS


def candle_freshness(candle_time, timeframe: str, now=None) -> dict:
    if candle_time is None or pd.isna(candle_time):
        return {"status": "no_data", "age_seconds": None}
    period = TIMEFRAME_SECONDS.get(timeframe)
    if period is None:
        return {"status": "unknown_timeframe", "age_seconds": None}

    timestamp = pd.Timestamp(candle_time)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    current = now or datetime.now(timezone.utc)
    current_timestamp = pd.Timestamp(current)
    candle_close_time = timestamp + timedelta(seconds=period)
    age_seconds = (current_timestamp - candle_close_time).total_seconds()
    if age_seconds < -300:
        status = "future_data"
    elif age_seconds <= period * 3:
        status = "fresh"
    else:
        status = "stale"
    return {"status": status, "age_seconds": age_seconds}
