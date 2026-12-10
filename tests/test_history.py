from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src.data.history import (
    iter_date_ranges,
    keep_completed_candles,
    terminal_utc_time,
)


def test_iter_date_ranges_covers_interval_without_overlap():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    end = start + timedelta(days=5)
    ranges = list(iter_date_ranges(start, end, chunk_days=2))
    assert len(ranges) == 3
    assert ranges[0][0] == start
    assert ranges[0][1] == ranges[1][0] - timedelta(seconds=1)
    assert ranges[-1][1] == end - timedelta(seconds=1)


def test_iter_date_ranges_requires_aware_ordered_dates():
    with pytest.raises(ValueError):
        list(iter_date_ranges(datetime(2025, 1, 1), datetime(2025, 1, 2), 1))
    with pytest.raises(ValueError):
        list(iter_date_ranges(
            datetime(2025, 1, 2, tzinfo=timezone.utc),
            datetime(2025, 1, 1, tzinfo=timezone.utc),
            1,
        ))


def test_keep_completed_candles_excludes_current_bar():
    frame = pd.DataFrame({
        "candle_time": pd.to_datetime([
            "2025-01-01T10:00:00Z",
            "2025-01-01T10:15:00Z",
            "2025-01-01T10:30:00Z",
        ], utc=True),
    })
    cutoff = datetime(2025, 1, 1, 10, 40, tzinfo=timezone.utc)
    result = keep_completed_candles(frame, "M15", cutoff)
    assert result["candle_time"].tolist() == [
        pd.Timestamp("2025-01-01T10:00:00Z"),
        pd.Timestamp("2025-01-01T10:15:00Z"),
    ]


def test_terminal_time_uses_milliseconds_and_requires_valid_timestamp():
    tick = type("Tick", (), {"time_msc": 1735725600123, "time": 0})()
    assert terminal_utc_time(tick).microsecond == 123000
    with pytest.raises(RuntimeError):
        terminal_utc_time(type("Tick", (), {"time_msc": 0, "time": 0})())
