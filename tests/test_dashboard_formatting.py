from datetime import datetime, timezone

from src.dashboard.formatting import candle_freshness


def test_candle_freshness_uses_candle_close_time():
    now = datetime(2026, 12, 10, 10, 16, tzinfo=timezone.utc)
    result = candle_freshness("2026-12-10T10:00:00Z", "M15", now=now)
    assert result["status"] == "fresh"


def test_candle_freshness_reports_stale_future_and_missing():
    now = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    assert candle_freshness("2026-12-10T10:00:00Z", "M15", now)["status"] == "stale"
    assert candle_freshness("2026-12-10T12:00:00Z", "M15", now)["status"] == "future_data"
    assert candle_freshness(None, "M15", now)["status"] == "no_data"
