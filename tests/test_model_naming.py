from datetime import datetime, timezone

from src.dashboard.training_runner import VERSION_PATTERN
from src.models.naming import build_model_version


def test_build_model_version_trend_auto_lgbm():
    dt = datetime(2026, 12, 11, 15, 54, tzinfo=timezone.utc)
    name = build_model_version(
        instrument="XAUUSD",
        strategy_mode="trend",
        timeframe="M15",
        model_type="lightgbm",
        session_mode="auto",
        trained_at=dt,
    )
    assert name == "xauusd-1-m15-lgbm-1-2612111554"
    assert len(name) <= 32
    assert VERSION_PATTERN.match(name)


def test_build_model_version_ranging_custom_xgb():
    dt = datetime(2026, 12, 11, 7, 5, tzinfo=timezone.utc)
    name = build_model_version(
        instrument="GBPUSD",
        strategy_mode="ranging",
        timeframe="H4",
        model_type="xgboost",
        use_session_filter=True,
        session_start_hour=19,
        session_end_hour=7,
        trained_at=dt,
    )
    assert name == "gbpusd-0-h4-xgb-2-2612110705"
    assert len(name) <= 32
    assert VERSION_PATTERN.match(name)


def test_build_model_version_24h_logistic_and_long_symbol_cap():
    dt = datetime(2026, 12, 11, 23, 59, tzinfo=timezone.utc)
    name = build_model_version(
        instrument="EURUSD",
        strategy_mode="trend",
        timeframe="D1",
        model_type="logistic",
        use_session_filter=False,
        trained_at=dt,
    )
    assert name == "eurusd-1-d1-log-3-2612112359"
    assert len(name) <= 32
    assert VERSION_PATTERN.match(name)

    long_name = build_model_version(
        instrument="VERYLONGSYMBOL",
        strategy_mode="trend",
        timeframe="M15",
        model_type="lightgbm",
        session_mode="auto",
        trained_at=dt,
    )
    assert len(long_name) <= 32
    assert VERSION_PATTERN.match(long_name)
