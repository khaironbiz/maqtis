import pandas as pd

from src.features.indicators import add_basic_features
from src.features.pipeline import _align_higher_timeframes, align_completed_candles, compute_quality_report


def sample_candles():
    times = pd.date_range("2025-01-01", periods=30, freq="1h", tz="UTC")
    close = pd.Series(range(100, 130), dtype="float")
    return pd.DataFrame({
        "candle_time": times,
        "open": close - 0.2,
        "high": close + 1,
        "low": close - 1,
        "close": close,
        "tick_volume": 100,
        "real_volume": 0,
        "spread_points": 20,
    })


def test_basic_features_are_added_without_changing_rows():
    source = sample_candles()
    result = add_basic_features(source)
    assert len(result) == len(source)
    for column in (
        "atr_14", "rsi_14", "ema_20", "ema_50", "ema_slope_20",
        "candle_body_ratio", "range_compression", "breakout_distance_up",
        "macd", "adx_14",
    ):
        assert column in result.columns


def test_h4_candle_is_not_visible_before_completion():
    base = pd.DataFrame({
        "candle_time": pd.to_datetime([
            "2025-01-01T03:59:00Z",
            "2025-01-01T04:00:00Z",
            "2025-01-01T04:15:00Z",
        ], utc=True),
        "close": [1.0, 2.0, 3.0],
    })
    h4 = pd.DataFrame({
        "candle_time": pd.to_datetime(["2025-01-01T00:00:00Z"], utc=True),
        "close": [99.0],
    })
    result = align_completed_candles(base, h4, "H4")
    assert pd.isna(result.loc[0, "H4_close"])
    assert result.loc[1, "H4_close"] == 99.0
    assert result.loc[2, "H4_close"] == 99.0


def test_quality_report_detects_duplicates_invalid_rows_and_gaps():
    source = pd.DataFrame({
        "candle_time": pd.to_datetime([
            "2025-01-01T00:00:00Z",
            "2025-01-01T00:15:00Z",
            "2025-01-01T00:15:00Z",
            "2025-01-01T01:00:00Z",
        ], utc=True),
        "open": [10, 10, 10, 10],
        "high": [12, 8, 12, 12],
        "low": [9, 9, 9, 9],
        "close": [11, 11, 11, 11],
    })
    report = compute_quality_report(source, "M15")
    assert report["duplicate_count"] == 1
    assert report["invalid_ohlc_count"] == 1
    assert report["gap_count"] == 1


def test_align_higher_timeframes_only_attaches_strictly_higher_timeframes():
    m15 = pd.DataFrame({
        "candle_time": pd.to_datetime(["2025-01-01T04:00:00Z", "2025-01-01T04:15:00Z"], utc=True),
        "close": [10.0, 11.0],
    })
    h4 = pd.DataFrame({
        "candle_time": pd.to_datetime(["2025-01-01T00:00:00Z", "2025-01-01T04:00:00Z"], utc=True),
        "close": [100.0, 105.0],
    })
    d1 = pd.DataFrame({
        "candle_time": pd.to_datetime(["2024-12-31T00:00:00Z"], utc=True),
        "close": [999.0],
    })
    frames = {"M15": m15, "H4": h4, "D1": d1}

    aligned_m15 = _align_higher_timeframes("M15", frames)
    assert "H4_close" in aligned_m15.columns
    assert "D1_close" in aligned_m15.columns

    aligned_h4 = _align_higher_timeframes("H4", frames)
    assert "D1_close" in aligned_h4.columns
    assert "M15_close" not in aligned_h4.columns
