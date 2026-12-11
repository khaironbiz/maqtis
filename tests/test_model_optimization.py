import numpy as np
import pandas as pd

from src.backtest.phase4 import get_instrument_specs
from src.models.training import (
    apply_confidence_threshold,
    select_feature_columns,
    train_chronological_baseline,
)


def _synthetic_labeled_frame(rows: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    times = pd.date_range("2025-01-01", periods=rows, freq="1h", tz="UTC")
    close = 2000.0 + np.cumsum(rng.normal(0, 2.0, size=rows))
    high = close + rng.uniform(1.0, 5.0, size=rows)
    low = close - rng.uniform(1.0, 5.0, size=rows)
    labels = rng.choice(["BUY", "SELL", "FLAT"], size=rows, p=[0.3, 0.4, 0.3])
    return pd.DataFrame({
        "candle_time": times,
        "open": close,
        "high": high,
        "low": low,
        "close": close,
        "atr_14": rng.uniform(2.0, 6.0, size=rows),
        "atr_percentile_100": rng.uniform(0.0, 1.0, size=rows),
        "rsi_14": rng.uniform(20.0, 80.0, size=rows),
        "ema_20": close,
        "ema_50": close,
        "ema_slope_20": rng.normal(0, 0.01, size=rows),
        "candle_body_ratio": rng.uniform(0.0, 1.0, size=rows),
        "range_compression": rng.uniform(0.5, 1.5, size=rows),
        "breakout_distance_up": rng.normal(0, 0.01, size=rows),
        "breakout_distance_down": rng.normal(0, 0.01, size=rows),
        "macd": rng.normal(0, 1.0, size=rows),
        "macd_signal": rng.normal(0, 1.0, size=rows),
        "macd_histogram": rng.normal(0, 0.5, size=rows),
        "adx_14": rng.uniform(10.0, 50.0, size=rows),
        "H4_rsi_14": rng.uniform(20.0, 80.0, size=rows),
        "D1_adx_14": rng.uniform(10.0, 50.0, size=rows),
        "label": labels,
    })


def test_get_instrument_specs_handles_gold_fx_and_jpy():
    assert get_instrument_specs("XAUUSD")["point_size"] == 0.01
    assert get_instrument_specs("EURUSD")["point_size"] == 0.00001
    assert get_instrument_specs("GBPUSD")["contract_size"] == 100000.0
    assert get_instrument_specs("USDJPY")["point_size"] == 0.001


def test_apply_confidence_threshold_filters_weak_signals():
    probs = pd.DataFrame({
        "BUY": [0.70, 0.40, 0.20],
        "FLAT": [0.15, 0.30, 0.15],
        "SELL": [0.15, 0.30, 0.65],
    })
    out = apply_confidence_threshold(probs, threshold=0.55)
    assert out.tolist() == ["BUY", "FLAT", "SELL"]


def test_select_feature_columns_includes_multitf_when_enabled():
    df = _synthetic_labeled_frame(10)
    base_only = select_feature_columns(df, use_multitf=False)
    with_mtf = select_feature_columns(df, use_multitf=True)
    assert "H4_rsi_14" not in base_only
    assert "H4_rsi_14" in with_mtf
    assert "D1_adx_14" in with_mtf


def test_train_lightgbm_and_xgboost_with_multitf(tmp_path):
    df = _synthetic_labeled_frame(240)
    for model_type in ("lightgbm", "xgboost"):
        res = train_chronological_baseline(
            df,
            artifact_path=tmp_path / f"{model_type}.joblib",
            model_type=model_type,
            use_multitf=True,
            confidence_threshold=0.55,
        )
        assert res["model_type"] == model_type
        assert res["use_multitf"] is True
        assert res["confidence_threshold"] == 0.55
        assert "H4_rsi_14" in res["feature_columns"]
