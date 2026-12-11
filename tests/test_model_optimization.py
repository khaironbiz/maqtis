import numpy as np
import pandas as pd

from src.backtest.phase4 import get_instrument_specs
from src.models.training import (
    apply_confidence_threshold,
    compute_recency_sample_weight,
    filter_lookback_window,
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


def test_lookback_window_and_recency_weights():
    times = pd.date_range("2016-01-01", periods=400, freq="10D", tz="UTC")
    df = pd.DataFrame({"candle_time": times, "label": ["BUY", "SELL"] * 200})
    trimmed = filter_lookback_window(df, max_lookback_years=6.0, min_rows=50)
    assert len(trimmed) < len(df)
    assert trimmed["candle_time"].min() >= df["candle_time"].max() - pd.Timedelta(days=int(round(6.0 * 365.25)) + 1)

    weights = compute_recency_sample_weight(
        df["label"],
        timestamps=df["candle_time"],
        recency_half_life_years=3.0,
        use_balanced=True,
    )
    assert len(weights) == len(df)
    assert weights[-1] > weights[0]


def test_refit_on_train_val_extends_training_range_without_leaking_test(tmp_path):
    df = _synthetic_labeled_frame(240)
    res_60 = train_chronological_baseline(
        df,
        artifact_path=tmp_path / "m60.joblib",
        model_type="lightgbm",
        confidence_threshold=0.55,
        refit_on_train_val=False,
    )
    res_80 = train_chronological_baseline(
        df,
        artifact_path=tmp_path / "m80.joblib",
        model_type="lightgbm",
        confidence_threshold=0.55,
        refit_on_train_val=True,
    )
    assert pd.Timestamp(res_80["training_range"][1]) > pd.Timestamp(res_60["training_range"][1])
    assert pd.Timestamp(res_80["training_range"][1]) < pd.Timestamp(res_80["test_range"][0])


def test_select_feature_columns_can_exclude_time_features():
    df = _synthetic_labeled_frame(10)
    df["atr_pct"] = 0.002
    df["close_vs_ema20_atr"] = 0.1
    df["hour_sin"] = 0.5
    df["hour_cos"] = 0.5
    with_time = select_feature_columns(df, use_multitf=False, include_time_features=True)
    no_time = select_feature_columns(df, use_multitf=False, include_time_features=False)
    assert "hour_sin" in with_time and "hour_cos" in with_time
    assert "hour_sin" not in no_time and "hour_cos" not in no_time


def test_backtest_max_cost_to_stop_ratio_skips_high_friction_bars():
    from src.backtest.engine import run_backtest

    times = pd.date_range("2025-01-01", periods=10, freq="15min", tz="UTC")
    df = pd.DataFrame({
        "candle_time": times,
        "open": [2000.0] * 10,
        "high": [2006.0] * 10,
        "low": [1998.0] * 10,
        "close": [2000.0] * 10,
        "atr_14": [5.0] * 10,  # SL = 5.0; friction = 0.25 -> cost/SL = 5.0%
    })
    signals = pd.DataFrame({"candle_time": times, "direction": ["BUY"] * 10})
    unfiltered = run_backtest(
        df, signals, spread_points=20.0, slippage_points=5.0, point_size=0.01, max_cost_to_stop_ratio=None
    )
    filtered = run_backtest(
        df, signals, spread_points=20.0, slippage_points=5.0, point_size=0.01, max_cost_to_stop_ratio=0.02
    )
    assert unfiltered["metrics"]["trade_count"] > 0
    assert filtered["metrics"]["trade_count"] == 0
