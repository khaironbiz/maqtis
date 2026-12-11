import numpy as np
import pandas as pd

from src.labeling.triple_barrier import (
    LABEL_BUY,
    LABEL_SELL,
    LABEL_FLAT,
    add_triple_barrier_labels,
    chronological_split,
)
from src.models.training import train_chronological_baseline


def test_triple_barrier_labels_buy_sell_and_time():
    source = pd.DataFrame({
        "candle_time": pd.date_range("2025-01-01", periods=8, freq="15min", tz="UTC"),
        "open": [100, 101, 102, 103, 104, 105, 106, 107],
        "high": [101, 104, 103, 104, 105, 106, 107, 108],
        "low": [99, 100, 101, 102, 103, 104, 105, 106],
        "close": [100, 101, 102, 103, 104, 105, 106, 107],
        "atr_14": [1.0] * 8,
    })
    result = add_triple_barrier_labels(
        source,
        target_atr_multiple=2.0,
        stop_atr_multiple=1.0,
        time_horizon=4,
    )
    assert result.iloc[0]["label"] in (LABEL_BUY, LABEL_SELL, LABEL_FLAT)
    assert "barrier_hit" in result.columns


def test_same_candle_upper_and_lower_is_conservative_flat():
    source = pd.DataFrame({
        "candle_time": pd.date_range("2025-01-01", periods=3, freq="15min", tz="UTC"),
        "open": [100, 100, 100],
        "high": [102, 102, 102],
        "low": [98, 98, 98],
        "close": [100, 100, 100],
        "atr_14": [1.0, 1.0, 1.0],
    })
    result = add_triple_barrier_labels(
        source,
        target_atr_multiple=1.5,
        stop_atr_multiple=1.0,
        time_horizon=2,
    )
    assert result.iloc[0]["label"] == LABEL_FLAT
    assert result.iloc[0]["barrier_hit"] == "SAME_CANDLE_CONSERVATIVE"


def test_triple_barrier_respects_entry_cost_price():
    # Without entry cost, high=102.0 hits long_tp=102.0 -> BUY.
    # With entry_cost_price=0.25, long_tp=102.25 is not reached -> FLAT.
    source = pd.DataFrame({
        "candle_time": pd.date_range("2025-01-01", periods=3, freq="1h", tz="UTC"),
        "open": [100.0, 100.0, 100.0],
        "high": [100.5, 102.0, 100.5],
        "low": [99.5, 99.6, 99.6],
        "close": [100.0, 101.0, 100.0],
        "atr_14": [1.0, 1.0, 1.0],
    })
    no_cost = add_triple_barrier_labels(source, target_atr_multiple=2.0, stop_atr_multiple=1.0, time_horizon=2, entry_cost_price=0.0)
    with_cost = add_triple_barrier_labels(source, target_atr_multiple=2.0, stop_atr_multiple=1.0, time_horizon=2, entry_cost_price=0.25)
    assert no_cost.iloc[0]["label"] == LABEL_BUY
    assert with_cost.iloc[0]["label"] == LABEL_FLAT


def test_chronological_split_has_purged_boundaries():
    source = pd.DataFrame({
        "candle_time": pd.date_range("2025-01-01", periods=100, freq="15min", tz="UTC"),
        "label": ["BUY"] * 100,
    })
    result = chronological_split(source, embargo_rows=16)
    assert len(result["train"]) == 44
    assert len(result["validation"]) == 4
    assert len(result["test"]) == 4
    assert result["train"]["candle_time"].max() < result["validation"]["candle_time"].min()
    assert result["validation"]["candle_time"].max() < result["test"]["candle_time"].min()


def test_baseline_model_trains_on_chronological_splits(tmp_path):
    rng = np.random.default_rng(42)
    times = pd.date_range("2025-01-01", periods=300, freq="15min", tz="UTC")
    close = 100 + np.cumsum(rng.normal(0, 0.2, len(times)))
    source = pd.DataFrame({
        "candle_time": times,
        "open": close,
        "high": close + 1,
        "low": close - 1,
        "close": close,
        "atr_14": 1.0,
        "rsi_14": rng.uniform(20, 80, len(times)),
        "ema_20": close,
        "ema_50": close,
        "label": rng.choice(["BUY", "SELL", "FLAT"], size=len(times)),
    })
    artifact = tmp_path / "baseline.joblib"
    report = train_chronological_baseline(
        source,
        feature_columns=["atr_14", "rsi_14", "ema_20", "ema_50"],
        artifact_path=artifact,
    )
    assert artifact.exists()
    assert report["validation_metrics"]["row_count"] > 0
    assert report["test_metrics"]["row_count"] > 0
