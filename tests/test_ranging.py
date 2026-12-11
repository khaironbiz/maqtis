import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import default_session_hours, is_in_session
from src.dashboard.training_runner import TrainingConfig, build_training_commands, validate_training_config
from src.features.indicators import add_basic_features
from src.labeling.triple_barrier import add_triple_barrier_labels
from src.models.ranging import (
    RANGING_EXTRA_FEATURE_COLUMNS,
    apply_ranging_regime_filter,
    ensure_ranging_features,
    is_ranging_regime,
    normalize_strategy_mode,
    ranging_rule_baseline,
)
from src.models.training import select_feature_columns, train_chronological_baseline


def _synthetic_oscillating_candles(rows: int = 320) -> pd.DataFrame:
    times = pd.date_range("2026-01-01", periods=rows, freq="15min", tz="UTC")
    idx = np.arange(rows, dtype=float)
    # Oscillating sideway series around 2500 with mild noise
    close = 2500.0 + 12.0 * np.sin(idx / 5.0) + 3.0 * np.cos(idx / 2.3)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + 4.0
    low = np.minimum(open_, close) - 4.0
    return pd.DataFrame({
        "candle_time": times,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "tick_volume": np.full(rows, 100, dtype=int),
        "spread_points": np.full(rows, 20, dtype=int),
    })


def test_add_basic_features_includes_ranging_indicators():
    df = add_basic_features(_synthetic_oscillating_candles(150))
    for col in RANGING_EXTRA_FEATURE_COLUMNS:
        assert col in df.columns
        assert df[col].dropna().shape[0] > 50


def test_is_ranging_regime_and_filter():
    df = pd.DataFrame({
        "adx_14": [15.0, 22.0, 35.0, 18.0],
        "ema_spread_atr": [0.4, -1.2, 0.5, 2.5],
        "bb_pct_b": [0.1, 0.9, 0.1, 0.9],
        "bb_width_pct": [0.01, 0.01, 0.02, 0.02],
        "zscore_20": [-1.8, 1.9, -1.8, 1.9],
        "stoch_k_14": [10.0, 90.0, 10.0, 90.0],
        "range_pos_20": [0.1, 0.9, 0.1, 0.9],
        "ema_slope_abs": [0.0001, 0.0002, 0.005, 0.005],
        "rsi_14": [28.0, 72.0, 28.0, 72.0],
    })
    mask = is_ranging_regime(df, adx_max=25.0, max_ema_spread_atr=1.5)
    assert mask.tolist() == [True, True, False, False]

    raw_signals = pd.Series(["BUY", "SELL", "BUY", "SELL"])
    filtered = apply_ranging_regime_filter(raw_signals, df, adx_max=25.0, max_ema_spread_atr=1.5)
    assert filtered.tolist() == ["BUY", "SELL", "FLAT", "FLAT"]


def test_ranging_rule_baseline_emits_mean_reversion_signals():
    df = pd.DataFrame({
        "candle_time": pd.date_range("2026-01-01", periods=4, freq="15min", tz="UTC"),
        "adx_14": [18.0, 18.0, 40.0, 18.0],
        "ema_spread_atr": [0.2, -0.3, 0.1, 0.1],
        "bb_pct_b": [0.05, 0.95, 0.05, 0.50],
        "bb_width_pct": [0.01, 0.01, 0.01, 0.01],
        "zscore_20": [-2.0, 2.0, -2.0, 0.0],
        "stoch_k_14": [5.0, 95.0, 5.0, 50.0],
        "range_pos_20": [0.05, 0.95, 0.05, 0.50],
        "ema_slope_abs": [0.0001, 0.0001, 0.005, 0.0001],
        "rsi_14": [30.0, 70.0, 25.0, 50.0],
    })
    out = ranging_rule_baseline(df, adx_max=25.0)
    assert out["direction"].tolist() == ["BUY", "SELL", "FLAT", "FLAT"]


def test_train_chronological_baseline_ranging_mode_persists_metadata(tmp_path):
    raw = _synthetic_oscillating_candles(320)
    featured = add_basic_features(raw)
    labeled = add_triple_barrier_labels(
        featured,
        target_atr_multiple=1.2,
        stop_atr_multiple=1.0,
        time_horizon=12,
    )
    artifact = tmp_path / "XAUUSD_M15_ranging_test.joblib"
    result = train_chronological_baseline(
        labeled,
        artifact_path=artifact,
        model_type="logistic",
        strategy_mode="ranging",
        ranging_adx_max=28.0,
        target_atr_multiple=1.2,
        stop_atr_multiple=1.0,
        time_horizon=12,
        confidence_threshold=0.0,
    )
    assert result["strategy_mode"] == "ranging"
    assert result["ranging_adx_max"] == pytest.approx(28.0)
    assert "bb_pct_b" in result["feature_columns"]
    assert artifact.exists()


def test_select_feature_columns_and_normalize_mode():
    df = ensure_ranging_features(_synthetic_oscillating_candles(120))
    cols = select_feature_columns(df, strategy_mode="ranging")
    assert "bb_pct_b" in cols
    assert "zscore_20" in cols
    assert normalize_strategy_mode("sideway") == "ranging"
    assert normalize_strategy_mode("trend") == "trend"


def test_training_runner_passes_ranging_flags():
    cfg = validate_training_config(
        TrainingConfig(
            instrument="XAUUSD",
            timeframe="M15",
            model_version="ranging-v1",
            strategy_mode="ranging",
            ranging_adx_max=22.0,
            run_features=False,
            run_training=True,
            run_backtest=False,
        )
    )
    cmds = build_training_commands(cfg, python_executable="python")
    assert len(cmds) == 1
    cmd = cmds[0][2]
    assert "--strategy-mode" in cmd
    assert "ranging" in cmd
    assert "--ranging-adx-max" in cmd
    assert "22.0" in cmd
    assert cfg.session_start_hour == 19
    assert cfg.session_end_hour == 7
    assert "--session-start-hour" in cmd
    assert "19" in cmd
    assert "--session-end-hour" in cmd
    assert "7" in cmd


def test_default_session_hours_switches_by_strategy_mode():
    assert default_session_hours("M15", "trend") == (7, 19)
    assert default_session_hours("M30", "trend") == (7, 19)
    assert default_session_hours("M15", "ranging") == (19, 7)
    assert default_session_hours("M30", "ranging") == (19, 7)
    assert default_session_hours("H4", "ranging") == (None, None)

    assert is_in_session("2026-01-01T19:00:00Z", 19, 7) is True
    assert is_in_session("2026-01-01T02:30:00Z", 19, 7) is True
    assert is_in_session("2026-01-01T06:59:00Z", 19, 7) is True
    assert is_in_session("2026-01-01T07:00:00Z", 19, 7) is False
    assert is_in_session("2026-01-01T14:00:00Z", 19, 7) is False

