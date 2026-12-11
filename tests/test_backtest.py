import pandas as pd

from src.backtest.engine import (
    calculate_metrics,
    default_session_hours,
    is_in_session,
    run_backtest,
)


def test_conservative_intrabar_exit_fills_stop_first():
    times = pd.date_range("2025-01-01", periods=4, freq="15min", tz="UTC")
    df = pd.DataFrame({
        "candle_time": times,
        "open": [100, 100, 100, 100],
        "high": [101, 103, 103, 101],
        "low": [99, 97, 97, 99],
        "close": [100, 100, 100, 100],
        "atr_14": [1.0, 1.0, 1.0, 1.0],
    })
    signals = pd.DataFrame({
        "candle_time": [times[0]],
        "direction": ["BUY"],
    })
    result = run_backtest(df, signals, initial_equity=10000)
    assert result["metrics"]["trade_count"] == 1
    assert result["trades"][0]["exit_reason"] == "STOP_SAME_CANDLE"
    assert result["trades"][0]["net_pnl"] < 0


def test_spread_slippage_and_commission_add_cost():
    times = pd.date_range("2025-01-01", periods=3, freq="15min", tz="UTC")
    df = pd.DataFrame({
        "candle_time": times,
        "open": [100, 100, 100],
        "high": [101, 101, 101],
        "low": [99, 99, 99],
        "close": [100, 100, 100],
        "atr_14": [1.0, 1.0, 1.0],
    })
    signals = pd.DataFrame({
        "candle_time": [times[0]],
        "direction": ["BUY"],
    })
    result = run_backtest(
        df,
        signals,
        spread_points=20,
        slippage_points=5,
        commission_per_contract=1,
    )
    assert result["metrics"]["total_cost"] > 0
    assert result["trades"][0]["commission"] > 0


def test_metrics_handle_winners_and_losses():
    trades = [
        {"net_pnl": 100.0, "cost": 10.0, "holding_bars": 2},
        {"net_pnl": -50.0, "cost": 10.0, "holding_bars": 3},
    ]
    metrics = calculate_metrics(trades, initial_equity=10000, candles=100)
    assert metrics["trade_count"] == 2
    assert metrics["wins"] == 1
    assert metrics["losses"] == 1
    assert metrics["profit_factor"] == 2.0
    assert metrics["exposure_pct"] == 5.0
    assert metrics["avg_holding_bars"] == 2.5
    assert metrics["avg_holding_bars_win"] == 2.0
    assert metrics["avg_holding_bars_loss"] == 3.0


def test_default_session_hours_applies_to_m15_and_m30():
    assert default_session_hours("M15") == (7, 19)
    assert default_session_hours("m30") == (7, 19)
    assert default_session_hours("H1") == (None, None)
    assert default_session_hours("H4") == (None, None)
    assert default_session_hours("D1") == (None, None)
    # Major FX pairs enable London+NY session filter on H1/H4
    assert default_session_hours("H1", instrument="GBPUSD") == (7, 19)
    assert default_session_hours("H4", instrument="GBPUSD") == (7, 19)
    assert default_session_hours("H1", instrument="XAUUSD") == (None, None)


def test_run_backtest_respects_session_filter():
    # 02:00 UTC (Asia - blocked), 10:00 UTC (London - allowed), 21:00 UTC (Late - blocked)
    times = pd.to_datetime(
        [
            "2025-01-01T02:00:00Z",
            "2025-01-01T02:15:00Z",
            "2025-01-01T10:00:00Z",
            "2025-01-01T10:15:00Z",
            "2025-01-01T21:00:00Z",
            "2025-01-01T21:15:00Z",
        ]
    )
    df = pd.DataFrame({
        "candle_time": times,
        "open": [100.0] * 6,
        "high": [100.5, 102.5, 100.5, 102.5, 100.5, 102.5],
        "low": [99.5] * 6,
        "close": [100.0, 102.0, 100.0, 102.0, 100.0, 102.0],
        "atr_14": [1.0] * 6,
    })
    signals = pd.DataFrame({
        "candle_time": [times[0], times[2], times[4]],
        "direction": ["BUY", "BUY", "BUY"],
    })
    assert is_in_session(times[2], 7, 19) is True
    assert is_in_session(times[0], 7, 19) is False
    assert is_in_session(times[4], 7, 19) is False

    result = run_backtest(
        df,
        signals,
        session_start_hour=7,
        session_end_hour=19,
        time_horizon=1,
    )
    assert result["metrics"]["trade_count"] == 1
    assert pd.Timestamp(result["trades"][0]["entry_time"]).hour == 10

