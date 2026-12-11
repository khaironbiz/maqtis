import pandas as pd

from src.backtest.engine import calculate_metrics, run_backtest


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
