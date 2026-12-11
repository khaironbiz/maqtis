from datetime import datetime, timezone
import io

import pandas as pd
import pytest

from src.dashboard.formatting import (
    _write_minimal_xlsx,
    build_trades_excel,
    candle_freshness,
    get_pip_size,
    summarize_drawdowns,
    summarize_trades_by_direction,
)


def test_candle_freshness_uses_candle_close_time():
    now = datetime(2026, 12, 10, 10, 16, tzinfo=timezone.utc)
    result = candle_freshness("2026-12-10T10:00:00Z", "M15", now=now)
    assert result["status"] == "fresh"


def test_candle_freshness_reports_stale_future_and_missing():
    now = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    assert candle_freshness("2026-12-10T10:00:00Z", "M15", now)["status"] == "stale"
    assert candle_freshness("2026-12-10T12:00:00Z", "M15", now)["status"] == "future_data"
    assert candle_freshness(None, "M15", now)["status"] == "no_data"


def test_get_pip_size_for_common_instruments():
    assert get_pip_size("XAUUSD") == pytest.approx(0.1)
    assert get_pip_size("EURUSD") == pytest.approx(0.0001)
    assert get_pip_size("USDJPY") == pytest.approx(0.01)
    assert get_pip_size("NASDAQ") == pytest.approx(1.0)
    assert get_pip_size("CUSTOM1", point_size=0.005) == pytest.approx(0.05)


def test_summarize_trades_by_direction_counts_and_pips():
    trades = pd.DataFrame([
        # BUY TP: +96.45 / 0.1 = +964.5 pips
        {"direction": "BUY", "entry_price": 4743.35, "exit_price": 4839.80, "exit_reason": "TARGET"},
        # BUY SL: -61.29 / 0.1 = -612.9 pips
        {"direction": "BUY", "entry_price": 4808.84, "exit_price": 4747.55, "exit_reason": "STOP"},
        # BUY SL (same candle): -20.00 / 0.1 = -200.0 pips
        {"direction": "BUY", "entry_price": 4800.00, "exit_price": 4780.00, "exit_reason": "STOP_SAME_CANDLE"},
        # BUY TIME: +10.00 / 0.1 = +100.0 pips
        {"direction": "BUY", "entry_price": 4800.00, "exit_price": 4810.00, "exit_reason": "TIME"},
        # SELL TP: (4794.20 - 4739.09) / 0.1 = +551.1 pips
        {"direction": "SELL", "entry_price": 4794.20, "exit_price": 4739.09, "exit_reason": "TARGET"},
        # SELL SL: (4646.50 - 4711.00) / 0.1 = -645.0 pips
        {"direction": "SELL", "entry_price": 4646.50, "exit_price": 4711.00, "exit_reason": "STOP"},
    ])
    summary = summarize_trades_by_direction(trades, instrument="XAUUSD", point_size=0.01)

    assert summary["pip_size"] == pytest.approx(0.1)

    assert summary["BUY"]["tp_count"] == 1
    assert summary["BUY"]["sl_count"] == 2
    assert summary["BUY"]["time_count"] == 1
    assert summary["BUY"]["total_count"] == 4
    assert summary["BUY"]["tp_pips"] == pytest.approx(964.5)
    assert summary["BUY"]["sl_pips"] == pytest.approx(-812.9)

    assert summary["SELL"]["tp_count"] == 1
    assert summary["SELL"]["sl_count"] == 1
    assert summary["SELL"]["time_count"] == 0
    assert summary["SELL"]["total_count"] == 2
    assert summary["SELL"]["tp_pips"] == pytest.approx(551.1)
    assert summary["SELL"]["sl_pips"] == pytest.approx(-645.0)


def test_summarize_trades_by_direction_empty():
    summary = summarize_trades_by_direction(pd.DataFrame(), instrument="EURUSD")
    assert summary["pip_size"] == pytest.approx(0.0001)
    assert summary["BUY"]["total_count"] == 0
    assert summary["BUY"]["tp_pips"] == 0.0
    assert summary["SELL"]["total_count"] == 0
    assert summary["SELL"]["sl_pips"] == 0.0


def test_build_trades_excel_produces_valid_workbook():
    trades = pd.DataFrame([
        {
            "entry_time": "2026-01-30 20:15:00 UTC",
            "exit_time": "2026-01-30 20:30:00 UTC",
            "direction": "BUY",
            "entry_price": 4743.35,
            "exit_price": 4839.80,
            "net_pnl": 96.45,
            "exit_reason": "TARGET",
        },
        {
            "entry_time": "2026-02-02 11:15:00 UTC",
            "exit_time": "2026-02-02 11:30:00 UTC",
            "direction": "SELL",
            "entry_price": 4646.50,
            "exit_price": 4711.00,
            "net_pnl": -64.50,
            "exit_reason": "STOP",
        },
    ])
    resume = summarize_trades_by_direction(trades, instrument="XAUUSD", point_size=0.01)
    xlsx_bytes = build_trades_excel(
        trades,
        resume,
        instrument="XAUUSD",
        timeframe="M15",
        model_version="phase3-v1",
        strategy_name="Model",
    )

    assert xlsx_bytes[:2] == b"PK"
    xl = pd.ExcelFile(io.BytesIO(xlsx_bytes), engine="openpyxl")
    assert xl.sheet_names == ["Resume", "Transaksi"]

    trades_sheet = xl.parse("Transaksi")
    assert len(trades_sheet) == 2
    assert list(trades_sheet["direction"]) == ["BUY", "SELL"]
    assert "entry_time (UTC)" in trades_sheet.columns
    assert "exit_time (UTC)" in trades_sheet.columns
    assert pd.api.types.is_datetime64_any_dtype(trades_sheet["entry_time (UTC)"])
    assert pd.api.types.is_datetime64_any_dtype(trades_sheet["exit_time (UTC)"])
    assert trades_sheet["entry_time (UTC)"].iloc[0] == pd.Timestamp("2026-01-30 20:15:00")

    resume_sheet = xl.parse("Resume")
    tp_row = resume_sheet[resume_sheet["Kategori"] == "TP (Count)"].iloc[0]
    assert int(tp_row["BUY"]) == 1
    assert int(tp_row["SELL"]) == 0


def test_minimal_xlsx_fallback_is_readable_by_openpyxl():
    df = pd.DataFrame([{"col_a": "BUY", "col_b": 123.45}, {"col_a": "SELL", "col_b": -67.8}])
    xlsx_bytes = _write_minimal_xlsx([("Transaksi", df)])
    assert xlsx_bytes[:2] == b"PK"
    parsed = pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name="Transaksi", engine="openpyxl")
    assert list(parsed["col_a"]) == ["BUY", "SELL"]
    assert parsed["col_b"].iloc[0] == pytest.approx(123.45)
    assert parsed["col_b"].iloc[1] == pytest.approx(-67.8)


def test_summarize_drawdowns_episodes_streaks_and_recovery():
    # Initial equity = 10000
    # Trx 0: +200 -> 10200 (peak 10200)
    # Trx 1: -102 -> 10098 (ep1 start, dd = 1.0%)
    # Trx 2: -102 -> 9996  (ep1 trough, dd = 2.0%)
    # Trx 3: +304 -> 10300 (ep1 recovered, peak 10300, duration = 3 trx)
    # Trx 4: -51.5 -> 10248.5 (ep2 start, dd = 0.5%)
    # Trx 5: +100 -> 10348.5 (ep2 recovered, peak 10348.5, duration = 2 trx)
    # Trx 6: -150 -> 10198.5 (ep3 start, dd ~= 1.4495%, unrecovered)
    trades = pd.DataFrame([
        {"entry_time": "2026-01-01T01:00:00Z", "exit_time": "2026-01-01T02:00:00Z", "net_pnl": 200.0},
        {"entry_time": "2026-01-01T03:00:00Z", "exit_time": "2026-01-01T04:00:00Z", "net_pnl": -102.0},
        {"entry_time": "2026-01-01T05:00:00Z", "exit_time": "2026-01-01T06:00:00Z", "net_pnl": -102.0},
        {"entry_time": "2026-01-01T07:00:00Z", "exit_time": "2026-01-01T08:00:00Z", "net_pnl": 304.0},
        {"entry_time": "2026-01-01T09:00:00Z", "exit_time": "2026-01-01T10:00:00Z", "net_pnl": -51.5},
        {"entry_time": "2026-01-01T11:00:00Z", "exit_time": "2026-01-01T12:00:00Z", "net_pnl": 100.0},
        {"entry_time": "2026-01-01T13:00:00Z", "exit_time": "2026-01-01T14:00:00Z", "net_pnl": -150.0},
    ])
    summary = summarize_drawdowns(trades, initial_equity=10000.0)

    assert summary["episode_count"] == 3
    assert summary["max_drawdown_pct"] == pytest.approx(2.0)
    assert summary["dd_ge_1_pct_count"] == 2
    assert summary["dd_ge_2_pct_count"] == 1
    assert summary["dd_ge_5_pct_count"] == 0
    assert summary["near_max_dd_count"] == 2  # >= 1.0% (half of 2.0%)
    assert summary["max_consecutive_losses"] == 2
    assert summary["max_consecutive_wins"] == 1
    assert summary["max_dd_duration_trades"] == 3
    assert summary["max_dd_recovered"] is True
    assert summary["episodes"][-1]["recovered"] is False


def test_summarize_drawdowns_empty():
    summary = summarize_drawdowns(pd.DataFrame(), initial_equity=10000.0)
    assert summary["episode_count"] == 0
    assert summary["max_drawdown_pct"] == 0.0
    assert summary["max_consecutive_losses"] == 0
    assert summary["max_dd_episode"] is None



