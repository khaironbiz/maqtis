import math
import numpy as np
import pandas as pd


SESSION_FILTERED_TIMEFRAMES = ("M15", "M30")
FX_SESSION_FILTERED_TIMEFRAMES = ("M15", "M30", "H1", "H4")
DEFAULT_INTRADAY_SESSION_HOURS = (7, 19)  # 07:00 - 18:59 UTC (London + New York)
DEFAULT_RANGING_SESSION_HOURS = (19, 7)  # 19:00 - 06:59 UTC (Post-NY + Asia)


def is_fx_pair(instrument: str | None) -> bool:
    code = (instrument or "").strip().upper()
    if len(code) != 6 or not code.isalpha():
        return False
    return not code.startswith(("XAU", "XAG", "XPT", "XPD"))


def default_session_hours(
    timeframe: str | None,
    strategy_mode: str = "trend",
    instrument: str | None = None,
) -> tuple[int | None, int | None]:
    tf = (timeframe or "").strip().upper()
    mode = (strategy_mode or "trend").strip().lower()
    is_ranging = mode in ("ranging", "sideway", "sideways", "range", "mean_reversion", "mean-reversion")
    if tf in SESSION_FILTERED_TIMEFRAMES:
        if is_ranging:
            return DEFAULT_RANGING_SESSION_HOURS
        return DEFAULT_INTRADAY_SESSION_HOURS
    if is_fx_pair(instrument) and tf in FX_SESSION_FILTERED_TIMEFRAMES:
        # Major FX pairs (e.g. GBPUSD) perform better during liquid London+NY hours on H1/H4.
        return DEFAULT_INTRADAY_SESSION_HOURS
    return (None, None)


def is_in_session(
    timestamp,
    session_start_hour: int | None,
    session_end_hour: int | None,
) -> bool:
    if session_start_hour is None or session_end_hour is None:
        return True
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    hour = int(ts.hour)
    start = int(session_start_hour) % 24
    end = int(session_end_hour) % 24
    if start == end:
        return True
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def filter_frame_by_session(
    df: pd.DataFrame,
    session_start_hour: int | None,
    session_end_hour: int | None,
    *,
    time_column: str = "candle_time",
) -> pd.DataFrame:
    if df.empty or session_start_hour is None or session_end_hour is None or time_column not in df.columns:
        return df
    mask = df[time_column].map(lambda ts: is_in_session(ts, session_start_hour, session_end_hour))
    return df[mask].copy()


def calculate_metrics(trades: list[dict], initial_equity: float, candles: int) -> dict:
    if not trades:
        return {
            "trade_count": 0,
            "net_pnl": 0.0,
            "return_pct": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "turnover": 0,
            "exposure_pct": 0.0,
            "total_cost": 0.0,
            "wins": 0,
            "losses": 0,
            "avg_holding_bars": 0.0,
            "avg_holding_bars_win": 0.0,
            "avg_holding_bars_loss": 0.0,
        }

    trade_frame = pd.DataFrame(trades)
    net = trade_frame["net_pnl"].astype(float)
    equity = initial_equity + net.cumsum()
    peak = equity.cummax()
    drawdown = (equity - peak) / peak.replace(0, np.nan)
    max_drawdown = float((-drawdown.min()) * 100) if len(drawdown) else 0.0
    wins = net[net > 0]
    losses = net[net < 0]
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())

    returns = net / initial_equity
    sharpe = 0.0
    sortino = 0.0
    if len(returns) > 1:
        sharpe = float(returns.mean() / returns.std(ddof=1) * math.sqrt(len(returns)))
        downside = returns[returns < 0]
        downside_std = downside.std(ddof=1) if len(downside) > 1 else 0.0
        if downside_std > 0:
            sortino = float(returns.mean() / downside_std * math.sqrt(len(returns)))

    exposure_bars = sum(int(trade["holding_bars"]) for trade in trades)
    holding_bars = trade_frame["holding_bars"].astype(float)
    win_bars = holding_bars[net > 0]
    loss_bars = holding_bars[net < 0]
    return {
        "trade_count": int(len(trades)),
        "net_pnl": float(net.sum()),
        "return_pct": float(net.sum() / initial_equity * 100),
        "win_rate": float(len(wins) / len(trades) * 100),
        "profit_factor": float(gross_profit / gross_loss) if gross_loss > 0 else 0.0,
        "expectancy": float(net.mean()),
        "max_drawdown_pct": max_drawdown,
        "sharpe": sharpe,
        "sortino": sortino,
        "turnover": int(len(trades)),
        "exposure_pct": float(exposure_bars / candles * 100) if candles else 0.0,
        "total_cost": float(trade_frame["cost"].sum()),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "avg_holding_bars": float(holding_bars.mean()) if len(holding_bars) else 0.0,
        "avg_holding_bars_win": float(win_bars.mean()) if len(win_bars) else 0.0,
        "avg_holding_bars_loss": float(loss_bars.mean()) if len(loss_bars) else 0.0,
    }


def run_backtest(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    *,
    initial_equity: float = 10000.0,
    contract_size: float = 100.0,
    commission_per_contract: float = 0.0,
    swap_per_contract_per_day: float = 0.0,
    slippage_points: float = 0.0,
    point_value: float = 1.0,
    spread_points: float = 0.0,
    point_size: float = 0.01,
    volume: float = 0.01,
    time_horizon: int = 16,
    target_atr_multiple: float = 2.0,
    stop_atr_multiple: float = 1.0,
    session_start_hour: int | None = None,
    session_end_hour: int | None = None,
    max_cost_to_stop_ratio: float | None = None,
) -> dict:
    if df.empty:
        return {"metrics": calculate_metrics([], initial_equity, 0), "trades": []}

    candles = df.copy().sort_values("candle_time").reset_index(drop=True)
    signal_map = {}
    for row in signals.to_dict(orient="records"):
        timestamp = pd.Timestamp(row["candle_time"])
        signal_map[timestamp] = str(row.get("direction", row.get("predicted_label", "FLAT")))

    trades = []
    equity = float(initial_equity)
    i = 0
    while i < len(candles):
        timestamp = pd.Timestamp(candles.iloc[i]["candle_time"])
        direction = signal_map.get(timestamp, "FLAT")
        if direction not in ("BUY", "SELL") or i + 1 >= len(candles):
            i += 1
            continue
        if not is_in_session(timestamp, session_start_hour, session_end_hour):
            i += 1
            continue

        entry_row = candles.iloc[i + 1]
        atr = float(candles.iloc[i]["atr_14"]) if "atr_14" in candles else float("nan")
        if not math.isfinite(atr) or atr <= 0:
            i += 1
            continue

        spread_cost = spread_points * point_size
        slippage_cost = slippage_points * point_size
        if max_cost_to_stop_ratio is not None and float(max_cost_to_stop_ratio) > 0:
            stop_distance = stop_atr_multiple * atr
            friction_price = abs(spread_cost + slippage_cost)
            if stop_distance <= 0 or (friction_price / stop_distance) > float(max_cost_to_stop_ratio):
                i += 1
                continue
        # Enter at the open of candle i+1 (the first price available after candle i closes)
        base_entry = float(entry_row["open"])
        if direction == "BUY":
            entry_price = base_entry + spread_cost / 2 + slippage_cost
            stop = entry_price - stop_atr_multiple * atr
            target = entry_price + target_atr_multiple * atr
        else:
            entry_price = base_entry - spread_cost / 2 - slippage_cost
            stop = entry_price + stop_atr_multiple * atr
            target = entry_price - target_atr_multiple * atr

        exit_price = None
        exit_reason = "TIME"
        holding_bars = 0
        end = min(i + 1 + time_horizon + 1, len(candles))
        for j in range(i + 1, end):
            row = candles.iloc[j]
            high = float(row["high"])
            low = float(row["low"])
            if direction == "BUY":
                stop_hit = low <= stop
                target_hit = high >= target
                if stop_hit:
                    exit_price = stop
                    exit_reason = "STOP_SAME_CANDLE" if target_hit else "STOP"
                    holding_bars = j - i
                    break
                if target_hit:
                    exit_price = target
                    exit_reason = "TARGET"
                    holding_bars = j - i
                    break
            else:
                stop_hit = high >= stop
                target_hit = low <= target
                if stop_hit:
                    exit_price = stop
                    exit_reason = "STOP_SAME_CANDLE" if target_hit else "STOP"
                    holding_bars = j - i
                    break
                if target_hit:
                    exit_price = target
                    exit_reason = "TARGET"
                    holding_bars = j - i
                    break
        else:
            exit_row = candles.iloc[min(end - 1, len(candles) - 1)]
            exit_price = float(exit_row["close"])
            holding_bars = max(0, min(end - 1, len(candles) - 1) - i)

        if exit_price is None:
            i += 1
            continue

        price_diff = exit_price - entry_price if direction == "BUY" else entry_price - exit_price
        gross_pnl = price_diff * contract_size * volume * point_value
        commission = 2 * commission_per_contract * volume * contract_size
        swap = swap_per_contract_per_day * volume * contract_size * (holding_bars / 96)
        net_pnl = gross_pnl - commission - swap
        cost = commission + swap + abs(spread_cost + slippage_cost) * contract_size * volume * point_value
        equity += net_pnl

        trades.append({
            "entry_time": entry_row["candle_time"].isoformat(),
            "exit_time": candles.iloc[min(i + holding_bars, len(candles) - 1)]["candle_time"].isoformat(),
            "direction": direction,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "commission": commission,
            "swap": swap,
            "cost": cost,
            "holding_bars": holding_bars,
            "exit_reason": exit_reason,
        })
        i += max(holding_bars, 1)

    return {
        "metrics": calculate_metrics(trades, initial_equity, len(candles)),
        "trades": trades,
        "ending_equity": equity,
    }
