import numpy as np
import pandas as pd


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_values("candle_time")
    prev = out.close.shift(1)
    tr = pd.concat(
        [out.high - out.low, (out.high - prev).abs(), (out.low - prev).abs()],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.rolling(14).mean()
    delta = out.close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    out["rsi_14"] = 100 - 100 / (1 + rs)
    out["ema_20"] = out.close.ewm(span=20, adjust=False).mean()
    out["ema_50"] = out.close.ewm(span=50, adjust=False).mean()
    out["ema_slope_20"] = out.ema_20.pct_change(5)
    candle_range = (out.high - out.low).replace(0, float("nan"))
    out["candle_body_ratio"] = (out.close - out.open).abs() / candle_range
    out["atr_percentile_100"] = out["atr_14"].rolling(100).apply(
        lambda values: float(pd.Series(values).rank(pct=True).iloc[-1]) if len(values) else float("nan"),
        raw=False,
    )
    range_20 = tr.rolling(20).mean()
    out["range_compression"] = range_20 / range_20.rolling(100).median()

    previous_high = out.high.shift(1).rolling(20).max()
    previous_low = out.low.shift(1).rolling(20).min()
    out["breakout_distance_up"] = (out.close - previous_high) / previous_high.replace(0, np.nan)
    out["breakout_distance_down"] = (previous_low - out.close) / previous_low.replace(0, np.nan)

    ema12 = out.close.ewm(span=12, adjust=False).mean()
    ema26 = out.close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_histogram"] = out["macd"] - out["macd_signal"]

    up_move = out.high.diff()
    down_move = -out.low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    alpha = 1 / 14
    atr_wilder = tr.ewm(alpha=alpha, adjust=False, min_periods=14).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=alpha, adjust=False, min_periods=14).mean() / atr_wilder)
    minus_di = 100 * (minus_dm.ewm(alpha=alpha, adjust=False, min_periods=14).mean() / atr_wilder)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    out["adx_14"] = dx.ewm(alpha=alpha, adjust=False, min_periods=14).mean()

    # Scale-invariant / stationary features (robust across major price regime shifts)
    safe_atr = out["atr_14"].replace(0, np.nan)
    safe_close = out["close"].replace(0, np.nan)
    out["atr_pct"] = out["atr_14"] / safe_close
    out["close_vs_ema20_atr"] = (out["close"] - out["ema_20"]) / safe_atr
    out["close_vs_ema50_atr"] = (out["close"] - out["ema_50"]) / safe_atr
    out["ema_spread_atr"] = (out["ema_20"] - out["ema_50"]) / safe_atr
    out["macd_atr"] = out["macd"] / safe_atr
    out["macd_hist_atr"] = out["macd_histogram"] / safe_atr
    out["return_1"] = out["close"].pct_change(1)
    out["return_4"] = out["close"].pct_change(4)
    out["return_16"] = out["close"].pct_change(16)

    # Sideway / ranging & mean-reversion stationary features
    sma_20 = out["close"].rolling(20).mean()
    std_20 = out["close"].rolling(20).std(ddof=0)
    bb_upper = sma_20 + 2.0 * std_20
    bb_lower = sma_20 - 2.0 * std_20
    bb_band = (bb_upper - bb_lower).replace(0, np.nan)
    out["bb_pct_b"] = (out["close"] - bb_lower) / bb_band
    out["bb_width_pct"] = (bb_upper - bb_lower) / sma_20.replace(0, np.nan)
    out["zscore_20"] = (out["close"] - sma_20) / std_20.replace(0, np.nan)

    low_14 = out["low"].rolling(14).min()
    high_14 = out["high"].rolling(14).max()
    out["stoch_k_14"] = (out["close"] - low_14) / (high_14 - low_14).replace(0, np.nan) * 100.0

    prev_range_20 = (previous_high - previous_low).replace(0, np.nan)
    out["range_pos_20"] = (out["close"] - previous_low) / prev_range_20
    out["ema_slope_abs"] = out["ema_slope_20"].abs()

    if "candle_time" in out.columns:
        ts = pd.to_datetime(out["candle_time"], utc=True, errors="coerce")
        hour = ts.dt.hour + ts.dt.minute / 60.0
        out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    if "spread_points" in out:
        out["spread_points"] = pd.to_numeric(out["spread_points"], errors="coerce")
    return out
