"""Hybrid Sideway / Ranging regime detection and mean-reversion helpers."""

import numpy as np
import pandas as pd

from src.features.indicators import add_basic_features


VALID_STRATEGY_MODES = ("trend", "ranging")
DEFAULT_RANGING_ADX_MAX = 25.0
DEFAULT_RANGING_MAX_EMA_SPREAD_ATR = 1.5
DEFAULT_RANGING_RR_RATIOS = ("1:1", "1.2:1", "1.5:1", "2:1")

RANGING_EXTRA_FEATURE_COLUMNS = [
    "bb_pct_b",
    "bb_width_pct",
    "zscore_20",
    "stoch_k_14",
    "range_pos_20",
    "ema_slope_abs",
]

RANGING_FEATURE_COLUMNS = [
    "atr_pct",
    "atr_percentile_100",
    "rsi_14",
    "close_vs_ema20_atr",
    "close_vs_ema50_atr",
    "ema_spread_atr",
    "ema_slope_20",
    "ema_slope_abs",
    "candle_body_ratio",
    "range_compression",
    "bb_pct_b",
    "bb_width_pct",
    "zscore_20",
    "stoch_k_14",
    "range_pos_20",
    "macd_atr",
    "macd_hist_atr",
    "adx_14",
    "return_1",
    "return_4",
    "hour_sin",
    "hour_cos",
]


def normalize_strategy_mode(mode: str | None) -> str:
    normalized = (mode or "trend").strip().lower()
    if normalized in ("sideway", "sideways", "range", "mean_reversion", "mean-reversion"):
        return "ranging"
    if normalized not in VALID_STRATEGY_MODES:
        raise ValueError(f"Unsupported strategy_mode: {mode!r}. Choose from {VALID_STRATEGY_MODES}")
    return normalized


def ensure_ranging_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute missing ranging/mean-reversion columns from OHLC when not yet stored in DB."""
    if df is None or df.empty:
        return df
    needed = set(RANGING_EXTRA_FEATURE_COLUMNS) | {"adx_14", "ema_spread_atr", "rsi_14"}
    if needed.issubset(df.columns):
        return df
    ohlc_cols = {"open", "high", "low", "close", "candle_time"}
    if not ohlc_cols.issubset(df.columns):
        return df
    enriched = add_basic_features(df)
    out = df.copy()
    for col in needed:
        if col not in out.columns and col in enriched.columns:
            out[col] = enriched[col].reindex(out.index)
    return out


def is_ranging_regime(
    df: pd.DataFrame,
    *,
    adx_max: float = DEFAULT_RANGING_ADX_MAX,
    max_ema_spread_atr: float = DEFAULT_RANGING_MAX_EMA_SPREAD_ATR,
) -> pd.Series:
    """Return boolean mask of candles considered to be in a sideway/ranging regime.

    A candle is marked as ranging when:
    - ADX(14) <= adx_max (weak trend strength), and
    - |ema_spread_atr| <= max_ema_spread_atr (EMA20 & EMA50 are not strongly diverged).
    """
    if df is None or df.empty:
        return pd.Series(dtype=bool)

    work = ensure_ranging_features(df)
    mask = pd.Series(True, index=work.index, dtype=bool)

    if "adx_14" in work.columns:
        adx = pd.to_numeric(work["adx_14"], errors="coerce")
        mask &= adx.notna() & (adx <= float(adx_max))

    if "ema_spread_atr" in work.columns:
        spread = pd.to_numeric(work["ema_spread_atr"], errors="coerce").abs()
        mask &= spread.notna() & (spread <= float(max_ema_spread_atr))

    return mask


def apply_ranging_regime_filter(
    signals: pd.Series,
    df: pd.DataFrame,
    *,
    adx_max: float = DEFAULT_RANGING_ADX_MAX,
    max_ema_spread_atr: float = DEFAULT_RANGING_MAX_EMA_SPREAD_ATR,
) -> pd.Series:
    """Force predictions outside the ranging regime to FLAT."""
    if signals is None or len(signals) == 0:
        return signals
    regime_mask = is_ranging_regime(
        df,
        adx_max=adx_max,
        max_ema_spread_atr=max_ema_spread_atr,
    )
    aligned_mask = regime_mask.reindex(signals.index, fill_value=False)
    return signals.where(aligned_mask, "FLAT")


def ranging_rule_baseline(
    df: pd.DataFrame,
    *,
    adx_max: float = DEFAULT_RANGING_ADX_MAX,
    max_ema_spread_atr: float = DEFAULT_RANGING_MAX_EMA_SPREAD_ATR,
    bb_low_threshold: float = 0.15,
    bb_high_threshold: float = 0.85,
    rsi_low_threshold: float = 35.0,
    rsi_high_threshold: float = 65.0,
) -> pd.DataFrame:
    """Simple mean-reversion benchmark active only during sideway/ranging regime."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["candle_time", "direction"])

    work = ensure_ranging_features(df)
    regime_mask = is_ranging_regime(
        work,
        adx_max=adx_max,
        max_ema_spread_atr=max_ema_spread_atr,
    )
    bb_pct_b = pd.to_numeric(work.get("bb_pct_b", np.nan), errors="coerce")
    rsi_14 = pd.to_numeric(work.get("rsi_14", np.nan), errors="coerce")

    buy_cond = regime_mask & ((bb_pct_b <= bb_low_threshold) | (rsi_14 <= rsi_low_threshold))
    sell_cond = regime_mask & ((bb_pct_b >= bb_high_threshold) | (rsi_14 >= rsi_high_threshold))

    directions = np.where(buy_cond & ~sell_cond, "BUY", np.where(sell_cond & ~buy_cond, "SELL", "FLAT"))
    return pd.DataFrame({
        "candle_time": work["candle_time"],
        "direction": directions,
    })
