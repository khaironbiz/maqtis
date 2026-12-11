import pandas as pd

LABEL_BUY = "BUY"
LABEL_SELL = "SELL"
LABEL_FLAT = "FLAT"


def add_triple_barrier_labels(
    df: pd.DataFrame,
    *,
    target_atr_multiple: float = 2.0,
    stop_atr_multiple: float = 1.0,
    time_horizon: int = 16,
    atr_column: str = "atr_14",
    entry_cost_price: float = 0.0,
) -> pd.DataFrame:
    """Symmetric triple-barrier labeling aligned with backtest TP/SL & friction rules.

    - BUY: a long trade (entry + cost, TP = +target*ATR, SL = -stop*ATR) hits TP before SL within time_horizon.
    - SELL: a short trade (entry - cost, TP = -target*ATR, SL = +stop*ATR) hits TP before SL within time_horizon.
    - FLAT: neither succeeds, or both long and short hit targets/stops conservatively on the same candle.
    """
    if df.empty:
        return df.assign(label=pd.Series(dtype="object"), barrier_hit=pd.Series(dtype="object"))

    required = {"candle_time", "open", "high", "low", "close", atr_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    out = df.copy().sort_values("candle_time").reset_index(drop=True)
    labels = [pd.NA] * len(out)
    barrier_hits = [pd.NA] * len(out)

    close = out["close"].astype(float)
    highs = out["high"].astype(float)
    lows = out["low"].astype(float)
    atr = out[atr_column].astype(float)

    for i in range(len(out)):
        atr_val = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else float("nan")
        if pd.isna(atr_val) or atr_val <= 0:
            continue

        entry = float(close.iloc[i])
        cost = max(0.0, float(entry_cost_price or 0.0))
        long_entry = entry + cost
        short_entry = entry - cost
        long_tp = long_entry + target_atr_multiple * atr_val
        long_sl = long_entry - stop_atr_multiple * atr_val
        short_tp = short_entry - target_atr_multiple * atr_val
        short_sl = short_entry + stop_atr_multiple * atr_val

        end = min(i + time_horizon + 1, len(out))
        long_outcome = None   # "WIN", "LOSS", "SAME_CANDLE"
        short_outcome = None  # "WIN", "LOSS", "SAME_CANDLE"
        long_bar = end
        short_bar = end

        for j in range(i + 1, end):
            h = float(highs.iloc[j])
            l = float(lows.iloc[j])

            if long_outcome is None:
                l_tp = h >= long_tp
                l_sl = l <= long_sl
                if l_tp and l_sl:
                    long_outcome = "SAME_CANDLE"
                    long_bar = j
                elif l_sl:
                    long_outcome = "LOSS"
                    long_bar = j
                elif l_tp:
                    long_outcome = "WIN"
                    long_bar = j

            if short_outcome is None:
                s_tp = l <= short_tp
                s_sl = h >= short_sl
                if s_tp and s_sl:
                    short_outcome = "SAME_CANDLE"
                    short_bar = j
                elif s_sl:
                    short_outcome = "LOSS"
                    short_bar = j
                elif s_tp:
                    short_outcome = "WIN"
                    short_bar = j

            if long_outcome is not None and short_outcome is not None:
                break

        if long_outcome == "WIN" and short_outcome != "WIN":
            labels[i] = LABEL_BUY
            barrier_hits[i] = "UPPER"
        elif short_outcome == "WIN" and long_outcome != "WIN":
            labels[i] = LABEL_SELL
            barrier_hits[i] = "LOWER"
        elif long_outcome == "WIN" and short_outcome == "WIN":
            if long_bar < short_bar:
                labels[i] = LABEL_BUY
                barrier_hits[i] = "UPPER"
            elif short_bar < long_bar:
                labels[i] = LABEL_SELL
                barrier_hits[i] = "LOWER"
            else:
                labels[i] = LABEL_FLAT
                barrier_hits[i] = "SAME_CANDLE_CONSERVATIVE"
        elif long_outcome == "SAME_CANDLE" or short_outcome == "SAME_CANDLE":
            labels[i] = LABEL_FLAT
            barrier_hits[i] = "SAME_CANDLE_CONSERVATIVE"
        else:
            labels[i] = LABEL_FLAT
            barrier_hits[i] = "TIME"

    out["label"] = labels
    out["barrier_hit"] = barrier_hits
    return out


def chronological_split(
    df: pd.DataFrame,
    *,
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
    embargo_rows: int = 16,
) -> dict[str, pd.DataFrame]:
    if df.empty:
        raise ValueError("Cannot split an empty dataframe")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Invalid split fractions")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave a test split")

    out = df.copy().sort_values("candle_time").reset_index(drop=True)
    train_end = int(len(out) * train_fraction)
    validation_end = int(len(out) * (train_fraction + validation_fraction))

    train = out.iloc[: max(0, train_end - embargo_rows)].copy()
    validation = out.iloc[train_end + embargo_rows : validation_end].copy()
    test = out.iloc[validation_end + embargo_rows :].copy()

    return {"train": train, "validation": validation, "test": test}
