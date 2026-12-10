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
) -> pd.DataFrame:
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
    atr = out[atr_column].astype(float)

    for i in range(len(out)):
        if pd.isna(atr.iloc[i]) or atr.iloc[i] <= 0:
            continue

        entry = float(close.iloc[i])
        upper = entry + target_atr_multiple * float(atr.iloc[i])
        lower = entry - stop_atr_multiple * float(atr.iloc[i])
        end = min(i + time_horizon + 1, len(out))

        for j in range(i + 1, end):
            future_high = float(out["high"].iloc[j])
            future_low = float(out["low"].iloc[j])
            upper_hit = future_high >= upper
            lower_hit = future_low <= lower

            if upper_hit and lower_hit:
                labels[i] = LABEL_FLAT
                barrier_hits[i] = "SAME_CANDLE_CONSERVATIVE"
                break
            if upper_hit:
                labels[i] = LABEL_BUY
                barrier_hits[i] = "UPPER"
                break
            if lower_hit:
                labels[i] = LABEL_SELL
                barrier_hits[i] = "LOWER"
                break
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
