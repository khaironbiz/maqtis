def validate_candles(df):
    required = ["candle_time","open","high","low","close"]
    missing = set(required) - set(df.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    out = df.dropna(subset=required).copy().sort_values("candle_time").drop_duplicates("candle_time",keep="last")
    valid = ((out.high >= out.low) & (out.high >= out[["open","close"]].max(axis=1)) &
             (out.low <= out[["open","close"]].min(axis=1)) &
             (out[["open","high","low","close"]] > 0).all(axis=1))
    return out.loc[valid].reset_index(drop=True)
