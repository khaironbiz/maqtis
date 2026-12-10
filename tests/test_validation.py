import pandas as pd
from src.data.validation import validate_candles

def test_deduplicates_and_removes_invalid_rows():
    df = pd.DataFrame([
      {"candle_time":"2025-01-01T00:00:00Z","open":10,"high":12,"low":9,"close":11},
      {"candle_time":"2025-01-01T00:00:00Z","open":10,"high":12,"low":9,"close":11},
      {"candle_time":"2025-01-01T00:15:00Z","open":10,"high":8,"low":9,"close":11}])
    out = validate_candles(df)
    assert len(out) == 1
    assert out.iloc[0].close == 11
