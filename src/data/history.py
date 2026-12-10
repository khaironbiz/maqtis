import argparse
from datetime import datetime, timedelta, timezone
from typing import Callable

import pandas as pd
from loguru import logger

from src.config import settings
from src.data.mt5_client import MT5Client
from src.data.validation import validate_candles
from src.db import upsert_candles


TIMEFRAME_SECONDS = {
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
}


def iter_date_ranges(start: datetime, end: datetime, chunk_days: int):
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("History range timestamps must be timezone-aware")
    if start >= end:
        raise ValueError("History range start must precede end")
    if chunk_days < 1:
        raise ValueError("Chunk size must be at least one day")

    current = start.astimezone(timezone.utc)
    final = end.astimezone(timezone.utc)
    while current < final:
        next_range = min(current + timedelta(days=chunk_days), final)
        yield current, next_range - timedelta(seconds=1)
        current = next_range


def terminal_utc_time(tick) -> datetime:
    time_msc = int(getattr(tick, "time_msc", 0) or 0)
    if time_msc > 0:
        return datetime.fromtimestamp(time_msc / 1000, tz=timezone.utc)
    tick_time = float(getattr(tick, "time", 0) or 0)
    if tick_time <= 0:
        raise RuntimeError("MT5 tick has no valid timestamp")
    return datetime.fromtimestamp(tick_time, tz=timezone.utc)


def keep_completed_candles(df: pd.DataFrame, timeframe: str, as_of: datetime) -> pd.DataFrame:
    if timeframe not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    if df.empty:
        return df.copy()
    if as_of.tzinfo is None:
        raise ValueError("Completion cutoff must be timezone-aware")
    out = df.copy()
    out["candle_time"] = pd.to_datetime(out["candle_time"], utc=True)
    close_times = out["candle_time"] + pd.to_timedelta(
        TIMEFRAME_SECONDS[timeframe],
        unit="s",
    )
    cutoff = pd.Timestamp(as_of).tz_convert("UTC")
    return out.loc[close_times <= cutoff].reset_index(drop=True)


def download_history(
    *,
    symbol: str,
    instrument: str,
    timeframes: list[str],
    years: int = 5,
    chunk_days: int = 14,
    client_factory: Callable = MT5Client,
    persist: Callable = upsert_candles,
) -> dict:
    if years < 1:
        raise ValueError("Years must be at least one")
    invalid = sorted(set(timeframes) - set(TIMEFRAME_SECONDS))
    if invalid:
        raise ValueError(f"Unsupported timeframe(s): {invalid}")
    if not timeframes:
        raise ValueError("At least one timeframe is required")

    reports = {}
    with client_factory() as client:
        tick = client.tick(symbol)
        end = terminal_utc_time(tick)
        start = (pd.Timestamp(end) - pd.DateOffset(years=years)).to_pydatetime()

        for timeframe in dict.fromkeys(timeframes):
            chunks = []
            empty_chunks = 0
            range_count = 0
            for date_from, date_to in iter_date_ranges(start, end, chunk_days):
                range_count += 1
                chunk = client.fetch_rates_range(
                    symbol,
                    timeframe,
                    date_from,
                    date_to,
                )
                if chunk.empty:
                    empty_chunks += 1
                else:
                    chunks.append(chunk)

            if chunks:
                raw = pd.concat(chunks, ignore_index=True)
                raw = raw.sort_values("candle_time").drop_duplicates(
                    "candle_time",
                    keep="last",
                )
                completed = keep_completed_candles(raw, timeframe, end)
                clean = validate_candles(completed)
            else:
                clean = pd.DataFrame(columns=[
                    "candle_time", "open", "high", "low", "close",
                    "tick_volume", "real_volume", "spread_points",
                ])

            if clean.empty:
                raise RuntimeError(
                    f"No completed history returned for {symbol} {timeframe}; "
                    "check broker history and MT5 Max bars in chart."
                )

            stored = persist(clean, instrument, timeframe)
            actual_start = clean["candle_time"].min()
            start_shortfall_days = max(
                0.0,
                (actual_start - pd.Timestamp(start)).total_seconds() / 86400,
            )
            start_coverage_complete = start_shortfall_days <= 7
            reports[timeframe] = {
                "chunks_requested": range_count,
                "empty_chunks": empty_chunks,
                "row_count": len(clean),
                "stored_rows": stored,
                "start": actual_start.isoformat(),
                "end": clean["candle_time"].max().isoformat(),
                "start_shortfall_days": round(start_shortfall_days, 1),
                "start_coverage_complete": start_coverage_complete,
            }
            if not start_coverage_complete:
                logger.warning(
                    "{} {} history begins {} days after requested start. "
                    "Check MT5 Max bars in chart and rerun this idempotent download.",
                    symbol,
                    timeframe,
                    reports[timeframe]["start_shortfall_days"],
                )
            logger.info(
                "{} {}: stored {} completed candles from {} to {} "
                "using {} chunks ({} empty market/history chunks)",
                symbol,
                timeframe,
                stored,
                reports[timeframe]["start"],
                reports[timeframe]["end"],
                range_count,
                empty_chunks,
            )

    return {
        "symbol": symbol,
        "instrument": instrument,
        "requested_years": years,
        "range_start": start.isoformat(),
        "range_end": end.isoformat(),
        "timeframes": reports,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Download chunked historical MT5 candles into PostgreSQL"
    )
    parser.add_argument("--symbol", default=settings.mt5_symbol)
    parser.add_argument("--instrument", default="XAUUSD")
    parser.add_argument(
        "--timeframes",
        nargs="+",
        default=["M15", "H1", "H4", "D1"],
    )
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--chunk-days", type=int, default=14)
    args = parser.parse_args()

    report = download_history(
        symbol=args.symbol,
        instrument=args.instrument,
        timeframes=args.timeframes,
        years=args.years,
        chunk_days=args.chunk_days,
    )
    print(pd.Series(report["timeframes"]).to_json(indent=2))


if __name__ == "__main__":
    main()
