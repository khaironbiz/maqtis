import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.db import load_candles, upsert_features
from src.features.indicators import add_basic_features


FEATURE_SET_VERSION = "v1-basic-multitf"

TIMEFRAME_SECONDS = {
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
}


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return add_basic_features(df)


def align_completed_candles(
    base_df: pd.DataFrame,
    higher_tf_df: pd.DataFrame,
    timeframe: str,
) -> pd.DataFrame:
    if base_df.empty or higher_tf_df.empty:
        return base_df
    base = base_df.copy().sort_values("candle_time")
    higher = higher_tf_df.copy().sort_values("candle_time")
    if timeframe not in TIMEFRAME_SECONDS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    higher["availability_time"] = higher["candle_time"] + pd.to_timedelta(
        TIMEFRAME_SECONDS[timeframe], unit="s"
    )
    higher = higher.drop(columns=["candle_time"])
    rename = {
        column: f"{timeframe}_{column}"
        for column in higher.columns
        if column != "availability_time"
    }
    higher = higher.rename(columns=rename)
    alignment = pd.merge_asof(
        base,
        higher,
        left_on="candle_time",
        right_on="availability_time",
        direction="backward",
        allow_exact_matches=True,
    )
    alignment = alignment.drop(columns=["availability_time"], errors="ignore")
    return alignment


def compute_quality_report(df: pd.DataFrame, timeframe: str) -> dict:
    if df.empty:
        return {
            "timeframe": timeframe,
            "row_count": 0,
            "duplicate_count": 0,
            "invalid_ohlc_count": 0,
            "missing_required_count": 0,
            "gap_count": 0,
            "start": None,
            "end": None,
        }
    out = df.copy()
    required = ["candle_time", "open", "high", "low", "close"]
    missing_required = int(out[required].isna().any(axis=1).sum())
    duplicates = int(out["candle_time"].duplicated().sum())
    valid = (
        (out["high"] >= out["low"])
        & (out["high"] >= out[["open", "close"]].max(axis=1))
        & (out["low"] <= out[["open", "close"]].min(axis=1))
        & (out[["open", "high", "low", "close"]] > 0).all(axis=1)
    )
    times = pd.Series(out["candle_time"].drop_duplicates().sort_values())
    diffs = times.diff().dropna()
    cadence_seconds = TIMEFRAME_SECONDS.get(timeframe)
    cadence = (
        pd.Timedelta(timedelta(seconds=int(cadence_seconds)))
        if cadence_seconds is not None
        else pd.Timedelta(timedelta(0))
    )
    gap_count = int((diffs > cadence).sum()) if not cadence.value == 0 else 0
    return {
        "timeframe": timeframe,
        "row_count": int(len(out)),
        "duplicate_count": duplicates,
        "invalid_ohlc_count": int((~valid).sum()),
        "missing_required_count": missing_required,
        "gap_count": gap_count,
        "start": out["candle_time"].min().isoformat(),
        "end": out["candle_time"].max().isoformat(),
    }


def _align_higher_timeframes(
    base_timeframe: str,
    frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    base = frames.get(base_timeframe)
    if base is None:
        raise ValueError(f"Base timeframe {base_timeframe} is not available")
    base_seconds = TIMEFRAME_SECONDS.get(base_timeframe)
    if base_seconds is None:
        raise ValueError(f"Unsupported timeframe: {base_timeframe}")

    aligned = base
    for timeframe, frame in frames.items():
        if timeframe == base_timeframe or frame.empty:
            continue
        tf_seconds = TIMEFRAME_SECONDS.get(timeframe)
        if tf_seconds is not None and tf_seconds > base_seconds:
            aligned = align_completed_candles(aligned, frame, timeframe)
    return aligned


def _load_and_build_frames(
    instrument_code: str,
    timeframes: Iterable[str],
) -> tuple[dict[str, pd.DataFrame], dict]:
    frames = {}
    reports = {}
    for timeframe in timeframes:
        raw = load_candles(instrument_code, timeframe)
        reports[timeframe] = compute_quality_report(raw, timeframe)
        if not raw.empty:
            raw = raw.dropna(subset=["candle_time", "open", "high", "low", "close"])
            raw = raw.sort_values("candle_time").drop_duplicates("candle_time", keep="last")
        frames[timeframe] = build_feature_frame(raw)
    return frames, reports


def build_multitimeframe_features(
    instrument_code: str,
    base_timeframe: str,
    timeframes: Iterable[str],
) -> tuple[pd.DataFrame, dict]:
    frames, reports = _load_and_build_frames(instrument_code, timeframes)
    aligned = _align_higher_timeframes(base_timeframe, frames)
    return aligned, reports


def run_phase2(
    instrument_code: str,
    base_timeframe: str,
    timeframes: Iterable[str],
    feature_set_version: str,
    store: bool,
) -> dict:
    timeframes = list(dict.fromkeys(timeframes))
    frames, reports = _load_and_build_frames(instrument_code, timeframes)
    aligned = _align_higher_timeframes(base_timeframe, frames)
    stored = 0
    if store:
        stored = upsert_features(
            aligned, instrument_code, base_timeframe, feature_set_version
        )
        for timeframe in timeframes:
            if timeframe == base_timeframe:
                continue
            own = frames.get(timeframe)
            if own is not None and not own.empty:
                tf_aligned = _align_higher_timeframes(timeframe, frames)
                stored += upsert_features(
                    tf_aligned, instrument_code, timeframe, feature_set_version
                )

    return {
        "instrument": instrument_code,
        "base_timeframe": base_timeframe,
        "feature_set_version": feature_set_version,
        "stored_feature_rows": stored,
        "quality": reports,
    }


def main():
    parser = argparse.ArgumentParser(description="MAQTIS Phase 2 feature pipeline")
    parser.add_argument("--instrument", default="XAUUSD")
    parser.add_argument("--base-timeframe", default="M15")
    parser.add_argument(
        "--timeframes",
        nargs="+",
        default=["D1", "H4", "H1", "M15"],
    )
    parser.add_argument("--feature-set-version", default=FEATURE_SET_VERSION)
    parser.add_argument("--store", action="store_true")
    parser.add_argument("--report", help="Optional path for a JSON quality report")
    args = parser.parse_args()

    report = run_phase2(
        args.instrument,
        args.base_timeframe,
        args.timeframes,
        args.feature_set_version,
        args.store,
    )
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
