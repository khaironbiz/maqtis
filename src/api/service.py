from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Sequence

import joblib
import pandas as pd

from src.backtest.engine import default_session_hours, is_in_session
from src.config import settings
from src.db import load_candles, load_feature_frames
from src.features.indicators import add_basic_features
from src.features.pipeline import (
    TIMEFRAME_SECONDS,
    _align_higher_timeframes,
)
from src.models.ranging import (
    DEFAULT_RANGING_ADX_MAX,
    apply_ranging_regime_filter,
    ensure_ranging_features,
    normalize_strategy_mode,
)
from src.models.training import apply_confidence_threshold, predict_probabilities
from src.notifications.telegram import list_model_artifacts

_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[Path, tuple[int, dict[str, Any]]] = {}


def clear_model_cache() -> None:
    """Clear the in-memory model payload cache."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def _artifacts_root(artifacts_dir: str | Path | None = None) -> Path:
    return Path(artifacts_dir if artifacts_dir is not None else settings.api_artifacts_dir)


def resolve_model_path(
    *,
    instrument: str,
    timeframe: str,
    model_file: str | None = None,
    artifacts_dir: str | Path | None = None,
) -> Path:
    """Resolve a .joblib artifact safely inside the artifacts directory."""
    root = _artifacts_root(artifacts_dir).resolve()
    if model_file and str(model_file).strip():
        candidate_name = str(model_file).strip()
        if Path(candidate_name).name != candidate_name or candidate_name in (".", ".."):
            raise ValueError("model_file harus berupa nama file di folder artifacts (tanpa path traversal).")
        target = (root / candidate_name).resolve()
        if target.parent != root:
            raise ValueError("Path model tidak valid.")
        if not target.is_file():
            raise FileNotFoundError(f"File model tidak ditemukan: {candidate_name}")
        return target

    matches = list_model_artifacts(instrument=instrument, timeframe=timeframe, directory=root)
    if not matches:
        raise FileNotFoundError(
            f"Tidak ada file model .joblib untuk {instrument.upper()} ({timeframe.upper()}) di {root}."
        )
    return matches[0].resolve()


def load_model_payload(model_path: str | Path) -> dict[str, Any]:
    """Load and cache a .joblib model payload keyed by resolved path and mtime_ns."""
    resolved = Path(model_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"File model tidak ditemukan: {resolved.name}")

    mtime_ns = resolved.stat().st_mtime_ns
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(resolved)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]

    payload = joblib.load(resolved)
    if not isinstance(payload, dict) or "model" not in payload or "feature_columns" not in payload:
        raise ValueError(f"Format artefak model tidak valid: {resolved.name}")

    with _CACHE_LOCK:
        _MODEL_CACHE[resolved] = (mtime_ns, payload)
    return payload


def _parse_instrument_timeframe(filename: str) -> tuple[str | None, str | None]:
    parts = Path(filename).stem.split("_")
    if len(parts) >= 2 and parts[1].upper() in TIMEFRAME_SECONDS:
        return parts[0].upper(), parts[1].upper()
    return None, None


def list_available_models(
    *,
    instrument: str | None = None,
    timeframe: str | None = None,
    artifacts_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return metadata for available .joblib models in the artifacts directory."""
    root = _artifacts_root(artifacts_dir)
    paths = list_model_artifacts(instrument=instrument, timeframe=timeframe, directory=root)
    items: list[dict[str, Any]] = []
    for path in paths:
        inst, tf = _parse_instrument_timeframe(path.name)
        stat = path.stat()
        modified_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        info: dict[str, Any] = {
            "model_file": path.name,
            "instrument": inst,
            "timeframe": tf,
            "model_type": None,
            "strategy_mode": None,
            "confidence_threshold": None,
            "use_multitf": False,
            "feature_count": 0,
            "training_range": None,
            "modified_at": modified_at,
        }
        try:
            payload = load_model_payload(path)
            features = payload.get("feature_columns") or []
            threshold = payload.get("confidence_threshold")
            info.update({
                "model_type": payload.get("model_type"),
                "strategy_mode": payload.get("strategy_mode", "trend"),
                "confidence_threshold": float(threshold) if threshold is not None else None,
                "use_multitf": bool(payload.get("use_multitf", False)),
                "feature_count": len(features),
                "training_range": payload.get("training_range"),
            })
        except Exception:
            # Skip corrupt/unreadable payload details while still listing the file.
            pass
        items.append(info)
    return items


def _missing_higher_timeframes(missing_columns: Sequence[str], base_timeframe: str) -> list[str]:
    needed: list[str] = []
    base_tf = base_timeframe.upper()
    for col in missing_columns:
        prefix = col.split("_", 1)[0].upper()
        if prefix in TIMEFRAME_SECONDS and prefix != base_tf and prefix not in needed:
            needed.append(prefix)
    return needed


def _candles_to_dataframe(candles: Sequence[Any]) -> pd.DataFrame:
    rows = []
    for item in candles:
        if hasattr(item, "model_dump"):
            rows.append(item.model_dump())
        else:
            rows.append(dict(item))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["candle_time"] = pd.to_datetime(df["candle_time"], utc=True)
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("tick_volume", "real_volume", "spread_points"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["candle_time", "open", "high", "low", "close"])
    df = df.sort_values("candle_time").drop_duplicates("candle_time", keep="last").reset_index(drop=True)
    return df


def _predict_from_prepared_frame(
    df: pd.DataFrame,
    *,
    instrument: str,
    timeframe: str,
    model_path: Path,
    payload: dict[str, Any],
    source: str,
    allow_db_multitf: bool = False,
    higher_frames: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    if df.empty:
        raise ValueError(f"Tidak ada data candle/fitur untuk {instrument.upper()} ({timeframe.upper()}).")

    work = df.copy()
    work["candle_time"] = pd.to_datetime(work["candle_time"], utc=True)
    work = work.sort_values("candle_time").drop_duplicates("candle_time", keep="last").reset_index(drop=True)

    features: list[str] = list(payload["feature_columns"])
    strategy_mode = normalize_strategy_mode(payload.get("strategy_mode", "trend"))

    base_feature_cols = [
        col for col in features
        if not col.startswith(("D1_", "H4_", "H1_", "M30_", "M15_", "M5_", "M1_"))
    ]
    needs_basic = (
        "atr_14" not in work.columns
        or "atr_pct" not in work.columns
        or pd.isna(work["atr_14"].iloc[-1])
        or pd.isna(work["atr_pct"].iloc[-1])
        or any(col not in work.columns or pd.isna(work[col].iloc[-1]) for col in base_feature_cols)
    )
    if needs_basic:
        work = add_basic_features(work)

    if strategy_mode == "ranging":
        work = ensure_ranging_features(work)

    missing_or_null = [
        col for col in features
        if col not in work.columns or pd.isna(work[col].iloc[-1])
    ]
    if missing_or_null:
        needed_tfs = _missing_higher_timeframes(missing_or_null, timeframe)
        if needed_tfs:
            drop_prefixes = tuple(f"{tf}_" for tf in needed_tfs)
            stale_htf_cols = [c for c in work.columns if c.startswith(drop_prefixes)]
            if stale_htf_cols:
                work = work.drop(columns=stale_htf_cols)
            if higher_frames:
                frames_to_align = {timeframe.upper(): work}
                missing_inputs = [tf for tf in needed_tfs if tf not in higher_frames or higher_frames[tf].empty]
                if missing_inputs:
                    raise ValueError(
                        f"Model membutuhkan candle higher timeframe {', '.join(missing_inputs)} "
                        f"pada field higher_timeframe_candles."
                    )
                for tf in needed_tfs:
                    frames_to_align[tf] = add_basic_features(higher_frames[tf])
                work = _align_higher_timeframes(timeframe.upper(), frames_to_align)
            elif allow_db_multitf:
                frames_to_align = {timeframe.upper(): work}
                for tf in needed_tfs:
                    tf_raw = load_candles(instrument.upper(), tf, limit=300)
                    if not tf_raw.empty:
                        frames_to_align[tf] = add_basic_features(tf_raw)
                work = _align_higher_timeframes(timeframe.upper(), frames_to_align)
            else:
                raise ValueError(
                    f"Model membutuhkan fitur higher timeframe ({', '.join(needed_tfs)}). "
                    "Kirim candle higher timeframe melalui higher_timeframe_candles."
                )
        else:
            work = add_basic_features(work)

        if strategy_mode == "ranging":
            work = ensure_ranging_features(work)
        missing = [col for col in features if col not in work.columns]
    else:
        missing = []

    if missing:
        raise ValueError(
            f"Kolom fitur tidak lengkap ({len(missing)} kolom tidak ditemukan, mis. {missing[0]})."
        )

    valid = work.dropna(subset=features, how="all").sort_values("candle_time")
    if valid.empty:
        raise ValueError("Tidak ada baris fitur yang lengkap untuk diprediksi.")

    latest = valid.iloc[[-1]].copy()
    model = payload["model"]
    probs = predict_probabilities(model, latest, features)
    threshold = float(payload.get("confidence_threshold", 0.0) or 0.0)

    if threshold > 0:
        direction_series = apply_confidence_threshold(probs, threshold)
    else:
        direction_series = pd.Series([str(model.predict(latest[features])[0])], index=latest.index)

    regime_filtered = False
    if strategy_mode == "ranging":
        raw_dir = str(direction_series.iloc[0])
        ranging_adx_max = float(payload.get("ranging_adx_max", DEFAULT_RANGING_ADX_MAX) or DEFAULT_RANGING_ADX_MAX)
        filtered_series = apply_ranging_regime_filter(direction_series, latest, adx_max=ranging_adx_max)
        if raw_dir in ("BUY", "SELL") and str(filtered_series.iloc[0]) == "FLAT":
            regime_filtered = True
        direction_series = filtered_series

    direction = str(direction_series.iloc[0])
    row = latest.iloc[0]
    candle_ts = pd.Timestamp(row["candle_time"])
    if candle_ts.tzinfo is None:
        candle_ts = candle_ts.tz_localize("UTC")
    else:
        candle_ts = candle_ts.tz_convert("UTC")

    if "session_start_hour" in payload or "session_end_hour" in payload:
        session_start = payload.get("session_start_hour")
        session_end = payload.get("session_end_hour")
    else:
        session_start, session_end = default_session_hours(timeframe)

    session_filtered = False
    if direction in ("BUY", "SELL") and not is_in_session(candle_ts, session_start, session_end):
        direction = "FLAT"
        session_filtered = True

    entry = float(row["close"])
    atr_val = row.get("atr_14")
    atr = float(atr_val) if atr_val is not None and pd.notna(atr_val) else 0.0
    target_m = float(payload.get("target_atr_multiple", 2.0) or 2.0)
    stop_m = float(payload.get("stop_atr_multiple", 1.0) or 1.0)

    stop_loss = None
    take_profit = None
    if atr > 0:
        if direction == "BUY":
            stop_loss = entry - stop_m * atr
            take_profit = entry + target_m * atr
        elif direction == "SELL":
            stop_loss = entry + stop_m * atr
            take_profit = entry - target_m * atr

    prob_dict = {str(col): float(probs[col].iloc[0]) for col in probs.columns}

    return {
        "instrument": instrument.upper(),
        "timeframe": timeframe.upper(),
        "model_file": model_path.name,
        "model_type": str(payload.get("model_type", "logistic")),
        "strategy_mode": strategy_mode,
        "confidence_threshold": threshold,
        "target_atr_multiple": target_m,
        "stop_atr_multiple": stop_m,
        "session_start_hour": session_start,
        "session_end_hour": session_end,
        "session_filtered": session_filtered,
        "regime_filtered": regime_filtered,
        "candle_time": candle_ts.isoformat(),
        "direction": direction,
        "entry_price": entry,
        "atr_14": atr,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "probabilities": prob_dict,
        "source": source,
    }


def predict_latest_from_db(
    *,
    instrument: str,
    timeframe: str,
    model_file: str | None = None,
    feature_set_version: str = "v1-basic-multitf",
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Option 1: Run prediction using latest candles/features stored in PostgreSQL."""
    model_path = resolve_model_path(
        instrument=instrument,
        timeframe=timeframe,
        model_file=model_file,
        artifacts_dir=artifacts_dir,
    )
    payload = load_model_payload(model_path)
    df = load_feature_frames(instrument.upper(), timeframe.upper(), feature_set_version, limit=300)
    return _predict_from_prepared_frame(
        df,
        instrument=instrument,
        timeframe=timeframe,
        model_path=model_path,
        payload=payload,
        source="database",
        allow_db_multitf=True,
    )


def predict_from_candles(
    *,
    instrument: str,
    timeframe: str,
    candles: Sequence[Any],
    model_file: str | None = None,
    higher_timeframe_candles: dict[str, Sequence[Any]] | None = None,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Option 2: Stateless prediction from caller-supplied OHLCV candle lists."""
    model_path = resolve_model_path(
        instrument=instrument,
        timeframe=timeframe,
        model_file=model_file,
        artifacts_dir=artifacts_dir,
    )
    payload = load_model_payload(model_path)
    df = _candles_to_dataframe(candles)

    higher_frames: dict[str, pd.DataFrame] = {}
    if higher_timeframe_candles:
        for tf, items in higher_timeframe_candles.items():
            higher_frames[tf.upper()] = _candles_to_dataframe(items)

    return _predict_from_prepared_frame(
        df,
        instrument=instrument,
        timeframe=timeframe,
        model_path=model_path,
        payload=payload,
        source="candles",
        allow_db_multitf=False,
        higher_frames=higher_frames or None,
    )
