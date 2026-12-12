import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.backtest.engine import (
    DEFAULT_INTRADAY_SESSION_HOURS,
    DEFAULT_RANGING_SESSION_HOURS,
    default_session_hours,
)
from src.backtest.phase4 import get_instrument_specs
from src.db import (
    load_feature_frames,
    persist_model_run,
    persist_predictions,
)
from src.features.indicators import add_basic_features
from src.labeling.triple_barrier import add_triple_barrier_labels, chronological_split
from src.models.ranging import (
    DEFAULT_RANGING_ADX_MAX,
    VALID_STRATEGY_MODES,
    apply_ranging_regime_filter,
    ensure_ranging_features,
    normalize_strategy_mode,
)
from src.models.training import (
    SUPPORTED_MODEL_TYPES,
    apply_confidence_threshold,
    filter_lookback_window,
    predict_probabilities,
    train_chronological_baseline,
)


def prepare_phase3_frame(
    df: pd.DataFrame,
    *,
    target_atr_multiple: float,
    stop_atr_multiple: float,
    time_horizon: int,
    entry_cost_price: float = 0.0,
) -> pd.DataFrame:
    if df.empty:
        return df
    if "atr_14" not in df.columns:
        df = add_basic_features(df)
    return add_triple_barrier_labels(
        df,
        target_atr_multiple=target_atr_multiple,
        stop_atr_multiple=stop_atr_multiple,
        time_horizon=time_horizon,
        entry_cost_price=entry_cost_price,
    )


def run_phase3(
    instrument: str,
    timeframe: str,
    feature_set_version: str,
    target_atr_multiple: float,
    stop_atr_multiple: float,
    time_horizon: int,
    model_version: str,
    store: bool,
    *,
    model_type: str = "logistic",
    use_multitf: bool = False,
    confidence_threshold: float | None = 0.0,
    session_start_hour: int | None = None,
    session_end_hour: int | None = None,
    use_session_filter: bool | None = None,
    strategy_mode: str = "trend",
    ranging_adx_max: float = DEFAULT_RANGING_ADX_MAX,
    max_lookback_years: float | None = None,
) -> dict:
    mode = normalize_strategy_mode(strategy_mode)
    eff_lookback = (
        float(max_lookback_years)
        if max_lookback_years is not None and float(max_lookback_years) > 0
        else None
    )
    frame = load_feature_frames(instrument, timeframe, feature_set_version)
    if frame.empty:
        return {
            "instrument": instrument,
            "timeframe": timeframe,
            "row_count": 0,
            "error": "No candle or feature rows found",
        }
    if mode == "ranging":
        frame = ensure_ranging_features(frame)
    frame = filter_lookback_window(frame, max_lookback_years=eff_lookback)

    if use_session_filter is False:
        eff_session_start, eff_session_end = None, None
    elif session_start_hour is not None and session_end_hour is not None:
        eff_session_start, eff_session_end = int(session_start_hour), int(session_end_hour)
    elif use_session_filter is True:
        eff_session_start, eff_session_end = (
            DEFAULT_RANGING_SESSION_HOURS if mode == "ranging" else DEFAULT_INTRADAY_SESSION_HOURS
        )
    else:
        eff_session_start, eff_session_end = default_session_hours(timeframe, mode, instrument=instrument)

    specs = get_instrument_specs(instrument)
    entry_cost_price = (float(specs["spread_points"]) / 2.0 + float(specs["slippage_points"])) * float(specs["point_size"])
    labeled = prepare_phase3_frame(
        frame,
        target_atr_multiple=target_atr_multiple,
        stop_atr_multiple=stop_atr_multiple,
        time_horizon=time_horizon,
        entry_cost_price=entry_cost_price,
    )

    artifact_path = Path("artifacts") / f"{instrument}_{timeframe}_{model_version}.joblib"
    training = train_chronological_baseline(
        labeled,
        artifact_path=artifact_path,
        model_type=model_type,
        use_multitf=use_multitf,
        confidence_threshold=confidence_threshold,
        instrument_specs=get_instrument_specs(instrument),
        target_atr_multiple=target_atr_multiple,
        stop_atr_multiple=stop_atr_multiple,
        time_horizon=time_horizon,
        session_start_hour=eff_session_start,
        session_end_hour=eff_session_end,
        strategy_mode=mode,
        ranging_adx_max=ranging_adx_max,
        max_lookback_years=eff_lookback,
    )

    model_payload = joblib.load(artifact_path)
    model = model_payload["model"]
    features = model_payload["feature_columns"]
    eff_threshold = float(model_payload.get("confidence_threshold", 0.0) or 0.0)

    label_counts = labeled["label"].value_counts(dropna=False).to_dict()
    label_counts = {str(key): int(value) for key, value in label_counts.items()}

    report = {
        "instrument": instrument,
        "timeframe": timeframe,
        "feature_set_version": feature_set_version,
        "model_type": model_type,
        "strategy_mode": mode,
        "ranging_adx_max": float(ranging_adx_max),
        "use_multitf": use_multitf,
        "max_lookback_years": eff_lookback,
        "confidence_threshold": eff_threshold,
        "session_start_hour": eff_session_start,
        "session_end_hour": eff_session_end,
        "row_count": int(len(labeled)),
        "label_counts": label_counts,
        "label_parameters": {
            "target_atr_multiple": target_atr_multiple,
            "stop_atr_multiple": stop_atr_multiple,
            "time_horizon": time_horizon,
        },
        "model": training,
    }

    if store:
        training_start = pd.Timestamp(training["training_range"][0])
        training_end = pd.Timestamp(training["training_range"][1])
        prefix = "ranging" if mode == "ranging" else "breakout"
        model_name = f"{prefix}_{model_type}" if model_type != "logistic" else f"{prefix}_baseline"
        model_id = persist_model_run(
            instrument_code=instrument,
            timeframe=timeframe,
            feature_set_version=feature_set_version,
            model_name=model_name,
            model_version=model_version,
            artifact_uri=training["artifact_uri"],
            training_start=training_start.to_pydatetime(),
            training_end=training_end.to_pydatetime(),
            validation_metrics={
                "model_type": model_type,
                "strategy_mode": mode,
                "ranging_adx_max": float(ranging_adx_max),
                "use_multitf": use_multitf,
                "max_lookback_years": eff_lookback,
                "confidence_threshold": eff_threshold,
                "validation": training["validation_metrics"],
                "test": training["test_metrics"],
            },
        )
        report["stored_model_id"] = model_id

        splits = chronological_split(labeled.dropna(subset=["label"]))
        test = splits["test"].copy()
        probability_frame = predict_probabilities(model, test, features)
        for column in probability_frame.columns:
            test[f"probability_{column}"] = probability_frame[column].values
        if eff_threshold > 0:
            pred_series = apply_confidence_threshold(probability_frame, eff_threshold)
        else:
            pred_series = pd.Series(model.predict(test[features]), index=test.index)
        if mode == "ranging":
            pred_series = apply_ranging_regime_filter(pred_series, test, adx_max=ranging_adx_max)
        test["predicted_label"] = pred_series.values
        test["barrier_hit"] = test["barrier_hit"].astype(object)
        persisted = persist_predictions(
            model_id,
            instrument,
            timeframe,
            test,
        )
        report["stored_prediction_rows"] = persisted

    return report


def main():
    parser = argparse.ArgumentParser(description="MAQTIS Phase 3 labeling and model training")
    parser.add_argument("--instrument", default="XAUUSD")
    parser.add_argument("--timeframe", default="M15")
    parser.add_argument("--feature-set-version", default="v1-basic-multitf")
    parser.add_argument("--target-atr-multiple", type=float, default=2.0)
    parser.add_argument("--stop-atr-multiple", type=float, default=1.0)
    parser.add_argument("--time-horizon", type=int, default=16)
    parser.add_argument("--model-version", default="phase3-v1")
    parser.add_argument("--model-type", choices=SUPPORTED_MODEL_TYPES, default="logistic")
    parser.add_argument("--use-multitf", action="store_true")
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.0,
        help="0.0 = auto-tune on validation set; >0 = fixed directional probability threshold",
    )
    parser.add_argument("--session-start-hour", type=int, default=None, help="UTC start hour (inclusive) for session filter")
    parser.add_argument("--session-end-hour", type=int, default=None, help="UTC end hour (exclusive) for session filter")
    parser.add_argument("--no-session-filter", action="store_true", help="Disable default session filter for M15/M30")
    parser.add_argument("--strategy-mode", choices=VALID_STRATEGY_MODES, default="trend")
    parser.add_argument("--ranging-adx-max", type=float, default=DEFAULT_RANGING_ADX_MAX)
    parser.add_argument(
        "--max-lookback-years",
        type=float,
        default=0.0,
        help="Limit historical training window to N recent years (0 = all history)",
    )
    parser.add_argument("--store", action="store_true")
    parser.add_argument("--report", help="Optional path for JSON report")
    args = parser.parse_args()

    report = run_phase3(
        args.instrument,
        args.timeframe,
        args.feature_set_version,
        args.target_atr_multiple,
        args.stop_atr_multiple,
        args.time_horizon,
        args.model_version,
        args.store,
        model_type=args.model_type,
        use_multitf=args.use_multitf,
        confidence_threshold=args.confidence_threshold,
        session_start_hour=args.session_start_hour,
        session_end_hour=args.session_end_hour,
        use_session_filter=(False if args.no_session_filter else None),
        strategy_mode=args.strategy_mode,
        ranging_adx_max=args.ranging_adx_max,
        max_lookback_years=(args.max_lookback_years if args.max_lookback_years > 0 else None),
    )
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
