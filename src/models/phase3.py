import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.backtest.phase4 import get_instrument_specs
from src.db import (
    load_feature_frames,
    persist_model_run,
    persist_predictions,
)
from src.features.indicators import add_basic_features
from src.labeling.triple_barrier import add_triple_barrier_labels, chronological_split
from src.models.training import (
    SUPPORTED_MODEL_TYPES,
    apply_confidence_threshold,
    predict_probabilities,
    train_chronological_baseline,
)


def prepare_phase3_frame(
    df: pd.DataFrame,
    *,
    target_atr_multiple: float,
    stop_atr_multiple: float,
    time_horizon: int,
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
) -> dict:
    frame = load_feature_frames(instrument, timeframe, feature_set_version)
    if frame.empty:
        return {
            "instrument": instrument,
            "timeframe": timeframe,
            "row_count": 0,
            "error": "No candle or feature rows found",
        }

    labeled = prepare_phase3_frame(
        frame,
        target_atr_multiple=target_atr_multiple,
        stop_atr_multiple=stop_atr_multiple,
        time_horizon=time_horizon,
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
        "use_multitf": use_multitf,
        "confidence_threshold": eff_threshold,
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
        model_name = f"breakout_{model_type}" if model_type != "logistic" else "breakout_baseline"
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
                "use_multitf": use_multitf,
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
            test["predicted_label"] = apply_confidence_threshold(probability_frame, eff_threshold).values
        else:
            test["predicted_label"] = model.predict(test[features])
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
    )
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
