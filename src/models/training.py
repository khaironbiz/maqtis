from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, classification_report, log_loss
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from src.labeling.triple_barrier import chronological_split


DEFAULT_FEATURE_COLUMNS = [
    "atr_14",
    "atr_percentile_100",
    "rsi_14",
    "ema_20",
    "ema_50",
    "ema_slope_20",
    "candle_body_ratio",
    "range_compression",
    "breakout_distance_up",
    "breakout_distance_down",
    "macd",
    "macd_signal",
    "macd_histogram",
    "adx_14",
]


def build_baseline_classifier():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
        )),
    ])


def train_chronological_baseline(
    df: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
    artifact_path: str | Path | None = None,
) -> dict:
    if df.empty:
        raise ValueError("Cannot train on an empty dataframe")

    features = feature_columns or [
        column for column in DEFAULT_FEATURE_COLUMNS if column in df.columns
    ]
    if not features:
        raise ValueError("No model feature columns are available")
    if "label" not in df.columns:
        raise ValueError("Labeled dataframe is required")

    labeled = df.dropna(subset=["label"]).copy()
    splits = chronological_split(labeled)
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    if train.empty or validation.empty or test.empty:
        raise ValueError("Not enough rows for train, validation, and test splits")
    if train["label"].nunique() < 2:
        raise ValueError("Training split needs at least two label classes")

    model = build_baseline_classifier()
    model.fit(train[features], train["label"])

    def evaluate(split):
        predictions = model.predict(split[features])
        probabilities = model.predict_proba(split[features])
        result = {
            "row_count": int(len(split)),
            "balanced_accuracy": float(
                balanced_accuracy_score(split["label"], predictions)
            ),
        }
        try:
            result["log_loss"] = float(
                log_loss(split["label"], probabilities, labels=model.classes_)
            )
        except ValueError:
            result["log_loss"] = None
        result["classification_report"] = classification_report(
            split["label"],
            predictions,
            output_dict=True,
            zero_division=0,
        )
        return result

    validation_metrics = evaluate(validation)
    test_metrics = evaluate(test)

    artifact_uri = None
    if artifact_path:
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": model,
            "feature_columns": features,
            "feature_set_version": "v1-basic-multitf",
            "training_range": [
                train["candle_time"].min().isoformat(),
                train["candle_time"].max().isoformat(),
            ],
        }, path)
        artifact_uri = str(path.resolve())

    return {
        "artifact_uri": artifact_uri,
        "feature_columns": features,
        "classes": [str(value) for value in model.classes_.tolist()],
        "training_range": [
            train["candle_time"].min().isoformat(),
            train["candle_time"].max().isoformat(),
        ],
        "split_counts": {
            name: int(len(split)) for name, split in splits.items()
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "validation_range": [
            validation["candle_time"].min().isoformat(),
            validation["candle_time"].max().isoformat(),
        ],
        "test_range": [
            test["candle_time"].min().isoformat(),
            test["candle_time"].max().isoformat(),
        ],
    }


def predict_probabilities(model, df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    probabilities = model.predict_proba(df[feature_columns])
    return pd.DataFrame(probabilities, columns=model.classes_, index=df.index)
