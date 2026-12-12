from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.labeling.triple_barrier import chronological_split
from src.models.ranging import (
    DEFAULT_RANGING_ADX_MAX,
    RANGING_FEATURE_COLUMNS,
    apply_ranging_regime_filter,
    ensure_ranging_features,
    is_ranging_regime,
    normalize_strategy_mode,
)


STATIONARY_FEATURE_COLUMNS = [
    "atr_pct",
    "atr_percentile_100",
    "rsi_14",
    "close_vs_ema20_atr",
    "close_vs_ema50_atr",
    "ema_spread_atr",
    "ema_slope_20",
    "candle_body_ratio",
    "range_compression",
    "breakout_distance_up",
    "breakout_distance_down",
    "macd_atr",
    "macd_hist_atr",
    "adx_14",
    "return_1",
    "return_4",
    "return_16",
    "hour_sin",
    "hour_cos",
]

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

HIGHER_TIMEFRAME_PREFIXES = ("D1_", "H4_", "H1_")
# Compact higher-TF context features to prevent D1/H4 slow features from dominating base-TF trees.
COMPACT_HTF_FEATURE_COLUMNS = (
    "adx_14",
    "ema_spread_atr",
    "rsi_14",
    "atr_pct",
    "range_compression",
    "close_vs_ema50_atr",
)
SUPPORTED_MODEL_TYPES = ("logistic", "lightgbm", "xgboost")


def filter_lookback_window(
    df: pd.DataFrame,
    max_lookback_years: float | None = None,
    *,
    min_rows: int = 200,
) -> pd.DataFrame:
    """Trim ancient history beyond max_lookback_years from the latest candle to limit regime drift."""
    if df.empty or max_lookback_years is None or float(max_lookback_years) <= 0:
        return df
    if "candle_time" not in df.columns:
        return df
    times = pd.to_datetime(df["candle_time"], utc=True, errors="coerce")
    latest = times.max()
    if pd.isna(latest):
        return df
    cutoff = latest - pd.Timedelta(days=int(round(float(max_lookback_years) * 365.25)))
    recent = df.loc[times >= cutoff].copy()
    if len(recent) < min_rows:
        return df
    return recent


def compute_recency_sample_weight(
    y,
    *,
    timestamps=None,
    recency_half_life_years: float | None = None,
    use_balanced: bool = True,
) -> np.ndarray:
    """Combine optional class-balancing with exponential recency decay so newer regimes weigh more."""
    n = len(y)
    if n == 0:
        return np.array([], dtype=float)
    weights = (
        compute_sample_weight(class_weight="balanced", y=y).astype(float)
        if use_balanced
        else np.ones(n, dtype=float)
    )
    if timestamps is not None and recency_half_life_years is not None and float(recency_half_life_years) > 0:
        ts = pd.to_datetime(timestamps, utc=True, errors="coerce")
        latest = ts.max()
        if pd.notna(latest):
            age_years = ((latest - ts).dt.total_seconds() / (365.25 * 86400.0)).clip(lower=0.0).fillna(0.0)
            decay = np.power(0.5, age_years.to_numpy(dtype=float) / float(recency_half_life_years))
            weights = weights * decay
    mean_w = float(np.mean(weights)) if len(weights) else 1.0
    if mean_w > 0:
        weights = weights / mean_w
    return weights


class StringLabelXGBClassifier(BaseEstimator, ClassifierMixin):
    """Wraps XGBClassifier so it accepts/returns string class labels like sklearn models."""

    def __init__(self, **xgb_params):
        self.xgb_params = xgb_params

    def fit(self, X, y, sample_weight=None):
        from xgboost import XGBClassifier

        self._encoder = LabelEncoder()
        y_encoded = self._encoder.fit_transform(y)
        self.classes_ = self._encoder.classes_
        if sample_weight is None:
            sample_weight = compute_sample_weight(class_weight="balanced", y=y_encoded)
        self._clf = XGBClassifier(**self.xgb_params)
        self._clf.fit(X, y_encoded, sample_weight=sample_weight)
        return self

    def predict(self, X):
        encoded = self._clf.predict(X)
        return self._encoder.inverse_transform(encoded.astype(int))

    def predict_proba(self, X):
        return self._clf.predict_proba(X)


def select_feature_columns(
    df: pd.DataFrame,
    *,
    use_multitf: bool = False,
    strategy_mode: str = "trend",
    compact_htf: bool = True,
    include_time_features: bool = True,
) -> list[str]:
    mode = normalize_strategy_mode(strategy_mode)
    # Prefer ranging/mean-reversion features when strategy_mode == "ranging".
    if mode == "ranging" and "bb_pct_b" in df.columns:
        pool = RANGING_FEATURE_COLUMNS
    elif "atr_pct" in df.columns and "close_vs_ema20_atr" in df.columns:
        pool = STATIONARY_FEATURE_COLUMNS
    else:
        pool = DEFAULT_FEATURE_COLUMNS
    base_cols = [
        column
        for column in pool
        if column in df.columns and (include_time_features or column not in ("hour_sin", "hour_cos"))
    ]
    if not use_multitf:
        return base_cols
    htf_pool = COMPACT_HTF_FEATURE_COLUMNS if compact_htf else pool
    multitf_cols = [
        f"{prefix}{column}"
        for prefix in HIGHER_TIMEFRAME_PREFIXES
        for column in htf_pool
        if f"{prefix}{column}" in df.columns
        and (include_time_features or column not in ("hour_sin", "hour_cos"))
    ]
    return base_cols + multitf_cols


def build_classifier(model_type: str = "logistic"):
    normalized = model_type.strip().lower()
    if normalized == "logistic":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
            )),
        ])
    if normalized == "lightgbm":
        from lightgbm import LGBMClassifier

        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LGBMClassifier(
                n_estimators=250,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=4,
                subsample_for_bin=50000,
                colsample_bytree=0.7,
                subsample=0.75,
                subsample_freq=1,
                min_child_samples=60,
                reg_alpha=1.0,
                reg_lambda=5.0,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )),
        ])
    if normalized == "xgboost":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", StringLabelXGBClassifier(
                n_estimators=250,
                learning_rate=0.03,
                max_depth=4,
                subsample=0.75,
                colsample_bytree=0.7,
                min_child_weight=20,
                reg_alpha=1.0,
                reg_lambda=5.0,
                gamma=0.1,
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=-1,
            )),
        ])
    raise ValueError(f"Unsupported model_type: {model_type!r}. Choose from {SUPPORTED_MODEL_TYPES}")


def build_baseline_classifier():
    return build_classifier("logistic")


def apply_confidence_threshold(
    probabilities: pd.DataFrame,
    threshold: float = 0.0,
) -> pd.Series:
    """Emit BUY/SELL only when directional probability meets threshold; otherwise FLAT."""
    if probabilities.empty:
        return pd.Series(dtype="object", index=probabilities.index)

    buy = probabilities["BUY"].to_numpy(dtype=float) if "BUY" in probabilities.columns else np.zeros(len(probabilities))
    sell = probabilities["SELL"].to_numpy(dtype=float) if "SELL" in probabilities.columns else np.zeros(len(probabilities))

    if threshold <= 0:
        idx = probabilities.to_numpy(dtype=float).argmax(axis=1)
        classes = list(probabilities.columns)
        return pd.Series([str(classes[i]) for i in idx], index=probabilities.index, dtype="object")

    labels = []
    for p_buy, p_sell in zip(buy, sell):
        if p_buy >= threshold and p_buy > p_sell:
            labels.append("BUY")
        elif p_sell >= threshold and p_sell > p_buy:
            labels.append("SELL")
        else:
            labels.append("FLAT")
    return pd.Series(labels, index=probabilities.index, dtype="object")


def tune_confidence_threshold(
    validation_df: pd.DataFrame,
    probabilities: pd.DataFrame,
    *,
    candidates: tuple[float, ...] = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75),
    min_trades: int = 15,
    point_size: float = 0.01,
    contract_size: float = 100.0,
    spread_points: float = 20.0,
    slippage_points: float = 5.0,
    target_atr_multiple: float = 2.0,
    stop_atr_multiple: float = 1.0,
    time_horizon: int = 16,
    session_start_hour: int | None = None,
    session_end_hour: int | None = None,
    strategy_mode: str = "trend",
    ranging_adx_max: float = DEFAULT_RANGING_ADX_MAX,
) -> dict:
    """Select the confidence threshold with highest validation expectancy (or profit factor) with >= min_trades."""
    from src.backtest.engine import run_backtest

    mode = normalize_strategy_mode(strategy_mode)
    evaluations = []
    for threshold in candidates:
        directions = apply_confidence_threshold(probabilities, threshold)
        if mode == "ranging":
            directions = apply_ranging_regime_filter(
                directions,
                validation_df,
                adx_max=ranging_adx_max,
            )
        signals = pd.DataFrame({
            "candle_time": validation_df["candle_time"].reset_index(drop=True),
            "direction": directions.reset_index(drop=True),
        })
        result = run_backtest(
            validation_df,
            signals,
            point_size=point_size,
            contract_size=contract_size,
            spread_points=spread_points,
            slippage_points=slippage_points,
            target_atr_multiple=target_atr_multiple,
            stop_atr_multiple=stop_atr_multiple,
            time_horizon=time_horizon,
            session_start_hour=session_start_hour,
            session_end_hour=session_end_hour,
        )
        metrics = result["metrics"]
        evaluations.append({
            "threshold": float(threshold),
            "trade_count": int(metrics["trade_count"]),
            "net_pnl": float(metrics["net_pnl"]),
            "profit_factor": float(metrics["profit_factor"]),
            "win_rate": float(metrics["win_rate"]),
            "expectancy": float(metrics["expectancy"]),
        })

    eligible = [item for item in evaluations if item["trade_count"] >= min_trades]
    if eligible:
        best = max(eligible, key=lambda item: (item["expectancy"], item["profit_factor"], item["net_pnl"]))
        selected = best["threshold"]
    else:
        non_empty = [item for item in evaluations if item["trade_count"] > 0]
        selected = (
            max(non_empty, key=lambda item: (item["expectancy"], item["net_pnl"]))["threshold"]
            if non_empty
            else 0.55
        )

    return {
        "selected_threshold": float(selected),
        "candidates": evaluations,
    }


def train_chronological_baseline(
    df: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
    artifact_path: str | Path | None = None,
    model_type: str = "logistic",
    use_multitf: bool = False,
    compact_htf: bool = True,
    confidence_threshold: float | None = None,
    instrument_specs: dict | None = None,
    target_atr_multiple: float = 2.0,
    stop_atr_multiple: float = 1.0,
    time_horizon: int = 16,
    session_start_hour: int | None = None,
    session_end_hour: int | None = None,
    strategy_mode: str = "trend",
    ranging_adx_max: float = DEFAULT_RANGING_ADX_MAX,
    max_lookback_years: float | None = None,
    recency_half_life_years: float | None = None,
    refit_on_train_val: bool = False,
    include_time_features: bool = True,
    max_cost_to_stop_ratio: float | None = None,
) -> dict:
    if df.empty:
        raise ValueError("Cannot train on an empty dataframe")

    mode = normalize_strategy_mode(strategy_mode)
    work_df = ensure_ranging_features(df) if mode == "ranging" else df
    work_df = filter_lookback_window(work_df, max_lookback_years=max_lookback_years)

    features = feature_columns or select_feature_columns(
        work_df,
        use_multitf=use_multitf,
        strategy_mode=mode,
        compact_htf=compact_htf,
        include_time_features=include_time_features,
    )
    if not features:
        raise ValueError("No model feature columns are available")
    if "label" not in work_df.columns:
        raise ValueError("Labeled dataframe is required")

    eff_embargo = max(16, int(time_horizon))
    labeled = work_df.dropna(subset=["label"]).copy()
    splits = chronological_split(labeled, embargo_rows=eff_embargo)
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    if train.empty or validation.empty or test.empty:
        raise ValueError("Not enough rows for train, validation, and test splits")
    if train["label"].nunique() < 2:
        raise ValueError("Training split needs at least two label classes")

    if refit_on_train_val and (confidence_threshold is not None and confidence_threshold > 0):
        ordered = labeled.sort_values("candle_time").reset_index(drop=True)
        pre_test_end = int(len(ordered) * 0.80)
        train_fit = ordered.iloc[: max(0, pre_test_end - eff_embargo)].copy()
        if train_fit.empty or train_fit["label"].nunique() < 2:
            train_fit = train
    else:
        train_fit = train
    if session_start_hour is not None and session_end_hour is not None:
        from src.backtest.engine import filter_frame_by_session

        filtered_train = filter_frame_by_session(train_fit, session_start_hour, session_end_hour)
        if len(filtered_train) >= 50 and filtered_train["label"].nunique() >= 2:
            train_fit = filtered_train

    if mode == "ranging":
        regime_mask = is_ranging_regime(train_fit, adx_max=ranging_adx_max)
        ranging_train = train_fit[regime_mask]
        if len(ranging_train) >= 50 and ranging_train["label"].nunique() >= 2:
            train_fit = ranging_train

    model = build_classifier(model_type)
    fit_kwargs = {}
    if recency_half_life_years is not None and float(recency_half_life_years) > 0:
        # For LightGBM & LogisticRegression, class_weight="balanced" is already set on the estimator;
        # for XGBoost (which has no class_weight param), compute_recency_sample_weight applies balancing too.
        normalized_type = model_type.strip().lower()
        sw = compute_recency_sample_weight(
            train_fit["label"],
            timestamps=train_fit["candle_time"] if "candle_time" in train_fit.columns else None,
            recency_half_life_years=recency_half_life_years,
            use_balanced=(normalized_type == "xgboost"),
        )
        fit_kwargs["model__sample_weight"] = sw
    model.fit(train_fit[features], train_fit["label"], **fit_kwargs)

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

    threshold_tuning = None
    effective_threshold = 0.0
    if confidence_threshold is not None and confidence_threshold > 0:
        effective_threshold = float(confidence_threshold)
    elif confidence_threshold == 0.0:
        # Auto-tune on validation set
        val_probs = predict_probabilities(model, validation, features)
        specs = instrument_specs or {}
        threshold_tuning = tune_confidence_threshold(
            validation,
            val_probs,
            point_size=float(specs.get("point_size", 0.01)),
            contract_size=float(specs.get("contract_size", 100.0)),
            spread_points=float(specs.get("spread_points", 20.0)),
            slippage_points=float(specs.get("slippage_points", 5.0)),
            target_atr_multiple=target_atr_multiple,
            stop_atr_multiple=stop_atr_multiple,
            time_horizon=time_horizon,
            session_start_hour=session_start_hour,
            session_end_hour=session_end_hour,
            strategy_mode=mode,
            ranging_adx_max=ranging_adx_max,
        )
        effective_threshold = threshold_tuning["selected_threshold"]

    eff_lookback = (
        float(max_lookback_years)
        if max_lookback_years is not None and float(max_lookback_years) > 0
        else None
    )
    artifact_uri = None
    if artifact_path:
        path = Path(artifact_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": model,
            "model_type": model_type,
            "strategy_mode": mode,
            "ranging_adx_max": float(ranging_adx_max),
            "use_multitf": use_multitf,
            "compact_htf": compact_htf,
            "include_time_features": include_time_features,
            "max_cost_to_stop_ratio": max_cost_to_stop_ratio,
            "max_lookback_years": eff_lookback,
            "confidence_threshold": effective_threshold,
            "target_atr_multiple": target_atr_multiple,
            "stop_atr_multiple": stop_atr_multiple,
            "time_horizon": time_horizon,
            "session_start_hour": session_start_hour,
            "session_end_hour": session_end_hour,
            "feature_columns": features,
            "feature_set_version": "v1-basic-multitf",
            "training_range": [
                train_fit["candle_time"].min().isoformat(),
                train_fit["candle_time"].max().isoformat(),
            ],
        }, path)
        artifact_uri = str(path.resolve())

    result = {
        "artifact_uri": artifact_uri,
        "model_type": model_type,
        "strategy_mode": mode,
        "ranging_adx_max": float(ranging_adx_max),
        "use_multitf": use_multitf,
        "max_lookback_years": eff_lookback,
        "confidence_threshold": effective_threshold,
        "session_start_hour": session_start_hour,
        "session_end_hour": session_end_hour,
        "feature_columns": features,
        "classes": [str(value) for value in model.classes_.tolist()],
        "training_range": [
            train_fit["candle_time"].min().isoformat(),
            train_fit["candle_time"].max().isoformat(),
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
    if threshold_tuning is not None:
        result["threshold_tuning"] = threshold_tuning
    return result


def predict_probabilities(model, df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    probabilities = model.predict_proba(df[feature_columns])
    return pd.DataFrame(probabilities, columns=model.classes_, index=df.index)
