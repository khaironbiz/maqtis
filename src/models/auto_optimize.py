import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.phase4 import get_instrument_specs, rule_baseline
from src.dashboard.repository import get_backtest_reports
from src.db import (
    load_feature_frames,
    persist_backtest_report,
    persist_model_run,
    persist_predictions,
)
from src.features.indicators import add_basic_features
from src.labeling.triple_barrier import add_triple_barrier_labels, chronological_split
from src.models.training import (
    apply_confidence_threshold,
    build_classifier,
    predict_probabilities,
    select_feature_columns,
    train_chronological_baseline,
)


DEFAULT_RR_RATIOS = ("1.5:1", "2:1", "3:1", "4:1")
DEFAULT_MODEL_TYPES = ("lightgbm", "xgboost")
DEFAULT_THRESHOLDS = (0.45, 0.50, 0.55, 0.60)


def parse_rr_ratios(ratios: list[str] | tuple[str, ...]) -> list[tuple[float, float]]:
    parsed: list[tuple[float, float]] = []
    for raw in ratios:
        text = str(raw).strip()
        if ":" in text:
            left, right = text.split(":", 1)
            target_m = float(left.strip())
            stop_m = float(right.strip())
        else:
            target_m = float(text)
            stop_m = 1.0
        if target_m <= 0 or stop_m <= 0:
            raise ValueError(f"Rasio Risk-Reward harus positif: {raw!r}")
        pair = (target_m, stop_m)
        if pair not in parsed:
            parsed.append(pair)
    if not parsed:
        raise ValueError("Pilih minimal satu rasio Risk-Reward.")
    return parsed


def build_candidate_grid(
    rr_ratios: list[str] | tuple[str, ...] = DEFAULT_RR_RATIOS,
    model_types: tuple[str, ...] = DEFAULT_MODEL_TYPES,
) -> tuple[dict, ...]:
    pairs = parse_rr_ratios(rr_ratios)
    return tuple(
        {
            "model_type": model_type,
            "target_atr_multiple": target_m,
            "stop_atr_multiple": stop_m,
        }
        for model_type in model_types
        for target_m, stop_m in pairs
    )


DEFAULT_CANDIDATE_GRID = build_candidate_grid(DEFAULT_RR_RATIOS, DEFAULT_MODEL_TYPES)


@dataclass(frozen=True)
class CandidateResult:
    model_type: str
    target_atr_multiple: float
    stop_atr_multiple: float
    best_threshold: float
    wf_trade_count: int
    wf_net_pnl: float
    wf_profit_factor: float
    wf_win_rate: float
    wf_max_drawdown_pct: float
    wf_expectancy: float
    wf_score: float


def walk_forward_folds(
    df: pd.DataFrame,
    *,
    n_folds: int = 3,
    embargo_rows: int = 16,
    train_val_fraction: float = 0.80,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Create expanding walk-forward (train, val) folds strictly inside the first 80% of data."""
    ordered = df.sort_values("candle_time").reset_index(drop=True)
    pre_test_end = int(len(ordered) * train_val_fraction)
    pre_test = ordered.iloc[:pre_test_end]
    if len(pre_test) < 120:
        return []

    min_train = int(len(pre_test) * 0.50)
    val_window = (len(pre_test) - min_train) // n_folds
    if val_window < 20:
        return []

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for k in range(n_folds):
        split_idx = min_train + k * val_window
        val_start = split_idx + embargo_rows
        val_end = min(split_idx + val_window, len(pre_test))
        train_end = max(0, split_idx - embargo_rows)
        if train_end < 50 or val_end - val_start < 15:
            continue
        folds.append((
            pre_test.iloc[:train_end].copy(),
            pre_test.iloc[val_start:val_end].copy(),
        ))
    return folds


def score_walk_forward(metrics: dict) -> float:
    """Composite walk-forward objective favoring expectancy & PF while penalizing drawdown."""
    trades = int(metrics.get("trade_count", 0))
    if trades < 10:
        return -1e6
    pf = float(metrics.get("profit_factor", 0.0))
    expectancy = float(metrics.get("expectancy", 0.0))
    dd = float(metrics.get("max_drawdown_pct", 100.0))
    return (pf - 1.0) * 100.0 + expectancy * 2.0 - dd * 0.5


def evaluate_candidate_walk_forward(
    labeled_df: pd.DataFrame,
    *,
    model_type: str,
    target_atr_multiple: float,
    stop_atr_multiple: float,
    time_horizon: int,
    use_multitf: bool,
    specs: dict[str, float],
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    n_folds: int = 3,
    embargo_rows: int = 16,
) -> CandidateResult:
    clean = labeled_df.dropna(subset=["label"]).copy()
    features = select_feature_columns(clean, use_multitf=use_multitf)
    folds = walk_forward_folds(clean, n_folds=n_folds, embargo_rows=embargo_rows)
    if not folds or not features:
        return CandidateResult(
            model_type=model_type,
            target_atr_multiple=target_atr_multiple,
            stop_atr_multiple=stop_atr_multiple,
            best_threshold=0.50,
            wf_trade_count=0,
            wf_net_pnl=0.0,
            wf_profit_factor=0.0,
            wf_win_rate=0.0,
            wf_max_drawdown_pct=0.0,
            wf_expectancy=0.0,
            wf_score=-1e6,
        )

    fold_predictions: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for train_fold, val_fold in folds:
        if train_fold["label"].nunique() < 2:
            continue
        clf = build_classifier(model_type)
        clf.fit(train_fold[features], train_fold["label"])
        probs = predict_probabilities(clf, val_fold, features)
        fold_predictions.append((val_fold, probs))

    best_candidate: CandidateResult | None = None
    for threshold in thresholds:
        total_trades = 0
        total_wins = 0
        total_net_pnl = 0.0
        gross_profit = 0.0
        gross_loss = 0.0
        max_dd = 0.0

        for val_fold, probs in fold_predictions:
            signals = pd.DataFrame({
                "candle_time": val_fold["candle_time"].reset_index(drop=True),
                "direction": apply_confidence_threshold(probs, threshold).reset_index(drop=True),
            })
            res = run_backtest(
                val_fold,
                signals,
                point_size=float(specs["point_size"]),
                contract_size=float(specs["contract_size"]),
                spread_points=float(specs["spread_points"]),
                slippage_points=float(specs["slippage_points"]),
                target_atr_multiple=target_atr_multiple,
                stop_atr_multiple=stop_atr_multiple,
                time_horizon=time_horizon,
            )
            m = res["metrics"]
            total_trades += int(m["trade_count"])
            total_wins += int(m["wins"])
            total_net_pnl += float(m["net_pnl"])
            max_dd = max(max_dd, float(m["max_drawdown_pct"]))
            for t in res["trades"]:
                pnl = float(t["net_pnl"])
                if pnl > 0:
                    gross_profit += pnl
                elif pnl < 0:
                    gross_loss += -pnl

        pf = float(gross_profit / gross_loss) if gross_loss > 0 else (2.0 if gross_profit > 0 else 0.0)
        win_rate = float(total_wins / total_trades * 100.0) if total_trades > 0 else 0.0
        expectancy = float(total_net_pnl / total_trades) if total_trades > 0 else 0.0
        agg_metrics = {
            "trade_count": total_trades,
            "net_pnl": total_net_pnl,
            "profit_factor": pf,
            "win_rate": win_rate,
            "max_drawdown_pct": max_dd,
            "expectancy": expectancy,
        }
        score = score_walk_forward(agg_metrics)
        cand = CandidateResult(
            model_type=model_type,
            target_atr_multiple=target_atr_multiple,
            stop_atr_multiple=stop_atr_multiple,
            best_threshold=float(threshold),
            wf_trade_count=total_trades,
            wf_net_pnl=total_net_pnl,
            wf_profit_factor=pf,
            wf_win_rate=win_rate,
            wf_max_drawdown_pct=max_dd,
            wf_expectancy=expectancy,
            wf_score=score,
        )
        if best_candidate is None or cand.wf_score > best_candidate.wf_score:
            best_candidate = cand

    return best_candidate


def decide_promotion(
    challenger_test_metrics: dict,
    champion_record: dict | None,
) -> dict:
    """Champion-Challenger gate: promote only when Challenger improves upon Champion."""
    c_trades = int(challenger_test_metrics.get("trade_count", 0))
    c_pf = float(challenger_test_metrics.get("profit_factor", 0.0))
    c_pnl = float(challenger_test_metrics.get("net_pnl", 0.0))
    c_dd = float(challenger_test_metrics.get("max_drawdown_pct", 100.0))

    if c_trades < 10:
        return {
            "decision": "REJECTED",
            "status": "DEVELOPMENT",
            "reason": f"Jumlah transaksi test terlalu sedikit ({c_trades} < 10).",
        }

    if champion_record is None:
        if c_pf >= 1.0 and c_pnl > 0:
            return {
                "decision": "PROMOTED",
                "status": "VALIDATED",
                "reason": f"Belum ada champion sebelumnya dan challenger positif (PF {c_pf:.3f}, PnL {c_pnl:+.2f}).",
            }
        return {
            "decision": "REJECTED",
            "status": "DEVELOPMENT",
            "reason": f"Belum ada champion sebelumnya, tetapi challenger masih negatif (PF {c_pf:.3f}, PnL {c_pnl:+.2f}).",
        }

    champ_metrics = champion_record.get("model_metrics") or {}
    champ_pf = float(champ_metrics.get("profit_factor", 0.0))
    champ_pnl = float(champ_metrics.get("net_pnl", 0.0))
    champ_dd = float(champ_metrics.get("max_drawdown_pct", 100.0))

    beats_pf = c_pf > champ_pf
    beats_pnl = c_pnl > champ_pnl
    dd_acceptable = c_dd <= max(champ_dd * 1.25, 15.0)

    if beats_pf and beats_pnl and dd_acceptable:
        return {
            "decision": "PROMOTED",
            "status": "VALIDATED",
            "reason": (
                f"Challenger mengungguli Champion ({champion_record.get('model_version')}): "
                f"PF {champ_pf:.3f} -> {c_pf:.3f}, PnL {champ_pnl:+.2f} -> {c_pnl:+.2f}, DD {c_dd:.2f}%."
            ),
        }
    return {
        "decision": "REJECTED",
        "status": "DEVELOPMENT",
        "reason": (
            f"Challenger belum mengungguli Champion ({champion_record.get('model_version')}, "
            f"PF {champ_pf:.3f}, PnL {champ_pnl:+.2f}) — hasil challenger: PF {c_pf:.3f}, PnL {c_pnl:+.2f}, DD {c_dd:.2f}%."
        ),
    }


def _select_current_champion(records: list[dict]) -> dict | None:
    if not records:
        return None
    valid = [r for r in records if int((r.get("model_metrics") or {}).get("trade_count", 0)) >= 10]
    pool = valid or records
    return max(
        pool,
        key=lambda r: (
            float((r.get("model_metrics") or {}).get("profit_factor", 0.0)),
            float((r.get("model_metrics") or {}).get("net_pnl", -1e9)),
        ),
    )


def run_auto_optimize(
    *,
    instrument: str,
    timeframe: str,
    feature_set_version: str = "v1-basic-multitf",
    time_horizon: int = 16,
    use_multitf: bool = True,
    store: bool = True,
    candidate_grid: tuple[dict, ...] = DEFAULT_CANDIDATE_GRID,
) -> dict:
    frame = load_feature_frames(instrument, timeframe, feature_set_version)
    if frame.empty:
        return {"error": "No candle or feature rows found", "instrument": instrument, "timeframe": timeframe}
    if "atr_pct" not in frame.columns or "atr_14" not in frame.columns:
        frame = add_basic_features(frame)

    specs = get_instrument_specs(instrument)
    candidates: list[CandidateResult] = []
    labeled_cache: dict[tuple[float, float], pd.DataFrame] = {}

    for spec in candidate_grid:
        target_m = float(spec["target_atr_multiple"])
        stop_m = float(spec["stop_atr_multiple"])
        key = (target_m, stop_m)
        if key not in labeled_cache:
            labeled_cache[key] = add_triple_barrier_labels(
                frame,
                target_atr_multiple=target_m,
                stop_atr_multiple=stop_m,
                time_horizon=time_horizon,
            )
        cand = evaluate_candidate_walk_forward(
            labeled_cache[key],
            model_type=str(spec["model_type"]),
            target_atr_multiple=target_m,
            stop_atr_multiple=stop_m,
            time_horizon=time_horizon,
            use_multitf=use_multitf,
            specs=specs,
        )
        candidates.append(cand)

    candidates_sorted = sorted(candidates, key=lambda c: c.wf_score, reverse=True)
    winner = candidates_sorted[0]

    timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    model_version = f"auto-{winner.model_type}-{timestamp_tag}"
    artifact_path = Path("artifacts") / f"{instrument}_{timeframe}_{model_version}.joblib"
    report_path = Path("artifacts") / f"phase4-report-{instrument.lower()}-{timeframe.lower()}-{model_version}.json"

    winner_labeled = labeled_cache[(winner.target_atr_multiple, winner.stop_atr_multiple)]
    training = train_chronological_baseline(
        winner_labeled,
        artifact_path=artifact_path,
        model_type=winner.model_type,
        use_multitf=use_multitf,
        confidence_threshold=winner.best_threshold,
        instrument_specs=specs,
        target_atr_multiple=winner.target_atr_multiple,
        stop_atr_multiple=winner.stop_atr_multiple,
        time_horizon=time_horizon,
    )

    # Evaluate Challenger strictly out-of-sample on final 20% Test split
    payload = joblib.load(artifact_path)
    model = payload["model"]
    features = payload["feature_columns"]
    splits = chronological_split(winner_labeled.dropna(subset=["label"]), embargo_rows=16)
    test = splits["test"].copy()
    test_clean = test.dropna(subset=features, how="all").copy()
    probs = predict_probabilities(model, test_clean, features)
    test_clean["direction"] = apply_confidence_threshold(probs, winner.best_threshold).values

    model_bt = run_backtest(
        frame,
        test_clean,
        contract_size=specs["contract_size"],
        spread_points=specs["spread_points"],
        slippage_points=specs["slippage_points"],
        point_size=specs["point_size"],
        target_atr_multiple=winner.target_atr_multiple,
        stop_atr_multiple=winner.stop_atr_multiple,
        time_horizon=time_horizon,
    )
    rule_bt = run_backtest(
        frame,
        rule_baseline(test),
        contract_size=specs["contract_size"],
        spread_points=specs["spread_points"],
        slippage_points=specs["slippage_points"],
        point_size=specs["point_size"],
        target_atr_multiple=winner.target_atr_multiple,
        stop_atr_multiple=winner.stop_atr_multiple,
        time_horizon=time_horizon,
    )

    existing_reports = get_backtest_reports(instrument, timeframe)
    champion = _select_current_champion(existing_reports)
    verdict = decide_promotion(model_bt["metrics"], champion)

    phase4_report = {
        "instrument": instrument,
        "timeframe": timeframe,
        "model_type": winner.model_type,
        "use_multitf": use_multitf,
        "confidence_threshold": winner.best_threshold,
        "promotion": verdict,
        "test_range": [
            test["candle_time"].min().isoformat(),
            test["candle_time"].max().isoformat(),
        ],
        "assumptions": {
            "initial_equity": 10000.0,
            "spread_points": specs["spread_points"],
            "commission_per_contract": 0.0,
            "swap_per_contract_per_day": 0.0,
            "slippage_points": specs["slippage_points"],
            "contract_size": specs["contract_size"],
            "volume": 0.01,
            "point_size": specs["point_size"],
            "target_atr_multiple": winner.target_atr_multiple,
            "stop_atr_multiple": winner.stop_atr_multiple,
            "confidence_threshold": winner.best_threshold,
            "intrabar_rule": "If stop and target are both touched, stop is filled first",
        },
        "model_backtest": model_bt,
        "rule_baseline_backtest": rule_bt,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(phase4_report, indent=2, default=str), encoding="utf-8")

    stored_model_id = None
    stored_report_id = None
    if store:
        stored_model_id = persist_model_run(
            instrument_code=instrument,
            timeframe=timeframe,
            feature_set_version=feature_set_version,
            model_name=f"auto_{winner.model_type}",
            model_version=model_version,
            artifact_uri=training["artifact_uri"],
            training_start=pd.Timestamp(training["training_range"][0]).to_pydatetime(),
            training_end=pd.Timestamp(training["training_range"][1]).to_pydatetime(),
            validation_metrics={
                "model_type": winner.model_type,
                "use_multitf": use_multitf,
                "confidence_threshold": winner.best_threshold,
                "walk_forward": asdict(winner),
                "promotion": verdict,
                "validation": training["validation_metrics"],
                "test": training["test_metrics"],
            },
            status=verdict["status"],
        )
        for col in probs.columns:
            test_clean[f"probability_{col}"] = probs[col].values
        test_clean["predicted_label"] = test_clean["direction"]
        test_clean["barrier_hit"] = test_clean["barrier_hit"].astype(object)
        persist_predictions(stored_model_id, instrument, timeframe, test_clean)

        stored_report_id = persist_backtest_report(
            instrument_code=instrument,
            timeframe=timeframe,
            report_path=str(report_path).replace("\\", "/"),
            model_version=model_version,
            model_type=winner.model_type,
            use_multitf=use_multitf,
            confidence_threshold=winner.best_threshold,
            test_start=test["candle_time"].min().to_pydatetime(),
            test_end=test["candle_time"].max().to_pydatetime(),
            assumptions=phase4_report["assumptions"],
            model_metrics=model_bt["metrics"],
            rule_metrics=rule_bt["metrics"],
        )

    summary = {
        "instrument": instrument,
        "timeframe": timeframe,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "winner": asdict(winner),
        "candidates": [asdict(c) for c in candidates_sorted],
        "champion_before": (
            {
                "model_version": champion.get("model_version"),
                "model_type": champion.get("model_type"),
                "metrics": champion.get("model_metrics"),
            }
            if champion
            else None
        ),
        "challenger_test_metrics": model_bt["metrics"],
        "rule_test_metrics": rule_bt["metrics"],
        "promotion": verdict,
        "artifact_path": str(artifact_path).replace("\\", "/"),
        "report_path": str(report_path).replace("\\", "/"),
        "stored_model_id": stored_model_id,
        "stored_report_id": stored_report_id,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="MAQTIS Walk-Forward Auto-Tuning & Champion-Challenger")
    parser.add_argument("--instrument", default="XAUUSD")
    parser.add_argument("--timeframe", default="H4")
    parser.add_argument("--feature-set-version", default="v1-basic-multitf")
    parser.add_argument("--time-horizon", type=int, default=24)
    parser.add_argument(
        "--rr-ratios",
        nargs="+",
        default=list(DEFAULT_RR_RATIOS),
        help="Risk-reward TP:SL ATR ratios to evaluate, e.g. 1.5:1 2:1 3:1 4:1",
    )
    parser.add_argument("--use-multitf", action="store_true")
    parser.add_argument("--store", action="store_true")
    parser.add_argument("--report", help="Optional path for summary JSON")
    args = parser.parse_args()

    grid = build_candidate_grid(args.rr_ratios)
    summary = run_auto_optimize(
        instrument=args.instrument,
        timeframe=args.timeframe,
        feature_set_version=args.feature_set_version,
        time_horizon=args.time_horizon,
        use_multitf=args.use_multitf,
        store=args.store,
        candidate_grid=grid,
    )
    text = json.dumps(summary, indent=2, default=str)
    print(text)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
