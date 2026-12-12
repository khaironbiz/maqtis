import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.backtest.engine import (
    DEFAULT_INTRADAY_SESSION_HOURS,
    DEFAULT_RANGING_SESSION_HOURS,
    default_session_hours,
    filter_frame_by_session,
    is_fx_pair,
    run_backtest,
)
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
from src.models.naming import build_model_version
from src.models.ranging import (
    DEFAULT_RANGING_ADX_MAX,
    DEFAULT_RANGING_RR_RATIOS,
    VALID_STRATEGY_MODES,
    apply_ranging_regime_filter,
    ensure_ranging_features,
    is_ranging_regime,
    normalize_strategy_mode,
    ranging_rule_baseline,
)
from src.models.training import (
    apply_confidence_threshold,
    build_classifier,
    compute_recency_sample_weight,
    filter_lookback_window,
    predict_probabilities,
    select_feature_columns,
    train_chronological_baseline,
)


DEFAULT_RR_RATIOS = ("1.5:1", "2:1", "3:1", "4:1")
DEFAULT_FX_RR_RATIOS = ("1.2:1", "1.5:1", "2:1", "2.5:1", "3:1")
DEFAULT_MODEL_TYPES = ("lightgbm", "xgboost")
DEFAULT_THRESHOLDS = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)
DEFAULT_MAX_LOOKBACK_YEARS = 0.0
DEFAULT_RECENCY_HALF_LIFE_YEARS = 3.0
DEFAULT_MIN_WF_TRADES = 50


def default_rr_ratios_for_instrument(
    instrument: str | None,
    strategy_mode: str = "trend",
) -> tuple[str, ...]:
    mode = normalize_strategy_mode(strategy_mode)
    if mode == "ranging":
        return DEFAULT_RANGING_RR_RATIOS
    if is_fx_pair(instrument):
        return DEFAULT_FX_RR_RATIOS
    return DEFAULT_RR_RATIOS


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


def score_walk_forward(
    metrics: dict,
    *,
    min_trades: int = DEFAULT_MIN_WF_TRADES,
    fold_pnls: list[float] | None = None,
    fold_trades: list[int] | None = None,
) -> float:
    """Composite walk-forward objective using z-score profit efficiency and fold consistency."""
    trades = int(metrics.get("trade_count", 0))
    eff_min_trades = max(int(min_trades), 80) if fold_trades is not None else int(min_trades)
    if trades < eff_min_trades:
        return -1e6
    if fold_trades is not None and len(fold_trades) >= 2:
        active_folds = sum(1 for t in fold_trades if int(t) >= 15)
        if active_folds < max(2, len(fold_trades) - 1):
            return -1e6
    pf = float(metrics.get("profit_factor", 0.0))
    expectancy = float(metrics.get("expectancy", 0.0))
    dd = float(metrics.get("max_drawdown_pct", 100.0))
    # Normalized profit efficiency (pf - 1) / (pf + 1) in [-1, 1] scaled by sqrt(trades)
    # acts as a statistical z-score of edge, preventing low-trade high-R:R outliers from
    # dominating robust 150-300+ trade candidates.
    efficiency = (pf - 1.0) / (pf + 1.0) if (pf + 1.0) > 0 else -1.0
    z_edge = efficiency * math.sqrt(trades) * 15.0
    shrinkage = trades / (trades + 100.0)
    exp_term = expectancy * 2.0 * shrinkage
    base_score = z_edge + exp_term
    if base_score <= 0:
        return base_score - dd * 2.0
    consistency = 1.0
    if fold_pnls is not None and len(fold_pnls) > 0:
        pos_ratio = sum(1 for p in fold_pnls if float(p) > 0.0) / len(fold_pnls)
        consistency = 0.5 + 0.5 * pos_ratio
    return base_score * consistency - dd * 3.0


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
    session_start_hour: int | None = None,
    session_end_hour: int | None = None,
    strategy_mode: str = "trend",
    ranging_adx_max: float = DEFAULT_RANGING_ADX_MAX,
    compact_htf: bool = True,
    include_time_features: bool = True,
    max_cost_to_stop_ratio: float | None = None,
    recency_half_life_years: float | None = DEFAULT_RECENCY_HALF_LIFE_YEARS,
) -> CandidateResult:
    mode = normalize_strategy_mode(strategy_mode)
    clean = labeled_df.dropna(subset=["label"]).copy()
    if mode == "ranging":
        clean = ensure_ranging_features(clean)
    features = select_feature_columns(
        clean,
        use_multitf=use_multitf,
        strategy_mode=mode,
        compact_htf=compact_htf,
        include_time_features=include_time_features,
    )
    eff_embargo = max(int(embargo_rows), int(time_horizon))
    folds = walk_forward_folds(clean, n_folds=n_folds, embargo_rows=eff_embargo)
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
        fit_fold = train_fold
        if session_start_hour is not None and session_end_hour is not None:
            filtered = filter_frame_by_session(fit_fold, session_start_hour, session_end_hour)
            if len(filtered) >= 50 and filtered["label"].nunique() >= 2:
                fit_fold = filtered
        if mode == "ranging":
            regime_mask = is_ranging_regime(fit_fold, adx_max=ranging_adx_max)
            ranging_fold = fit_fold[regime_mask]
            if len(ranging_fold) >= 50 and ranging_fold["label"].nunique() >= 2:
                fit_fold = ranging_fold
        if fit_fold["label"].nunique() < 2:
            continue
        clf = build_classifier(model_type)
        fit_kwargs = {}
        if recency_half_life_years is not None and float(recency_half_life_years) > 0:
            normalized_type = model_type.strip().lower()
            sw = compute_recency_sample_weight(
                fit_fold["label"],
                timestamps=fit_fold["candle_time"] if "candle_time" in fit_fold.columns else None,
                recency_half_life_years=recency_half_life_years,
                use_balanced=(normalized_type == "xgboost"),
            )
            fit_kwargs["model__sample_weight"] = sw
        clf.fit(fit_fold[features], fit_fold["label"], **fit_kwargs)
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
        fold_pnls: list[float] = []
        fold_trades: list[int] = []

        for val_fold, probs in fold_predictions:
            directions = apply_confidence_threshold(probs, threshold)
            if mode == "ranging":
                directions = apply_ranging_regime_filter(directions, val_fold, adx_max=ranging_adx_max)
            signals = pd.DataFrame({
                "candle_time": val_fold["candle_time"].reset_index(drop=True),
                "direction": directions.reset_index(drop=True),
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
                session_start_hour=session_start_hour,
                session_end_hour=session_end_hour,
                max_cost_to_stop_ratio=max_cost_to_stop_ratio,
            )
            m = res["metrics"]
            f_trades = int(m["trade_count"])
            f_pnl = float(m["net_pnl"])
            total_trades += f_trades
            total_wins += int(m["wins"])
            total_net_pnl += f_pnl
            fold_trades.append(f_trades)
            fold_pnls.append(f_pnl)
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
        score = score_walk_forward(
            agg_metrics,
            fold_pnls=fold_pnls,
            fold_trades=fold_trades,
        )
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
    compact_htf: bool = True,
    include_time_features: bool = True,
    max_cost_to_stop_ratio: float | None = None,
    store: bool = True,
    candidate_grid: tuple[dict, ...] | None = None,
    session_start_hour: int | None = None,
    session_end_hour: int | None = None,
    use_session_filter: bool | None = None,
    session_mode: str | None = None,
    strategy_mode: str = "trend",
    ranging_adx_max: float = DEFAULT_RANGING_ADX_MAX,
    max_lookback_years: float | None = DEFAULT_MAX_LOOKBACK_YEARS,
    recency_half_life_years: float | None = DEFAULT_RECENCY_HALF_LIFE_YEARS,
    use_friction_labels: bool = True,
) -> dict:
    mode = normalize_strategy_mode(strategy_mode)
    frame = load_feature_frames(instrument, timeframe, feature_set_version)
    if frame.empty:
        return {"error": "No candle or feature rows found", "instrument": instrument, "timeframe": timeframe}
    if "atr_pct" not in frame.columns or "atr_14" not in frame.columns:
        frame = add_basic_features(frame)
    if mode == "ranging":
        frame = ensure_ranging_features(frame)
    eff_lookback = (
        float(max_lookback_years)
        if max_lookback_years is not None and float(max_lookback_years) > 0
        else None
    )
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

    eff_grid = candidate_grid or build_candidate_grid(default_rr_ratios_for_instrument(instrument, mode))
    specs = get_instrument_specs(instrument)
    entry_cost_price = (
        (float(specs["spread_points"]) / 2.0 + float(specs["slippage_points"])) * float(specs["point_size"])
        if use_friction_labels
        else 0.0
    )
    candidates: list[CandidateResult] = []
    labeled_cache: dict[tuple[float, float], pd.DataFrame] = {}

    for spec in eff_grid:
        target_m = float(spec["target_atr_multiple"])
        stop_m = float(spec["stop_atr_multiple"])
        key = (target_m, stop_m)
        if key not in labeled_cache:
            labeled_cache[key] = add_triple_barrier_labels(
                frame,
                target_atr_multiple=target_m,
                stop_atr_multiple=stop_m,
                time_horizon=time_horizon,
                entry_cost_price=entry_cost_price,
            )
        cand = evaluate_candidate_walk_forward(
            labeled_cache[key],
            model_type=str(spec["model_type"]),
            target_atr_multiple=target_m,
            stop_atr_multiple=stop_m,
            time_horizon=time_horizon,
            use_multitf=use_multitf,
            compact_htf=compact_htf,
            include_time_features=include_time_features,
            max_cost_to_stop_ratio=max_cost_to_stop_ratio,
            specs=specs,
            session_start_hour=eff_session_start,
            session_end_hour=eff_session_end,
            strategy_mode=mode,
            ranging_adx_max=ranging_adx_max,
            recency_half_life_years=recency_half_life_years,
        )
        candidates.append(cand)

    candidates_sorted = sorted(candidates, key=lambda c: c.wf_score, reverse=True)
    winner = candidates_sorted[0]

    model_version = build_model_version(
        instrument=instrument,
        strategy_mode=mode,
        timeframe=timeframe,
        model_type=winner.model_type,
        session_mode=session_mode,
        use_session_filter=use_session_filter,
        session_start_hour=session_start_hour,
        session_end_hour=session_end_hour,
    )
    artifact_path = Path("artifacts") / f"{instrument}_{timeframe}_{model_version}.joblib"
    report_path = Path("artifacts") / f"phase4-report-{instrument.lower()}-{timeframe.lower()}-{model_version}.json"

    winner_labeled = labeled_cache[(winner.target_atr_multiple, winner.stop_atr_multiple)]
    training = train_chronological_baseline(
        winner_labeled,
        artifact_path=artifact_path,
        model_type=winner.model_type,
        use_multitf=use_multitf,
        compact_htf=compact_htf,
        include_time_features=include_time_features,
        max_cost_to_stop_ratio=max_cost_to_stop_ratio,
        confidence_threshold=winner.best_threshold,
        instrument_specs=specs,
        target_atr_multiple=winner.target_atr_multiple,
        stop_atr_multiple=winner.stop_atr_multiple,
        time_horizon=time_horizon,
        session_start_hour=eff_session_start,
        session_end_hour=eff_session_end,
        strategy_mode=mode,
        ranging_adx_max=ranging_adx_max,
        max_lookback_years=eff_lookback,
        recency_half_life_years=recency_half_life_years,
        refit_on_train_val=True,
    )

    # Evaluate Challenger strictly out-of-sample on final 20% Test split
    payload = joblib.load(artifact_path)
    model = payload["model"]
    features = payload["feature_columns"]
    eff_embargo = max(16, int(time_horizon))
    splits = chronological_split(winner_labeled.dropna(subset=["label"]), embargo_rows=eff_embargo)
    test = splits["test"].copy()
    test_clean = test.dropna(subset=features, how="all").copy()
    probs = predict_probabilities(model, test_clean, features)
    pred_series = apply_confidence_threshold(probs, winner.best_threshold)
    if mode == "ranging":
        pred_series = apply_ranging_regime_filter(pred_series, test_clean, adx_max=ranging_adx_max)
    test_clean["direction"] = pred_series.values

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
        session_start_hour=eff_session_start,
        session_end_hour=eff_session_end,
        max_cost_to_stop_ratio=max_cost_to_stop_ratio,
    )
    rule_signals = (
        ranging_rule_baseline(test, adx_max=ranging_adx_max)
        if mode == "ranging"
        else rule_baseline(test)
    )
    rule_bt = run_backtest(
        frame,
        rule_signals,
        contract_size=specs["contract_size"],
        spread_points=specs["spread_points"],
        slippage_points=specs["slippage_points"],
        point_size=specs["point_size"],
        target_atr_multiple=winner.target_atr_multiple,
        stop_atr_multiple=winner.stop_atr_multiple,
        time_horizon=time_horizon,
        session_start_hour=eff_session_start,
        session_end_hour=eff_session_end,
        max_cost_to_stop_ratio=max_cost_to_stop_ratio,
    )

    existing_reports = get_backtest_reports(instrument, timeframe)
    champion = _select_current_champion(existing_reports)
    verdict = decide_promotion(model_bt["metrics"], champion)

    phase4_report = {
        "instrument": instrument,
        "timeframe": timeframe,
        "model_type": winner.model_type,
        "strategy_mode": mode,
        "ranging_adx_max": float(ranging_adx_max) if mode == "ranging" else None,
        "use_multitf": use_multitf,
        "max_lookback_years": eff_lookback,
        "confidence_threshold": winner.best_threshold,
        "promotion": verdict,
        "test_range": [
            test["candle_time"].min().isoformat(),
            test["candle_time"].max().isoformat(),
        ],
        "assumptions": {
            "initial_equity": 10000.0,
            "strategy_mode": mode,
            "ranging_adx_max": float(ranging_adx_max) if mode == "ranging" else None,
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
            "session_start_hour": eff_session_start,
            "session_end_hour": eff_session_end,
            "max_cost_to_stop_ratio": max_cost_to_stop_ratio,
            "max_lookback_years": eff_lookback,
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
        mode_prefix = "rng" if mode == "ranging" else "auto"
        stored_model_id = persist_model_run(
            instrument_code=instrument,
            timeframe=timeframe,
            feature_set_version=feature_set_version,
            model_name=f"{mode_prefix.replace('-', '_')}_{winner.model_type}",
            model_version=model_version,
            artifact_uri=training["artifact_uri"],
            training_start=pd.Timestamp(training["training_range"][0]).to_pydatetime(),
            training_end=pd.Timestamp(training["training_range"][1]).to_pydatetime(),
            validation_metrics={
                "model_type": winner.model_type,
                "strategy_mode": mode,
                "ranging_adx_max": float(ranging_adx_max) if mode == "ranging" else None,
                "use_multitf": use_multitf,
                "max_lookback_years": eff_lookback,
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
        "strategy_mode": mode,
        "ranging_adx_max": float(ranging_adx_max) if mode == "ranging" else None,
        "max_lookback_years": eff_lookback,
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
        default=None,
        help="Risk-reward TP:SL ATR ratios to evaluate, e.g. 1.2:1 1.5:1 2:1 3:1",
    )
    parser.add_argument("--use-multitf", action="store_true")
    parser.add_argument("--full-htf", action="store_true", help="Use all HTF features instead of compact HTF regime features")
    parser.add_argument("--no-time-features", action="store_true", help="Exclude hour_sin/hour_cos to reduce time-of-day overfitting")
    parser.add_argument(
        "--max-cost-to-stop-ratio",
        type=float,
        default=0.0,
        help="Skip entries where (spread+slippage)/SL_distance exceeds this ratio (e.g. 0.025 = 2.5%%; 0 = disabled)",
    )
    parser.add_argument(
        "--max-lookback-years",
        type=float,
        default=DEFAULT_MAX_LOOKBACK_YEARS,
        help="Limit historical training window to N recent years (0 = all history)",
    )
    parser.add_argument(
        "--recency-half-life-years",
        type=float,
        default=DEFAULT_RECENCY_HALF_LIFE_YEARS,
        help="Exponential recency decay half-life in years (0 = uniform weights)",
    )
    parser.add_argument("--no-friction-labels", action="store_true", help="Disable spread/slippage cost shift in triple-barrier labeling")
    parser.add_argument("--session-start-hour", type=int, default=None, help="UTC start hour (inclusive) for session filter")
    parser.add_argument("--session-end-hour", type=int, default=None, help="UTC end hour (exclusive) for session filter")
    parser.add_argument("--no-session-filter", action="store_true", help="Disable default session filter for M15/M30")
    parser.add_argument(
        "--session-mode",
        choices=("auto", "custom", "24h"),
        default=None,
        help="Explicit session period mode for model naming (auto=1, custom=2, 24h=3)",
    )
    parser.add_argument("--strategy-mode", choices=VALID_STRATEGY_MODES, default="trend")
    parser.add_argument("--ranging-adx-max", type=float, default=DEFAULT_RANGING_ADX_MAX)
    parser.add_argument("--store", action="store_true")
    parser.add_argument("--report", help="Optional path for summary JSON")
    args = parser.parse_args()

    rr_list = args.rr_ratios if args.rr_ratios else default_rr_ratios_for_instrument(args.instrument, args.strategy_mode)
    grid = build_candidate_grid(rr_list)
    summary = run_auto_optimize(
        instrument=args.instrument,
        timeframe=args.timeframe,
        feature_set_version=args.feature_set_version,
        time_horizon=args.time_horizon,
        use_multitf=args.use_multitf,
        compact_htf=(not args.full_htf),
        include_time_features=(not args.no_time_features),
        max_cost_to_stop_ratio=(args.max_cost_to_stop_ratio if args.max_cost_to_stop_ratio > 0 else None),
        store=args.store,
        candidate_grid=grid,
        session_start_hour=args.session_start_hour,
        session_end_hour=args.session_end_hour,
        use_session_filter=(False if args.no_session_filter else None),
        session_mode=args.session_mode,
        strategy_mode=args.strategy_mode,
        ranging_adx_max=args.ranging_adx_max,
        max_lookback_years=(args.max_lookback_years if args.max_lookback_years > 0 else None),
        recency_half_life_years=(args.recency_half_life_years if args.recency_half_life_years > 0 else None),
        use_friction_labels=(not args.no_friction_labels),
    )
    text = json.dumps(summary, indent=2, default=str)
    print(text)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
