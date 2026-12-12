import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.backtest.engine import (
    DEFAULT_INTRADAY_SESSION_HOURS,
    DEFAULT_RANGING_SESSION_HOURS,
    default_session_hours,
    run_backtest,
)
from src.db import load_feature_frames, persist_backtest_report
from src.labeling.triple_barrier import chronological_split
from src.models.ranging import (
    DEFAULT_RANGING_ADX_MAX,
    apply_ranging_regime_filter,
    ensure_ranging_features,
    normalize_strategy_mode,
    ranging_rule_baseline,
)
from src.models.training import (
    apply_confidence_threshold,
    filter_lookback_window,
    predict_probabilities,
)


INSTRUMENT_SPECS: dict[str, dict[str, float]] = {
    "XAUUSD": {
        "point_size": 0.01,
        "contract_size": 100.0,
        "spread_points": 20.0,
        "slippage_points": 5.0,
    },
    "EURUSD": {
        "point_size": 0.00001,
        "contract_size": 100000.0,
        "spread_points": 12.0,
        "slippage_points": 3.0,
    },
    "GBPUSD": {
        "point_size": 0.00001,
        "contract_size": 100000.0,
        "spread_points": 15.0,
        "slippage_points": 3.0,
    },
    "USDJPY": {
        "point_size": 0.001,
        "contract_size": 100000.0,
        "spread_points": 15.0,
        "slippage_points": 3.0,
    },
    "NASDAQ": {
        "point_size": 0.01,
        "contract_size": 1.0,
        "spread_points": 150.0,
        "slippage_points": 20.0,
    },
    "NAS100": {
        "point_size": 0.01,
        "contract_size": 1.0,
        "spread_points": 150.0,
        "slippage_points": 20.0,
    },
}


def get_instrument_specs(instrument: str) -> dict[str, float]:
    code = instrument.strip().upper()
    if code in INSTRUMENT_SPECS:
        return dict(INSTRUMENT_SPECS[code])
    if len(code) == 6 and code.endswith("JPY"):
        return {"point_size": 0.001, "contract_size": 100000.0, "spread_points": 15.0, "slippage_points": 3.0}
    if len(code) == 6 and code.isalpha():
        return {"point_size": 0.00001, "contract_size": 100000.0, "spread_points": 15.0, "slippage_points": 3.0}
    return {"point_size": 0.01, "contract_size": 100.0, "spread_points": 20.0, "slippage_points": 5.0}


def rule_baseline(df: pd.DataFrame) -> pd.DataFrame:
    if "ema_slope_20" not in df.columns:
        df = df.copy()
        df["ema_slope_20"] = 0.0
    return pd.DataFrame({
        "candle_time": df["candle_time"],
        "direction": df["ema_slope_20"].apply(
            lambda value: "BUY" if value > 0 else "SELL" if value < 0 else "FLAT"
        ),
    })


def run_phase4(
    instrument: str,
    timeframe: str,
    feature_set_version: str,
    model_path: str,
    initial_equity: float = 10000.0,
    spread_points: float | None = None,
    commission_per_contract: float = 0.0,
    swap_per_contract_per_day: float = 0.0,
    slippage_points: float | None = None,
    point_size: float | None = None,
    contract_size: float | None = None,
    confidence_threshold: float | None = None,
    session_start_hour: int | None = None,
    session_end_hour: int | None = None,
    use_session_filter: bool | None = None,
    max_lookback_years: float | None = None,
) -> dict:
    df = load_feature_frames(instrument, timeframe, feature_set_version)
    if df.empty:
        return {"error": "No candle or feature rows found", "instrument": instrument}

    specs = get_instrument_specs(instrument)
    eff_point_size = float(point_size if point_size is not None else specs["point_size"])
    eff_contract_size = float(contract_size if contract_size is not None else specs["contract_size"])
    eff_spread = float(spread_points if spread_points is not None else specs["spread_points"])
    eff_slippage = float(slippage_points if slippage_points is not None else specs["slippage_points"])

    model_payload = joblib.load(model_path)
    model = model_payload["model"]
    features = model_payload["feature_columns"]
    strategy_mode = normalize_strategy_mode(model_payload.get("strategy_mode", "trend"))
    ranging_adx_max = float(model_payload.get("ranging_adx_max", DEFAULT_RANGING_ADX_MAX) or DEFAULT_RANGING_ADX_MAX)
    saved_threshold = float(model_payload.get("confidence_threshold", 0.0) or 0.0)
    eff_threshold = (
        float(confidence_threshold)
        if confidence_threshold is not None and confidence_threshold > 0
        else saved_threshold
    )
    target_atr_mult = float(model_payload.get("target_atr_multiple", 2.0) or 2.0)
    stop_atr_mult = float(model_payload.get("stop_atr_multiple", 1.0) or 1.0)
    time_horizon = int(model_payload.get("time_horizon", 16) or 16)
    max_cost_to_stop_ratio = model_payload.get("max_cost_to_stop_ratio")
    eff_lookback = (
        float(max_lookback_years)
        if max_lookback_years is not None and float(max_lookback_years) > 0
        else model_payload.get("max_lookback_years")
    )
    eff_embargo = max(16, int(time_horizon))

    if eff_lookback is not None and float(eff_lookback) > 0:
        df = filter_lookback_window(df, max_lookback_years=float(eff_lookback))
    if strategy_mode == "ranging":
        df = ensure_ranging_features(df)
    splits = chronological_split(df.dropna(subset=["candle_time"]).copy(), embargo_rows=eff_embargo)
    test = splits["test"].copy()

    if use_session_filter is False:
        eff_session_start, eff_session_end = None, None
    elif session_start_hour is not None and session_end_hour is not None:
        eff_session_start, eff_session_end = int(session_start_hour), int(session_end_hour)
    elif use_session_filter is True:
        eff_session_start, eff_session_end = (
            DEFAULT_RANGING_SESSION_HOURS if strategy_mode == "ranging" else DEFAULT_INTRADAY_SESSION_HOURS
        )
    elif "session_start_hour" in model_payload or "session_end_hour" in model_payload:
        eff_session_start = model_payload.get("session_start_hour")
        eff_session_end = model_payload.get("session_end_hour")
    else:
        eff_session_start, eff_session_end = default_session_hours(timeframe, strategy_mode, instrument=instrument)

    test_clean = test.dropna(subset=features, how="all").copy()
    probabilities = predict_probabilities(model, test_clean, features)
    if eff_threshold > 0:
        pred_series = apply_confidence_threshold(probabilities, eff_threshold)
    else:
        pred_series = pd.Series(model.predict(test_clean[features]), index=test_clean.index)
    if strategy_mode == "ranging":
        pred_series = apply_ranging_regime_filter(pred_series, test_clean, adx_max=ranging_adx_max)
    test_clean["direction"] = pred_series.values

    model_result = run_backtest(
        df,
        test_clean,
        initial_equity=initial_equity,
        contract_size=eff_contract_size,
        spread_points=eff_spread,
        commission_per_contract=commission_per_contract,
        swap_per_contract_per_day=swap_per_contract_per_day,
        slippage_points=eff_slippage,
        point_size=eff_point_size,
        target_atr_multiple=target_atr_mult,
        stop_atr_multiple=stop_atr_mult,
        time_horizon=time_horizon,
        session_start_hour=eff_session_start,
        session_end_hour=eff_session_end,
        max_cost_to_stop_ratio=max_cost_to_stop_ratio,
    )
    if strategy_mode == "ranging":
        rule_signals = ranging_rule_baseline(test, adx_max=ranging_adx_max)
    else:
        rule_signals = rule_baseline(test)
    rule_result = run_backtest(
        df,
        rule_signals,
        initial_equity=initial_equity,
        contract_size=eff_contract_size,
        spread_points=eff_spread,
        commission_per_contract=commission_per_contract,
        swap_per_contract_per_day=swap_per_contract_per_day,
        slippage_points=eff_slippage,
        point_size=eff_point_size,
        target_atr_multiple=target_atr_mult,
        stop_atr_multiple=stop_atr_mult,
        time_horizon=time_horizon,
        session_start_hour=eff_session_start,
        session_end_hour=eff_session_end,
        max_cost_to_stop_ratio=max_cost_to_stop_ratio,
    )

    return {
        "instrument": instrument,
        "timeframe": timeframe,
        "model_type": model_payload.get("model_type", "logistic"),
        "strategy_mode": strategy_mode,
        "ranging_adx_max": ranging_adx_max if strategy_mode == "ranging" else None,
        "use_multitf": bool(model_payload.get("use_multitf", False)),
        "max_lookback_years": eff_lookback,
        "confidence_threshold": eff_threshold,
        "test_range": [
            test["candle_time"].min().isoformat(),
            test["candle_time"].max().isoformat(),
        ],
        "assumptions": {
            "initial_equity": initial_equity,
            "strategy_mode": strategy_mode,
            "ranging_adx_max": ranging_adx_max if strategy_mode == "ranging" else None,
            "spread_points": eff_spread,
            "commission_per_contract": commission_per_contract,
            "swap_per_contract_per_day": swap_per_contract_per_day,
            "slippage_points": eff_slippage,
            "contract_size": eff_contract_size,
            "volume": 0.01,
            "point_size": eff_point_size,
            "target_atr_multiple": target_atr_mult,
            "stop_atr_multiple": stop_atr_mult,
            "confidence_threshold": eff_threshold,
            "session_start_hour": eff_session_start,
            "session_end_hour": eff_session_end,
            "max_cost_to_stop_ratio": max_cost_to_stop_ratio,
            "max_lookback_years": eff_lookback,
            "intrabar_rule": "If stop and target are both touched, stop is filled first",
        },
        "model_backtest": model_result,
        "rule_baseline_backtest": rule_result,
    }


def main():
    parser = argparse.ArgumentParser(description="MAQTIS Phase 4 realistic backtest")
    parser.add_argument("--instrument", default="XAUUSD")
    parser.add_argument("--timeframe", default="M15")
    parser.add_argument("--feature-set-version", default="v1-basic-multitf")
    parser.add_argument("--model", default="artifacts/XAUUSD_M15_phase3-v1.joblib")
    parser.add_argument("--initial-equity", type=float, default=10000.0)
    parser.add_argument("--spread-points", type=float, default=None)
    parser.add_argument("--commission-per-contract", type=float, default=0.0)
    parser.add_argument("--swap-per-contract-per-day", type=float, default=0.0)
    parser.add_argument("--slippage-points", type=float, default=None)
    parser.add_argument("--point-size", type=float, default=None)
    parser.add_argument("--contract-size", type=float, default=None)
    parser.add_argument("--confidence-threshold", type=float, default=None)
    parser.add_argument("--session-start-hour", type=int, default=None, help="UTC start hour (inclusive) for session filter")
    parser.add_argument("--session-end-hour", type=int, default=None, help="UTC end hour (exclusive) for session filter")
    parser.add_argument("--no-session-filter", action="store_true", help="Disable session filter")
    parser.add_argument(
        "--max-lookback-years",
        type=float,
        default=None,
        help="Optional lookback window in years (defaults to model artifact setting)",
    )
    parser.add_argument("--report")
    args = parser.parse_args()

    report = run_phase4(
        args.instrument,
        args.timeframe,
        args.feature_set_version,
        args.model,
        initial_equity=args.initial_equity,
        spread_points=args.spread_points,
        commission_per_contract=args.commission_per_contract,
        swap_per_contract_per_day=args.swap_per_contract_per_day,
        slippage_points=args.slippage_points,
        point_size=args.point_size,
        contract_size=args.contract_size,
        confidence_threshold=args.confidence_threshold,
        session_start_hour=args.session_start_hour,
        session_end_hour=args.session_end_hour,
        use_session_filter=(False if args.no_session_filter else None),
        max_lookback_years=args.max_lookback_years,
    )
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if "error" not in report:
            model_stem = Path(args.model).stem
            prefix = f"{args.instrument}_{args.timeframe}_"
            model_version = (
                model_stem[len(prefix):]
                if model_stem.startswith(prefix)
                else model_stem
            )
            test_range = report.get("test_range") or [None, None]
            test_start = pd.Timestamp(test_range[0]).to_pydatetime() if test_range[0] else None
            test_end = pd.Timestamp(test_range[1]).to_pydatetime() if test_range[-1] else None
            persist_backtest_report(
                instrument_code=report["instrument"],
                timeframe=report["timeframe"],
                report_path=str(path).replace("\\", "/"),
                model_version=model_version,
                model_type=str(report.get("model_type", "logistic")),
                use_multitf=bool(report.get("use_multitf", False)),
                confidence_threshold=float(report.get("confidence_threshold", 0.0) or 0.0),
                test_start=test_start,
                test_end=test_end,
                assumptions=report.get("assumptions", {}),
                model_metrics=(report.get("model_backtest") or {}).get("metrics", {}),
                rule_metrics=(report.get("rule_baseline_backtest") or {}).get("metrics", {}),
            )


if __name__ == "__main__":
    main()
