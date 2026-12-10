import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.backtest.engine import run_backtest
from src.db import load_feature_frames
from src.labeling.triple_barrier import chronological_split
from src.models.training import predict_probabilities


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
    initial_equity: float,
    spread_points: float,
    commission_per_contract: float,
    swap_per_contract_per_day: float,
    slippage_points: float,
) -> dict:
    df = load_feature_frames(instrument, timeframe, feature_set_version)
    if df.empty:
        return {"error": "No candle or feature rows found", "instrument": instrument}

    splits = chronological_split(df.dropna(subset=["candle_time"]).copy(), embargo_rows=16)
    test = splits["test"].copy()

    model_payload = joblib.load(model_path)
    model = model_payload["model"]
    features = model_payload["feature_columns"]
    probabilities = predict_probabilities(model, test.dropna(subset=features, how="all"), features)
    test_clean = test.dropna(subset=features, how="all").copy()
    test_clean["direction"] = model.predict(test_clean[features])

    model_result = run_backtest(
        df,
        test_clean.rename(columns={"direction": "direction"}),
        initial_equity=initial_equity,
        spread_points=spread_points,
        commission_per_contract=commission_per_contract,
        swap_per_contract_per_day=swap_per_contract_per_day,
        slippage_points=slippage_points,
    )
    rule_signals = rule_baseline(test)
    rule_result = run_backtest(
        df,
        rule_signals,
        initial_equity=initial_equity,
        spread_points=spread_points,
        commission_per_contract=commission_per_contract,
        swap_per_contract_per_day=swap_per_contract_per_day,
        slippage_points=slippage_points,
    )

    return {
        "instrument": instrument,
        "timeframe": timeframe,
        "test_range": [
            test["candle_time"].min().isoformat(),
            test["candle_time"].max().isoformat(),
        ],
        "assumptions": {
            "initial_equity": initial_equity,
            "spread_points": spread_points,
            "commission_per_contract": commission_per_contract,
            "swap_per_contract_per_day": swap_per_contract_per_day,
            "slippage_points": slippage_points,
            "contract_size": 100.0,
            "volume": 0.01,
            "point_size": 0.01,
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
    parser.add_argument("--spread-points", type=float, default=20.0)
    parser.add_argument("--commission-per-contract", type=float, default=0.0)
    parser.add_argument("--swap-per-contract-per-day", type=float, default=0.0)
    parser.add_argument("--slippage-points", type=float, default=5.0)
    parser.add_argument("--report")
    args = parser.parse_args()

    report = run_phase4(
        args.instrument,
        args.timeframe,
        args.feature_set_version,
        args.model,
        args.initial_equity,
        args.spread_points,
        args.commission_per_contract,
        args.swap_per_contract_per_day,
        args.slippage_points,
    )
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
