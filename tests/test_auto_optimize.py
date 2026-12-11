import pandas as pd

from src.models.auto_optimize import (
    build_candidate_grid,
    decide_promotion,
    parse_rr_ratios,
    score_walk_forward,
    walk_forward_folds,
)


def test_parse_rr_ratios_and_build_candidate_grid():
    pairs = parse_rr_ratios(["1.5:1", "2:1", "3:1", "4:1"])
    assert pairs == [(1.5, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0)]
    grid = build_candidate_grid(["2:1", "3:1", "4:1"])
    assert len(grid) == 6  # 2 model types x 3 RR ratios
    assert any(c["target_atr_multiple"] == 4.0 and c["model_type"] == "xgboost" for c in grid)


def test_walk_forward_folds_stay_strictly_inside_pre_test_with_embargo():
    times = pd.date_range("2025-01-01", periods=500, freq="1h", tz="UTC")
    df = pd.DataFrame({"candle_time": times, "label": ["BUY"] * 500})
    folds = walk_forward_folds(df, n_folds=3, embargo_rows=16, train_val_fraction=0.80)
    assert len(folds) == 3
    test_start_time = times[400]
    for train_f, val_f in folds:
        assert train_f["candle_time"].max() < val_f["candle_time"].min()
        assert val_f["candle_time"].max() < test_start_time


def test_score_walk_forward_penalizes_too_few_trades_and_favors_better_pf():
    assert score_walk_forward({"trade_count": 3, "profit_factor": 2.0, "expectancy": 5.0, "max_drawdown_pct": 1.0}) == -1e6
    good = score_walk_forward({"trade_count": 50, "profit_factor": 1.3, "expectancy": 4.0, "max_drawdown_pct": 5.0})
    bad = score_walk_forward({"trade_count": 50, "profit_factor": 0.8, "expectancy": -2.0, "max_drawdown_pct": 15.0})
    assert good > bad


def test_decide_promotion_promotes_only_when_beating_champion():
    champion = {
        "model_version": "phase3-v1",
        "model_metrics": {"trade_count": 100, "profit_factor": 1.05, "net_pnl": 200.0, "max_drawdown_pct": 8.0},
    }
    better = {"trade_count": 90, "profit_factor": 1.20, "net_pnl": 450.0, "max_drawdown_pct": 9.0}
    worse = {"trade_count": 90, "profit_factor": 0.95, "net_pnl": -100.0, "max_drawdown_pct": 12.0}
    too_few = {"trade_count": 4, "profit_factor": 3.0, "net_pnl": 500.0, "max_drawdown_pct": 1.0}

    assert decide_promotion(better, champion)["decision"] == "PROMOTED"
    assert decide_promotion(worse, champion)["decision"] == "REJECTED"
    assert decide_promotion(too_few, champion)["decision"] == "REJECTED"

    # First profitable model with no prior champion is promoted
    assert decide_promotion(better, None)["decision"] == "PROMOTED"
    assert decide_promotion(worse, None)["decision"] == "REJECTED"
