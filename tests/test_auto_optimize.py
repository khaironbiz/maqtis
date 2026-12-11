import pandas as pd

from src.models.auto_optimize import (
    DEFAULT_THRESHOLDS,
    build_candidate_grid,
    decide_promotion,
    default_rr_ratios_for_instrument,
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
    assert score_walk_forward({"trade_count": 30, "profit_factor": 1.8, "expectancy": 1.0, "max_drawdown_pct": 0.2}) == -1e6
    good = score_walk_forward({"trade_count": 50, "profit_factor": 1.3, "expectancy": 4.0, "max_drawdown_pct": 5.0})
    bad = score_walk_forward({"trade_count": 50, "profit_factor": 0.8, "expectancy": -2.0, "max_drawdown_pct": 15.0})
    assert good > bad
    # Small-sample lucky outlier (< 50 trades) should be rejected below a solid 100-trade candidate
    tiny_lucky = score_walk_forward({"trade_count": 10, "profit_factor": 1.8, "expectancy": 0.7, "max_drawdown_pct": 0.1})
    solid = score_walk_forward({"trade_count": 100, "profit_factor": 1.4, "expectancy": 0.7, "max_drawdown_pct": 0.3})
    assert solid > tiny_lucky

    # Consistent multi-fold candidate should beat a low-trade lucky outlier with inconsistent folds
    lucky_52 = score_walk_forward(
        {"trade_count": 52, "profit_factor": 1.61, "expectancy": 1.49, "max_drawdown_pct": 0.30},
        fold_pnls=[-10.0, 5.0, 82.0],
        fold_trades=[15, 17, 20],
    )
    consistent_240 = score_walk_forward(
        {"trade_count": 240, "profit_factor": 1.27, "expectancy": 0.67, "max_drawdown_pct": 0.49},
        fold_pnls=[45.0, 55.0, 60.0],
        fold_trades=[80, 80, 80],
    )
    assert consistent_240 > lucky_52

    # Candidate that only trades in 1 of 3 folds should be rejected
    inactive_folds = score_walk_forward(
        {"trade_count": 60, "profit_factor": 1.8, "expectancy": 2.0, "max_drawdown_pct": 0.2},
        fold_pnls=[0.0, 0.0, 120.0],
        fold_trades=[2, 3, 55],
    )
    assert inactive_folds == -1e6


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


def test_fx_default_rr_ratios_and_expanded_thresholds():
    assert max(DEFAULT_THRESHOLDS) >= 0.75
    gbp_rr = default_rr_ratios_for_instrument("GBPUSD", "trend")
    assert "1.2:1" in gbp_rr and "4:1" not in gbp_rr
    xau_rr = default_rr_ratios_for_instrument("XAUUSD", "trend")
    assert "4:1" in xau_rr
    rng_rr = default_rr_ratios_for_instrument("XAUUSD", "ranging")
    assert "1:1" in rng_rr and "1.5:1" in rng_rr and "3:1" not in rng_rr
