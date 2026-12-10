from src.execution.simulator import SimulatedExecution
from src.risk.engine import (
    BrokerContract,
    RiskLimits,
    RiskState,
    calculate_lot_size,
    evaluate_risk_gate,
)


def test_lot_size_uses_risk_and_volume_constraints():
    contract = BrokerContract(
        contract_size=100,
        tick_size=0.01,
        tick_value=1.0,
        volume_min=0.01,
        volume_max=1.0,
        volume_step=0.01,
        quote_to_account=1.0,
    )
    lot = calculate_lot_size(
        equity=10000,
        risk_fraction=0.005,
        entry=100,
        stop_loss=99,
        contract=contract,
    )
    assert lot == 0.5


def test_risk_gate_rejects_kill_switch_and_duplicate():
    limits = RiskLimits()
    state = RiskState(equity=10000, peak_equity=10000, kill_switch=True)
    result = evaluate_risk_gate(
        state=state,
        limits=limits,
        side="BUY",
        entry=100,
        stop_loss=99,
        take_profit=102,
        proposed_risk_fraction=0.005,
        idempotency_key="key",
    )
    assert not result["approved"]
    assert "kill_switch" in result["rejection_reasons"]

    state.kill_switch = False
    state.seen_keys.add("key")
    result = evaluate_risk_gate(
        state=state,
        limits=limits,
        side="BUY",
        entry=100,
        stop_loss=99,
        take_profit=102,
        proposed_risk_fraction=0.005,
        idempotency_key="key",
    )
    assert "idempotency" in result["rejection_reasons"]


def test_daily_loss_drawdown_and_aggregate_risk():
    limits = RiskLimits()
    state = RiskState(
        equity=10000,
        peak_equity=11000,
        daily_pnl=-300,
        open_risk_fraction=0.016,
    )
    result = evaluate_risk_gate(
        state=state,
        limits=limits,
        side="SELL",
        entry=100,
        stop_loss=101,
        take_profit=98,
        proposed_risk_fraction=0.005,
        idempotency_key="new-key",
    )
    assert not result["approved"]
    assert "daily_loss" in result["rejection_reasons"]
    assert "open_risk" in result["rejection_reasons"]


def test_simulator_is_paper_only_and_duplicate_safe():
    simulator = SimulatedExecution()
    first = simulator.submit(
        side="BUY",
        volume=0.01,
        requested_price=100,
        stop_loss=99,
        take_profit=102,
        client_order_key="same",
        approved=True,
    )
    duplicate = simulator.submit(
        side="BUY",
        volume=0.01,
        requested_price=100,
        stop_loss=99,
        take_profit=102,
        client_order_key="same",
        approved=True,
    )
    assert first["retcode"] == "DONE"
    assert duplicate["retcode"] == "DUPLICATE"
    assert simulator.reconcile()["order_count"] == 1
