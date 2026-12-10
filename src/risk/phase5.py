import argparse
import json

from src.risk.engine import (
    BrokerContract,
    RiskLimits,
    RiskState,
    calculate_lot_size,
    evaluate_risk_gate,
)
from src.execution.simulator import SimulatedExecution


def run_phase5_risk_check(
    *,
    equity: float,
    risk_fraction: float,
    side: str,
    entry: float,
    stop_loss: float,
    take_profit: float | None,
    idempotency_key: str,
) -> dict:
    limits = RiskLimits()
    contract = BrokerContract(
        contract_size=100.0,
        tick_size=0.01,
        tick_value=0.01,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        quote_to_account=1.0,
    )
    state = RiskState(equity=equity, peak_equity=equity)
    gate = evaluate_risk_gate(
        state=state,
        limits=limits,
        side=side,
        entry=entry,
        stop_loss=stop_loss,
        take_profit=take_profit,
        proposed_risk_fraction=risk_fraction,
        idempotency_key=idempotency_key,
    )
    lot = calculate_lot_size(
        equity=equity,
        risk_fraction=risk_fraction,
        entry=entry,
        stop_loss=stop_loss,
        contract=contract,
    )
    return {
        "approved": gate["approved"],
        "estimated_lot": lot,
        "risk_fraction": risk_fraction,
        "risk_amount": equity * risk_fraction,
        "checks": gate["checks"],
        "rejection_reasons": gate["rejection_reasons"],
        "live_switch": False,
    }


def main():
    parser = argparse.ArgumentParser(description="MAQTIS Phase 5 risk and simulator")
    parser.add_argument("--equity", type=float, default=10000.0)
    parser.add_argument("--risk-fraction", type=float, default=0.005)
    parser.add_argument("--side", choices=["BUY", "SELL"], default="BUY")
    parser.add_argument("--entry", type=float, required=True)
    parser.add_argument("--stop-loss", type=float, required=True)
    parser.add_argument("--take-profit", type=float)
    parser.add_argument("--idempotency-key", default="phase5-check")
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--partial-fill-ratio", type=float, default=1.0)
    args = parser.parse_args()

    report = run_phase5_risk_check(
        equity=args.equity,
        risk_fraction=args.risk_fraction,
        side=args.side,
        entry=args.entry,
        stop_loss=args.stop_loss,
        take_profit=args.take_profit,
        idempotency_key=args.idempotency_key,
    )
    if args.simulate:
        lot = report["estimated_lot"]
        simulator = SimulatedExecution()
        first = simulator.submit(
            side=args.side,
            volume=lot,
            requested_price=args.entry,
            stop_loss=args.stop_loss,
            take_profit=args.take_profit,
            client_order_key=args.idempotency_key,
            approved=report["approved"],
            partial_fill_ratio=args.partial_fill_ratio,
        )
        duplicate = simulator.submit(
            side=args.side,
            volume=lot,
            requested_price=args.entry,
            stop_loss=args.stop_loss,
            take_profit=args.take_profit,
            client_order_key=args.idempotency_key,
            approved=report["approved"],
            partial_fill_ratio=args.partial_fill_ratio,
        )
        report["simulation"] = {
            "first": {
                "retcode": first["retcode"],
                "status": first["order"].status if first["order"] else None,
                "filled_volume": first["order"].filled_volume if first["order"] else 0.0,
            },
            "duplicate": {
                "retcode": duplicate["retcode"],
                "duplicate": duplicate["duplicate"],
            },
            "reconcile": simulator.reconcile(),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
