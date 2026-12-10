import argparse
import json

from src.config import settings
from src.data.mt5_client import MT5Client
from src.execution.reconciliation import reconcile_orders, reconcile_positions
from src.db import persist_account_snapshot, persist_system_event


def mt5_position_dict(position) -> dict:
    return {
        "ticket": getattr(position, "ticket", None),
        "side": "BUY" if getattr(position, "type", None) == 0 else "SELL",
        "volume": getattr(position, "volume", None),
        "open_price": getattr(position, "price_open", None),
        "stop_loss": getattr(position, "sl", None),
        "take_profit": getattr(position, "tp", None),
    }


def mt5_order_dict(order) -> dict:
    return {
        "ticket": getattr(order, "ticket", None),
        "side": "BUY" if getattr(order, "type", None) in (0, 2, 4) else "SELL",
        "volume": getattr(order, "volume_current", getattr(order, "volume_initial", None)),
        "requested_price": getattr(order, "price_open", None),
        "stop_loss": getattr(order, "sl", None),
        "take_profit": getattr(order, "tp", None),
    }


def run_phase6_status(
    symbol: str,
    local_positions: list | None = None,
    local_orders: list | None = None,
    store: bool = False,
) -> dict:
    if settings.execution_mode != "DATA_ONLY":
        raise RuntimeError("Phase 6 requires DATA_ONLY mode")
    if settings.live_execution_enabled:
        raise RuntimeError("Live execution switch must remain disabled")

    with MT5Client() as client:
        account = client.account_info()
        if not client.is_demo_account():
            raise RuntimeError("Phase 6 is demo-only: broker account is not a demo account")

        broker_positions = [mt5_position_dict(item) for item in client.positions(symbol)]
        broker_orders = [mt5_order_dict(item) for item in client.orders(symbol)]
        tick = client.tick(symbol)
        symbol_info = client.symbol_info(symbol)

        position_report = reconcile_positions(local_positions or [], broker_positions)
        order_report = reconcile_orders(local_orders or [], broker_orders)
        report = {
            "account": {
                "login": getattr(account, "login", None),
                "server": getattr(account, "server", None),
                "currency": getattr(account, "currency", None),
                "balance": getattr(account, "balance", None),
                "equity": getattr(account, "equity", None),
                "free_margin": getattr(account, "margin_free", None),
                "margin": getattr(account, "margin", None),
                "margin_level": getattr(account, "margin_level", None),
            },
            "symbol": symbol,
            "symbol_metadata": {
                "volume_min": getattr(symbol_info, "volume_min", None),
                "volume_max": getattr(symbol_info, "volume_max", None),
                "volume_step": getattr(symbol_info, "volume_step", None),
                "trade_contract_size": getattr(symbol_info, "trade_contract_size", None),
                "trade_tick_size": getattr(symbol_info, "trade_tick_size", None),
                "trade_tick_value": getattr(symbol_info, "trade_tick_value", None),
                "trade_stops_level": getattr(symbol_info, "trade_stops_level", None),
                "trade_freeze_level": getattr(symbol_info, "trade_freeze_level", None),
            },
            "tick": {
                "bid": getattr(tick, "bid", None),
                "ask": getattr(tick, "ask", None),
                "time": getattr(tick, "time", None),
            },
            "positions": position_report,
            "orders": order_report,
            "live_execution_enabled": False,
            "execution_mode": settings.execution_mode,
            "consistent": position_report["consistent"] and order_report["consistent"],
        }
        if store:
            persist_account_snapshot(report["account"])
            persist_system_event(
                level="INFO" if report["consistent"] else "WARNING",
                component="execution",
                event_type="DEMO_RECONCILIATION",
                message="Demo account reconciliation completed",
                payload={
                    "symbol": symbol,
                    "consistent": report["consistent"],
                    "position_reasons": position_report["reasons"],
                    "order_reasons": order_report["reasons"],
                },
            )
        return report


def main():
    parser = argparse.ArgumentParser(description="MAQTIS Phase 6 demo reconciliation")
    parser.add_argument("--symbol", default=settings.mt5_symbol)
    parser.add_argument("--store", action="store_true")
    args = parser.parse_args()
    report = run_phase6_status(args.symbol, store=args.store)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
