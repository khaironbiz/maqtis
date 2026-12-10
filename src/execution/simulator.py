from dataclasses import dataclass, field
from uuid import uuid4


@dataclass
class SimulatedOrder:
    client_order_key: str
    side: str
    volume: float
    requested_price: float
    stop_loss: float
    take_profit: float | None
    status: str = "NEW"
    filled_volume: float = 0.0
    filled_price: float | None = None
    broker_comment: str = ""
    ticket: str = ""


@dataclass
class SimulatedExecution:
    orders: dict[str, SimulatedOrder] = field(default_factory=dict)
    rejected_keys: set[str] = field(default_factory=set)

    def submit(
        self,
        *,
        side: str,
        volume: float,
        requested_price: float,
        stop_loss: float,
        take_profit: float | None,
        client_order_key: str | None = None,
        approved: bool,
        partial_fill_ratio: float = 1.0,
    ) -> dict:
        key = client_order_key or str(uuid4())
        if key in self.orders:
            existing = self.orders[key]
            return {
                "retcode": "DUPLICATE",
                "approved": True,
                "order": existing,
                "duplicate": True,
            }
        if not approved:
            self.rejected_keys.add(key)
            return {
                "retcode": "RISK_REJECT",
                "approved": False,
                "order": None,
                "duplicate": False,
            }
        if side not in ("BUY", "SELL") or volume <= 0 or requested_price <= 0:
            self.rejected_keys.add(key)
            return {
                "retcode": "INVALID_PARAMETERS",
                "approved": False,
                "order": None,
                "duplicate": False,
            }

        ratio = min(1.0, max(0.0, partial_fill_ratio))
        filled_volume = volume * ratio
        status = "FILLED" if ratio >= 1.0 else "PARTIAL"
        order = SimulatedOrder(
            client_order_key=key,
            side=side,
            volume=volume,
            requested_price=requested_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            status=status,
            filled_volume=filled_volume,
            filled_price=requested_price,
            broker_comment="SIMULATED_FILL",
            ticket=str(uuid4()),
        )
        self.orders[key] = order
        return {
            "retcode": "DONE",
            "approved": True,
            "order": order,
            "duplicate": False,
        }

    def reconcile(self) -> dict:
        open_orders = [
            order for order in self.orders.values()
            if order.status in ("NEW", "PARTIAL")
        ]
        filled_orders = [
            order for order in self.orders.values()
            if order.status == "FILLED"
        ]
        return {
            "order_count": len(self.orders),
            "open_count": len(open_orders),
            "filled_count": len(filled_orders),
            "rejected_count": len(self.rejected_keys),
            "consistent": len(open_orders) == 0,
        }
