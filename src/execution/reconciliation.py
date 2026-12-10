from dataclasses import dataclass


@dataclass
class ReconciliationResult:
    consistent: bool
    missing_in_broker: list
    unexpected_in_broker: list
    mismatches: list
    broker_position_count: int
    broker_order_count: int
    reasons: list


def reconcile_positions(local_positions: list, broker_positions: list, volume_tolerance: float = 1e-8) -> dict:
    local = {str(item.get("ticket")): item for item in local_positions}
    broker = {str(item.get("ticket")): item for item in broker_positions}

    missing = sorted(set(local) - set(broker))
    unexpected = sorted(set(broker) - set(local))
    mismatches = []
    for ticket in sorted(set(local) & set(broker)):
        left = local[ticket]
        right = broker[ticket]
        differences = {}
        for field in ("side", "volume", "open_price", "stop_loss", "take_profit"):
            lvalue = left.get(field)
            rvalue = right.get(field)
            if field == "volume" and lvalue is not None and rvalue is not None:
                if abs(float(lvalue) - float(rvalue)) > volume_tolerance:
                    differences[field] = {"local": lvalue, "broker": rvalue}
            elif lvalue != rvalue:
                differences[field] = {"local": lvalue, "broker": rvalue}
        if differences:
            mismatches.append({"ticket": ticket, "differences": differences})

    reasons = []
    if missing:
        reasons.append("Local positions missing from broker")
    if unexpected:
        reasons.append("Broker positions absent from local state")
    if mismatches:
        reasons.append("Position fields differ")
    return {
        "consistent": not (missing or unexpected or mismatches),
        "missing_in_broker": missing,
        "unexpected_in_broker": unexpected,
        "mismatches": mismatches,
        "reasons": reasons,
        "broker_position_count": len(broker),
    }


def reconcile_orders(local_orders: list, broker_orders: list) -> dict:
    local = {
        str(item.get("mt5_ticket", item.get("ticket", item.get("client_order_key")))): item
        for item in local_orders
    }
    broker = {str(item.get("ticket")): item for item in broker_orders}

    missing = sorted(set(local) - set(broker))
    unexpected = sorted(set(broker) - set(local))
    reasons = []
    if missing:
        reasons.append("Local orders missing from broker")
    if unexpected:
        reasons.append("Broker orders absent from local state")
    return {
        "consistent": not (missing or unexpected),
        "missing_in_broker": missing,
        "unexpected_in_broker": unexpected,
        "reasons": reasons,
        "broker_order_count": len(broker),
    }
