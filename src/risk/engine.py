from dataclasses import dataclass, field
import math


@dataclass
class RiskLimits:
    max_risk_per_trade: float = 0.005
    max_open_risk: float = 0.02
    max_daily_loss: float = 0.02
    max_drawdown: float = 0.05
    max_positions: int = 3


@dataclass
class BrokerContract:
    contract_size: float
    tick_size: float
    tick_value: float
    volume_min: float
    volume_max: float
    volume_step: float
    quote_to_account: float = 1.0


@dataclass
class RiskState:
    open_risk_fraction: float = 0.0
    open_positions: int = 0
    daily_pnl: float = 0.0
    peak_equity: float | None = None
    equity: float = 0.0
    kill_switch: bool = False
    seen_keys: set[str] = field(default_factory=set)


def validate_proposed_trade(*, risk_fraction, max_risk_fraction, stop_loss, entry):
    if not 0 < risk_fraction <= max_risk_fraction:
        return False, "Risk fraction outside configured limit"
    if entry is None or stop_loss is None or entry == stop_loss:
        return False, "Valid protective stop-loss required"
    return True, "Basic checks passed; broker-specific sizing checks still required"


def round_down_volume(volume: float, volume_min: float, volume_max: float, volume_step: float) -> float:
    if volume <= 0 or volume_step <= 0:
        return 0.0
    steps = math.floor((volume + 1e-10) / volume_step)
    rounded = steps * volume_step
    rounded = max(volume_min, min(volume_max, rounded))
    if rounded + 1e-10 < volume_min:
        return 0.0
    return float(round(rounded, 10))


def calculate_lot_size(
    *,
    equity: float,
    risk_fraction: float,
    entry: float,
    stop_loss: float,
    contract: BrokerContract,
) -> float:
    if equity <= 0 or risk_fraction <= 0:
        return 0.0
    stop_distance = abs(entry - stop_loss)
    if stop_distance <= 0 or contract.tick_size <= 0 or contract.tick_value <= 0:
        return 0.0

    risk_amount = equity * risk_fraction
    ticks = stop_distance / contract.tick_size
    loss_per_volume = ticks * contract.tick_value * contract.quote_to_account
    if loss_per_volume <= 0:
        return 0.0

    volume = risk_amount / loss_per_volume
    return round_down_volume(
        volume,
        contract.volume_min,
        contract.volume_max,
        contract.volume_step,
    )


def evaluate_risk_gate(
    *,
    state: RiskState,
    limits: RiskLimits,
    side: str,
    entry: float,
    stop_loss: float,
    take_profit: float | None,
    proposed_risk_fraction: float,
    idempotency_key: str,
) -> dict:
    checks = {
        "kill_switch": not state.kill_switch,
        "direction": side in ("BUY", "SELL"),
        "protective_stop": entry is not None
        and stop_loss is not None
        and entry != stop_loss
        and ((side == "BUY" and stop_loss < entry) or (side == "SELL" and stop_loss > entry)),
        "per_trade_risk": 0 < proposed_risk_fraction <= limits.max_risk_per_trade,
        "open_risk": state.open_risk_fraction + proposed_risk_fraction <= limits.max_open_risk,
        "positions": state.open_positions < limits.max_positions,
        "idempotency": bool(idempotency_key) and idempotency_key not in state.seen_keys,
    }

    if state.peak_equity is not None:
        drawdown = max(0.0, (state.peak_equity - state.equity) / state.peak_equity)
        checks["drawdown"] = drawdown <= limits.max_drawdown
    else:
        checks["drawdown"] = True
    checks["daily_loss"] = state.daily_pnl >= -state.equity * limits.max_daily_loss
    checks["take_profit"] = take_profit is None or (
        (side == "BUY" and take_profit > entry)
        or (side == "SELL" and take_profit < entry)
    )

    approved = all(checks.values())
    rejection_reasons = [name for name, passed in checks.items() if not passed]
    return {
        "approved": approved,
        "checks": checks,
        "rejection_reasons": rejection_reasons,
    }
