from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path
from typing import Any

from src import db as db_module
from src.data import mt5_client as mt5_client_module
from src.execution.guard import PersistentKillSwitch
from src.risk.engine import (
    BrokerContract,
    RiskLimits,
    RiskState,
    calculate_lot_size,
    evaluate_risk_gate,
    round_down_volume,
)

DEFAULT_SWITCH_PATH = Path("artifacts/auto-trade-switch.json")
DEFAULT_IDEMPOTENCY_PATH = Path("artifacts/auto-trade-idempotency.json")


@dataclass(frozen=True)
class AutoTradeConfig:
    instrument: str = "XAUUSD"
    broker_symbol: str = "XAUUSD"
    timeframe: str = "M15"
    model_path: str = ""
    feature_set_version: str = "v1-basic-multitf"
    lot_mode: str = "fixed"  # "fixed" or "risk_pct"
    fixed_lot: float = 0.01
    risk_fraction: float = 0.005
    max_positions: int = 1
    max_open_risk: float = 0.02
    max_spread_points: float = 50.0
    max_quote_age_seconds: float = 30.0
    deviation_points: int = 20
    magic_number: int = 260400
    poll_interval_seconds: int = 30
    demo_only: bool = True
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "AutoTradeConfig":
        if not data:
            return cls()
        allowed = {field: data[field] for field in cls.__dataclass_fields__ if field in data}
        return cls(**allowed)


class AutoTradeSwitch:
    """Persistent ON/OFF switch for MT5 auto-open position. Strictly defaults to OFF."""

    def __init__(self, path: str | Path = DEFAULT_SWITCH_PATH):
        self.path = Path(path)

    def read(self) -> dict[str, Any]:
        default_state = {
            "enabled": False,
            "updated_at": None,
            "updated_by": "default",
            "config": AutoTradeConfig().to_dict(),
        }
        if not self.path.exists():
            return default_state
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return default_state
            return {
                "enabled": bool(payload.get("enabled", False)),
                "updated_at": payload.get("updated_at"),
                "updated_by": payload.get("updated_by", "unknown"),
                "config": AutoTradeConfig.from_dict(payload.get("config")).to_dict(),
            }
        except (OSError, ValueError, json.JSONDecodeError):
            # Fail-closed: if state file is unreadable, treat auto-trade as OFF.
            return default_state

    def is_enabled(self) -> bool:
        return bool(self.read().get("enabled", False))

    def set_enabled(
        self,
        enabled: bool,
        *,
        config: AutoTradeConfig | dict[str, Any] | None = None,
        updated_by: str = "dashboard",
    ) -> dict[str, Any]:
        current = self.read()
        if isinstance(config, AutoTradeConfig):
            cfg_dict = config.to_dict()
        elif isinstance(config, dict):
            cfg_dict = AutoTradeConfig.from_dict(config).to_dict()
        else:
            cfg_dict = current.get("config") or AutoTradeConfig().to_dict()

        payload = {
            "enabled": bool(enabled),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "updated_by": updated_by,
            "config": cfg_dict,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload


def make_idempotency_key(
    *,
    instrument: str,
    timeframe: str,
    model_file: str,
    candle_time: str,
    direction: str,
) -> str:
    return (
        f"{str(instrument).upper()}|"
        f"{str(timeframe).upper()}|"
        f"{Path(str(model_file)).name}|"
        f"{str(candle_time)}|"
        f"{str(direction).upper()}"
    )


class IdempotencyStore:
    """Persistent store of executed signal keys to prevent duplicate orders."""

    def __init__(self, path: str | Path = DEFAULT_IDEMPOTENCY_PATH):
        self.path = Path(path)

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError, json.JSONDecodeError):
            return {}

    def _save(self, data: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    def has(self, key: str) -> bool:
        return bool(key) and key in self._load()

    def keys(self) -> set[str]:
        return set(self._load().keys())

    def record(self, key: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        data = self._load()
        entry = {
            "key": key,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            **(metadata or {}),
        }
        data[key] = entry
        self._save(data)
        return entry

    def list_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        entries = list(self._load().values())
        entries.sort(key=lambda item: str(item.get("recorded_at", "")), reverse=True)
        return entries[:limit]


def round_price_to_tick(price: float, tick_size: float | None, digits: int | None = None) -> float:
    if tick_size and tick_size > 0:
        snapped = round(price / tick_size) * tick_size
    else:
        snapped = price
    if digits is not None and digits >= 0:
        return round(float(snapped), int(digits))
    return round(float(snapped), 8)


def validate_order_parameters(
    *,
    side: str,
    entry: float,
    stop_loss: float | None,
    take_profit: float | None,
    equity: float,
    symbol_meta: dict[str, Any],
    lot_mode: str = "fixed",
    fixed_lot: float = 0.01,
    risk_fraction: float = 0.005,
    spread_points: float | None = None,
    max_spread_points: float | None = None,
    quote_age_seconds: float | None = None,
    max_quote_age_seconds: float | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    side_upper = str(side).upper()

    if side_upper not in ("BUY", "SELL"):
        errors.append(f"Arah signal tidak valid: {side!r}")
    if entry is None or not math.isfinite(entry) or entry <= 0:
        errors.append("Harga entry live tidak valid.")
    if stop_loss is None or not math.isfinite(stop_loss) or stop_loss <= 0:
        errors.append("Stop Loss wajib ada dan > 0.")

    digits = symbol_meta.get("digits")
    point = float(symbol_meta.get("point") or 0.0)
    tick_size = float(symbol_meta.get("trade_tick_size") or point or 0.0)
    tick_value = float(symbol_meta.get("trade_tick_value") or 0.0)
    contract_size = float(symbol_meta.get("trade_contract_size") or 1.0)
    volume_min = float(symbol_meta.get("volume_min") or 0.01)
    volume_max = float(symbol_meta.get("volume_max") or 100.0)
    volume_step = float(symbol_meta.get("volume_step") or 0.01)
    stops_level = int(symbol_meta.get("trade_stops_level") or 0)

    norm_entry = round_price_to_tick(entry, tick_size, digits) if entry and entry > 0 else 0.0
    norm_sl = (
        round_price_to_tick(stop_loss, tick_size, digits)
        if stop_loss is not None and math.isfinite(stop_loss) and stop_loss > 0
        else None
    )
    norm_tp = (
        round_price_to_tick(take_profit, tick_size, digits)
        if take_profit is not None and math.isfinite(take_profit) and take_profit > 0
        else None
    )

    if norm_entry > 0 and norm_sl is not None:
        if side_upper == "BUY" and norm_sl >= norm_entry:
            errors.append(f"Stop Loss BUY ({norm_sl}) harus di bawah entry ({norm_entry}).")
        elif side_upper == "SELL" and norm_sl <= norm_entry:
            errors.append(f"Stop Loss SELL ({norm_sl}) harus di atas entry ({norm_entry}).")

    if norm_entry > 0 and norm_tp is not None:
        if side_upper == "BUY" and norm_tp <= norm_entry:
            errors.append(f"Take Profit BUY ({norm_tp}) harus di atas entry ({norm_entry}).")
        elif side_upper == "SELL" and norm_tp >= norm_entry:
            errors.append(f"Take Profit SELL ({norm_tp}) harus di bawah entry ({norm_entry}).")

    min_stop_dist = stops_level * point if stops_level > 0 and point > 0 else 0.0
    if min_stop_dist > 0 and norm_entry > 0:
        if norm_sl is not None and abs(norm_entry - norm_sl) + 1e-12 < min_stop_dist:
            errors.append(
                f"Jarak SL ({abs(norm_entry - norm_sl):.5f}) lebih kecil dari minimum stops_level broker ({min_stop_dist:.5f})."
            )
        if norm_tp is not None and abs(norm_tp - norm_entry) + 1e-12 < min_stop_dist:
            errors.append(
                f"Jarak TP ({abs(norm_tp - norm_entry):.5f}) lebih kecil dari minimum stops_level broker ({min_stop_dist:.5f})."
            )

    if (
        max_quote_age_seconds is not None
        and max_quote_age_seconds > 0
        and quote_age_seconds is not None
        and quote_age_seconds > max_quote_age_seconds
    ):
        errors.append(
            f"Quote MT5 terlalu lama ({quote_age_seconds:.1f}d > batas {max_quote_age_seconds:.1f}d)."
        )

    if (
        max_spread_points is not None
        and max_spread_points > 0
        and spread_points is not None
        and spread_points > max_spread_points
    ):
        errors.append(
            f"Spread saat ini ({spread_points:.1f} pts) melebihi batas ({max_spread_points:.1f} pts)."
        )

    # Lot calculation & validation
    lot = 0.0
    if lot_mode == "risk_pct":
        if norm_entry > 0 and norm_sl is not None and tick_size > 0 and tick_value > 0:
            contract = BrokerContract(
                contract_size=contract_size,
                tick_size=tick_size,
                tick_value=tick_value,
                volume_min=volume_min,
                volume_max=volume_max,
                volume_step=volume_step,
            )
            lot = calculate_lot_size(
                equity=equity,
                risk_fraction=risk_fraction,
                entry=norm_entry,
                stop_loss=norm_sl,
                contract=contract,
            )
        if lot <= 0:
            errors.append("Gagal menghitung lot dari risk % (periksa equity, SL, dan metadata simbol).")
    else:
        if fixed_lot < volume_min - 1e-10:
            errors.append(f"Fixed lot ({fixed_lot}) lebih kecil dari volume_min broker ({volume_min}).")
        elif fixed_lot > volume_max + 1e-10:
            errors.append(f"Fixed lot ({fixed_lot}) melebihi volume_max broker ({volume_max}).")
        else:
            lot = round_down_volume(fixed_lot, volume_min, volume_max, volume_step)
            if lot <= 0:
                errors.append("Fixed lot tidak valid setelah pembulatan volume_step.")

    return {
        "valid": not errors,
        "errors": errors,
        "side": side_upper,
        "lot": lot,
        "entry": norm_entry,
        "stop_loss": norm_sl,
        "take_profit": norm_tp,
        "spread_points": spread_points,
        "quote_age_seconds": quote_age_seconds,
    }


def _symbol_meta_from_mt5(info) -> dict[str, Any]:
    return {
        "digits": getattr(info, "digits", None),
        "point": getattr(info, "point", None),
        "trade_tick_size": getattr(info, "trade_tick_size", None),
        "trade_tick_value": getattr(info, "trade_tick_value", None),
        "trade_contract_size": getattr(info, "trade_contract_size", None),
        "volume_min": getattr(info, "volume_min", None),
        "volume_max": getattr(info, "volume_max", None),
        "volume_step": getattr(info, "volume_step", None),
        "trade_stops_level": getattr(info, "trade_stops_level", None),
    }


def _safe_persist_event(level: str, event_type: str, message: str, payload: dict[str, Any]) -> None:
    try:
        db_module.persist_system_event(
            level=level,
            component="auto_trader",
            event_type=event_type,
            message=message,
            payload=payload,
        )
    except Exception:
        # Never crash execution audit if DB is temporarily unreachable.
        pass


def _get_mt5_client_class():
    cls = getattr(mt5_client_module, "MT5Client", None)
    if cls is None or not hasattr(cls, "submit_market_order"):
        importlib.reload(mt5_client_module)
        cls = mt5_client_module.MT5Client
    return cls


def _get_persist_mt5_order():
    fn = getattr(db_module, "persist_mt5_order", None)
    if fn is None:
        importlib.reload(db_module)
        fn = getattr(db_module, "persist_mt5_order", None)
    return fn


def execute_signal_on_mt5(
    *,
    signal: dict[str, Any],
    config: AutoTradeConfig,
    switch: AutoTradeSwitch | None = None,
    kill_switch: PersistentKillSwitch | None = None,
    idempotency_store: IdempotencyStore | None = None,
    mt5_client: Any = None,
    persist_db: bool = True,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """
    Evaluate all safety gates and optionally submit a market order to MT5 (Demo-first).

    Gate order (fail-closed):
    1. AutoTradeSwitch ON (default OFF)
    2. PersistentKillSwitch NOT active
    3. Signal direction is BUY or SELL
    4. Idempotency key not yet executed
    5. MT5 account is Demo (when demo_only=True)
    6. Risk engine gate (max_positions, per-trade risk, protective SL/TP)
    7. Broker parameter validation (lot min/max/step, SL/TP stops_level, spread, quote freshness)
    8. Submit order via mt5.order_send (or dry_run)
    """
    sw = switch or AutoTradeSwitch()
    ks = kill_switch or PersistentKillSwitch()
    idem = idempotency_store or IdempotencyStore()
    now = now_utc or datetime.now(timezone.utc)

    direction = str(signal.get("direction", "FLAT")).upper()
    instrument = str(signal.get("instrument", config.instrument)).upper()
    timeframe = str(signal.get("timeframe", config.timeframe)).upper()
    model_file = str(signal.get("model_file", Path(config.model_path).name if config.model_path else "unknown"))
    candle_time = str(signal.get("candle_time", ""))

    idem_key = make_idempotency_key(
        instrument=instrument,
        timeframe=timeframe,
        model_file=model_file,
        candle_time=candle_time,
        direction=direction,
    )

    # 1. Master ON/OFF switch (default OFF)
    if not sw.is_enabled():
        return {
            "executed": False,
            "status": "SKIPPED_SWITCH_OFF",
            "reason": "Auto-trade switch sedang OFF.",
            "idempotency_key": idem_key,
            "direction": direction,
        }

    # 2. Global kill switch
    if ks.is_active():
        result = {
            "executed": False,
            "status": "BLOCKED_KILL_SWITCH",
            "reason": "Eksekusi diblokir: Kill Switch aktif.",
            "idempotency_key": idem_key,
            "direction": direction,
        }
        if persist_db:
            _safe_persist_event("WARNING", "AUTO_TRADE_BLOCKED", result["reason"], result)
        return result

    # 3. Actionable signal direction
    if direction not in ("BUY", "SELL"):
        return {
            "executed": False,
            "status": "SKIPPED_FLAT",
            "reason": f"Signal saat ini {direction} (bukan BUY/SELL).",
            "idempotency_key": idem_key,
            "direction": direction,
        }

    # 4. Idempotency check
    if idem.has(idem_key):
        return {
            "executed": False,
            "status": "SKIPPED_DUPLICATE",
            "reason": f"Signal untuk candle {candle_time} ({direction}) sudah pernah dieksekusi.",
            "idempotency_key": idem_key,
            "direction": direction,
        }

    def _run_with_client(client) -> dict[str, Any]:
        # 5. Demo-only check
        if config.demo_only and not client.is_demo_account():
            res = {
                "executed": False,
                "status": "BLOCKED_NON_DEMO",
                "reason": "Auto-trade diblokir: akun MT5 terhubung bukan akun Demo.",
                "idempotency_key": idem_key,
                "direction": direction,
            }
            if persist_db:
                _safe_persist_event("ERROR", "AUTO_TRADE_BLOCKED", res["reason"], res)
            return res

        account = client.account_info()
        equity = float(getattr(account, "equity", 0.0) or 0.0)
        broker_positions = client.positions(config.broker_symbol)
        open_positions_count = len(broker_positions)

        symbol_info = client.symbol_info(config.broker_symbol)
        tick = client.tick(config.broker_symbol)
        symbol_meta = _symbol_meta_from_mt5(symbol_info)
        point = float(symbol_meta.get("point") or 0.0)

        bid = float(getattr(tick, "bid", 0.0) or 0.0)
        ask = float(getattr(tick, "ask", 0.0) or 0.0)
        entry_price = ask if direction == "BUY" else bid
        spread_points = ((ask - bid) / point) if (point > 0 and ask > 0 and bid > 0) else None

        time_msc = int(getattr(tick, "time_msc", 0) or 0)
        if time_msc > 0:
            tick_dt = datetime.fromtimestamp(time_msc / 1000.0, tz=timezone.utc)
        else:
            tick_ts = float(getattr(tick, "time", 0) or 0)
            tick_dt = datetime.fromtimestamp(tick_ts, tz=timezone.utc) if tick_ts > 0 else now
        quote_age_seconds = max(0.0, (now - tick_dt).total_seconds())

        # 6. Validate Lot, SL, TP, Stops-Level, Spread, Quote Freshness
        validation = validate_order_parameters(
            side=direction,
            entry=entry_price,
            stop_loss=signal.get("stop_loss"),
            take_profit=signal.get("take_profit"),
            equity=equity,
            symbol_meta=symbol_meta,
            lot_mode=config.lot_mode,
            fixed_lot=config.fixed_lot,
            risk_fraction=config.risk_fraction,
            spread_points=spread_points,
            max_spread_points=config.max_spread_points,
            quote_age_seconds=quote_age_seconds,
            max_quote_age_seconds=config.max_quote_age_seconds,
        )
        if not validation["valid"]:
            res = {
                "executed": False,
                "status": "REJECTED_VALIDATION",
                "reason": "; ".join(validation["errors"]),
                "errors": validation["errors"],
                "validation": validation,
                "idempotency_key": idem_key,
                "direction": direction,
            }
            if persist_db:
                _safe_persist_event("WARNING", "AUTO_TRADE_REJECTED", res["reason"], res)
            return res

        # 7. Risk Engine Gate
        risk_limits = RiskLimits(
            max_risk_per_trade=max(config.risk_fraction, 0.005),
            max_open_risk=config.max_open_risk,
            max_positions=config.max_positions,
        )
        risk_state = RiskState(
            open_risk_fraction=0.0,
            open_positions=open_positions_count,
            daily_pnl=0.0,
            equity=equity,
            kill_switch=ks.is_active(),
            seen_keys=idem.keys(),
        )
        risk_gate = evaluate_risk_gate(
            state=risk_state,
            limits=risk_limits,
            side=direction,
            entry=validation["entry"],
            stop_loss=validation["stop_loss"],
            take_profit=validation["take_profit"],
            proposed_risk_fraction=config.risk_fraction,
            idempotency_key=idem_key,
        )
        if not risk_gate["approved"]:
            res = {
                "executed": False,
                "status": "REJECTED_RISK",
                "reason": f"Ditolak risk gate: {', '.join(risk_gate['rejection_reasons'])}",
                "risk_gate": risk_gate,
                "idempotency_key": idem_key,
                "direction": direction,
            }
            if persist_db:
                _safe_persist_event("WARNING", "AUTO_TRADE_RISK_REJECTED", res["reason"], res)
            return res

        # 8. Dry-run or live MT5 Demo order_send
        if config.dry_run:
            idem.record(idem_key, {
                "instrument": instrument,
                "broker_symbol": config.broker_symbol,
                "timeframe": timeframe,
                "direction": direction,
                "volume": validation["lot"],
                "entry": validation["entry"],
                "stop_loss": validation["stop_loss"],
                "take_profit": validation["take_profit"],
                "status": "DRY_RUN_OK",
                "ticket": None,
            })
            res = {
                "executed": True,
                "dry_run": True,
                "status": "DRY_RUN_OK",
                "reason": (
                    f"[DRY-RUN] Validasi lolos: {direction} {validation['lot']} lot "
                    f"{config.broker_symbol} @ {validation['entry']} "
                    f"(SL {validation['stop_loss']}, TP {validation['take_profit']})"
                ),
                "idempotency_key": idem_key,
                "direction": direction,
                "volume": validation["lot"],
                "price": validation["entry"],
                "stop_loss": validation["stop_loss"],
                "take_profit": validation["take_profit"],
                "ticket": None,
            }
            if persist_db:
                _safe_persist_event("INFO", "AUTO_TRADE_DRY_RUN", res["reason"], res)
            return res

        order_res = client.submit_market_order(
            symbol=config.broker_symbol,
            side=direction,
            volume=validation["lot"],
            stop_loss=validation["stop_loss"],
            take_profit=validation["take_profit"],
            deviation=config.deviation_points,
            magic=config.magic_number,
            comment=f"MAQTIS_{timeframe}",
            demo_only=config.demo_only,
        )

        if not order_res.get("ok"):
            res = {
                "executed": False,
                "status": "BROKER_REJECTED",
                "reason": (
                    f"MT5 menolak order (retcode={order_res.get('retcode')}, "
                    f"comment={order_res.get('comment')})."
                ),
                "idempotency_key": idem_key,
                "direction": direction,
                "mt5_response": order_res,
            }
            if persist_db:
                _safe_persist_event("ERROR", "AUTO_TRADE_BROKER_REJECTED", res["reason"], res)
            return res

        idem.record(idem_key, {
            "instrument": instrument,
            "broker_symbol": config.broker_symbol,
            "timeframe": timeframe,
            "direction": direction,
            "volume": order_res["volume"],
            "entry": order_res["price"],
            "stop_loss": order_res["stop_loss"],
            "take_profit": order_res["take_profit"],
            "status": "FILLED",
            "ticket": order_res.get("order"),
            "deal": order_res.get("deal"),
            "retcode": order_res.get("retcode"),
        })

        if persist_db:
            try:
                persist_fn = _get_persist_mt5_order()
                if persist_fn is not None:
                    persist_fn(
                        instrument_code=instrument,
                        client_order_key=idem_key,
                        side=direction,
                        order_type="MARKET",
                        volume=order_res["volume"],
                        requested_price=order_res["requested_price"],
                        filled_price=order_res["price"],
                        stop_loss=order_res["stop_loss"],
                        take_profit=order_res["take_profit"],
                        status="FILLED",
                        mt5_ticket=order_res.get("order"),
                        broker_comment=order_res.get("comment", ""),
                    )
            except Exception:
                pass
            _safe_persist_event(
                "INFO",
                "AUTO_TRADE_EXECUTED",
                f"Order MT5 berhasil: {direction} {order_res['volume']} {config.broker_symbol} @ {order_res['price']}",
                {
                    "idempotency_key": idem_key,
                    "ticket": order_res.get("order"),
                    "deal": order_res.get("deal"),
                    "retcode": order_res.get("retcode"),
                    "volume": order_res["volume"],
                    "price": order_res["price"],
                    "stop_loss": order_res["stop_loss"],
                    "take_profit": order_res["take_profit"],
                },
            )

        return {
            "executed": True,
            "dry_run": False,
            "status": "FILLED",
            "reason": (
                f"Order MT5 berhasil: {direction} {order_res['volume']} lot "
                f"{config.broker_symbol} @ {order_res['price']} (ticket: {order_res.get('order')})"
            ),
            "idempotency_key": idem_key,
            "direction": direction,
            "volume": order_res["volume"],
            "price": order_res["price"],
            "stop_loss": order_res["stop_loss"],
            "take_profit": order_res["take_profit"],
            "ticket": order_res.get("order"),
            "deal": order_res.get("deal"),
            "retcode": order_res.get("retcode"),
        }

    if mt5_client is not None:
        return _run_with_client(mt5_client)

    client_cls = _get_mt5_client_class()
    with client_cls() as client:
        return _run_with_client(client)
