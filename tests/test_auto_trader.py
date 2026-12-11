from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from src.data.mt5_client import MT5Client
from src.execution.auto_trader import (
    AutoTradeConfig,
    AutoTradeSwitch,
    IdempotencyStore,
    execute_signal_on_mt5,
    make_idempotency_key,
    validate_order_parameters,
)
from src.execution.guard import PersistentKillSwitch


class FakeMT5Client:
    def __init__(
        self,
        *,
        demo: bool = True,
        equity: float = 10_000.0,
        bid: float = 2650.00,
        ask: float = 2650.20,
        open_positions: list | None = None,
        retcode: int = 10009,
        stops_level: int = 10,
        tick_time: datetime | None = None,
    ):
        self._demo = demo
        self._equity = equity
        self._bid = bid
        self._ask = ask
        self._positions = open_positions or []
        self._retcode = retcode
        self._stops_level = stops_level
        self._tick_time = tick_time or datetime(2026, 12, 11, 9, 0, 0, tzinfo=timezone.utc)
        self.submitted_orders: list[dict] = []

    def is_demo_account(self) -> bool:
        return self._demo

    def account_info(self):
        return SimpleNamespace(equity=self._equity, balance=self._equity, server="Broker-Demo")

    def positions(self, symbol: str | None = None):
        return list(self._positions)

    def symbol_info(self, symbol: str):
        return SimpleNamespace(
            digits=2,
            point=0.01,
            trade_tick_size=0.01,
            trade_tick_value=1.0,
            trade_contract_size=100.0,
            volume_min=0.01,
            volume_max=10.0,
            volume_step=0.01,
            trade_stops_level=self._stops_level,
        )

    def tick(self, symbol: str):
        return SimpleNamespace(
            bid=self._bid,
            ask=self._ask,
            time=int(self._tick_time.timestamp()),
            time_msc=int(self._tick_time.timestamp() * 1000),
        )

    def submit_market_order(self, **kwargs):
        self.submitted_orders.append(kwargs)
        ok = self._retcode in (10009, 10010)
        return {
            "ok": ok,
            "retcode": self._retcode,
            "order": 987654 if ok else None,
            "deal": 123456 if ok else None,
            "volume": kwargs["volume"],
            "price": self._ask if kwargs["side"] == "BUY" else self._bid,
            "requested_price": self._ask if kwargs["side"] == "BUY" else self._bid,
            "stop_loss": kwargs["stop_loss"],
            "take_profit": kwargs.get("take_profit"),
            "comment": "Request executed" if ok else "Rejected",
        }


def _sample_signal(direction: str = "BUY") -> dict:
    return {
        "instrument": "XAUUSD",
        "timeframe": "M15",
        "model_file": "XAUUSD_M15_test.joblib",
        "candle_time": "2026-12-11T09:00:00+00:00",
        "direction": direction,
        "entry_price": 2650.00,
        "stop_loss": 2645.00 if direction == "BUY" else 2655.00,
        "take_profit": 2660.00 if direction == "BUY" else 2640.00,
    }


def test_auto_trade_switch_defaults_to_off_and_fails_closed(tmp_path):
    switch_path = tmp_path / "switch.json"
    sw = AutoTradeSwitch(switch_path)
    assert sw.is_enabled() is False

    # Corrupt file must still fail closed (OFF)
    switch_path.write_text("{corrupt json", encoding="utf-8")
    assert sw.is_enabled() is False

    sw.set_enabled(True, config=AutoTradeConfig(fixed_lot=0.05))
    assert sw.is_enabled() is True
    assert sw.read()["config"]["fixed_lot"] == 0.05

    sw.set_enabled(False)
    assert sw.is_enabled() is False


def test_validate_order_parameters_checks_sl_tp_stops_spread_quote_and_lot():
    meta = {
        "digits": 2,
        "point": 0.01,
        "trade_tick_size": 0.01,
        "trade_tick_value": 1.0,
        "trade_contract_size": 100.0,
        "volume_min": 0.01,
        "volume_max": 5.0,
        "volume_step": 0.01,
        "trade_stops_level": 50,  # 0.50 minimum distance
    }

    ok = validate_order_parameters(
        side="BUY",
        entry=2650.20,
        stop_loss=2645.00,
        take_profit=2660.00,
        equity=10_000.0,
        symbol_meta=meta,
        lot_mode="fixed",
        fixed_lot=0.02,
        spread_points=20.0,
        max_spread_points=50.0,
        quote_age_seconds=2.0,
        max_quote_age_seconds=30.0,
    )
    assert ok["valid"] is True
    assert ok["lot"] == 0.02

    # Invalid SL side, stops_level, spread, quote age, and lot below min
    bad = validate_order_parameters(
        side="BUY",
        entry=2650.20,
        stop_loss=2651.00,  # above entry for BUY
        take_profit=2650.40,  # closer than stops_level (0.50)
        equity=10_000.0,
        symbol_meta=meta,
        lot_mode="fixed",
        fixed_lot=0.001,  # below volume_min
        spread_points=80.0,
        max_spread_points=50.0,
        quote_age_seconds=45.0,
        max_quote_age_seconds=30.0,
    )
    assert bad["valid"] is False
    assert len(bad["errors"]) >= 4


def test_execute_signal_skips_when_switch_off(tmp_path):
    sw = AutoTradeSwitch(tmp_path / "switch.json")
    ks = PersistentKillSwitch(tmp_path / "ks.json")
    idem = IdempotencyStore(tmp_path / "idem.json")
    client = FakeMT5Client()

    res = execute_signal_on_mt5(
        signal=_sample_signal("BUY"),
        config=AutoTradeConfig(),
        switch=sw,
        kill_switch=ks,
        idempotency_store=idem,
        mt5_client=client,
        persist_db=False,
    )
    assert res["executed"] is False
    assert res["status"] == "SKIPPED_SWITCH_OFF"
    assert client.submitted_orders == []


def test_execute_signal_blocked_by_kill_switch(tmp_path):
    sw = AutoTradeSwitch(tmp_path / "switch.json")
    sw.set_enabled(True)
    ks = PersistentKillSwitch(tmp_path / "ks.json")
    ks.activate("Emergency stop")
    idem = IdempotencyStore(tmp_path / "idem.json")
    client = FakeMT5Client()

    res = execute_signal_on_mt5(
        signal=_sample_signal("BUY"),
        config=AutoTradeConfig(),
        switch=sw,
        kill_switch=ks,
        idempotency_store=idem,
        mt5_client=client,
        persist_db=False,
    )
    assert res["executed"] is False
    assert res["status"] == "BLOCKED_KILL_SWITCH"
    assert client.submitted_orders == []


def test_execute_signal_blocked_on_non_demo_account(tmp_path):
    sw = AutoTradeSwitch(tmp_path / "switch.json")
    sw.set_enabled(True)
    ks = PersistentKillSwitch(tmp_path / "ks.json")
    idem = IdempotencyStore(tmp_path / "idem.json")
    client = FakeMT5Client(demo=False)

    res = execute_signal_on_mt5(
        signal=_sample_signal("BUY"),
        config=AutoTradeConfig(demo_only=True),
        switch=sw,
        kill_switch=ks,
        idempotency_store=idem,
        mt5_client=client,
        persist_db=False,
    )
    assert res["executed"] is False
    assert res["status"] == "BLOCKED_NON_DEMO"
    assert client.submitted_orders == []


def test_execute_signal_succeeds_and_enforces_idempotency(tmp_path):
    now = datetime(2026, 12, 11, 9, 0, 5, tzinfo=timezone.utc)
    sw = AutoTradeSwitch(tmp_path / "switch.json")
    sw.set_enabled(True)
    ks = PersistentKillSwitch(tmp_path / "ks.json")
    idem = IdempotencyStore(tmp_path / "idem.json")
    client = FakeMT5Client(demo=True, tick_time=datetime(2026, 12, 11, 9, 0, 0, tzinfo=timezone.utc))
    cfg = AutoTradeConfig(fixed_lot=0.02, demo_only=True, dry_run=False)

    first = execute_signal_on_mt5(
        signal=_sample_signal("BUY"),
        config=cfg,
        switch=sw,
        kill_switch=ks,
        idempotency_store=idem,
        mt5_client=client,
        persist_db=False,
        now_utc=now,
    )
    assert first["executed"] is True
    assert first["status"] == "FILLED"
    assert first["ticket"] == 987654
    assert len(client.submitted_orders) == 1
    assert client.submitted_orders[0]["volume"] == 0.02

    # Second attempt for the same signal must be skipped by idempotency
    second = execute_signal_on_mt5(
        signal=_sample_signal("BUY"),
        config=cfg,
        switch=sw,
        kill_switch=ks,
        idempotency_store=idem,
        mt5_client=client,
        persist_db=False,
        now_utc=now,
    )
    assert second["executed"] is False
    assert second["status"] == "SKIPPED_DUPLICATE"
    assert len(client.submitted_orders) == 1


def test_execute_signal_rejects_when_max_positions_reached(tmp_path):
    now = datetime(2026, 12, 11, 9, 0, 5, tzinfo=timezone.utc)
    sw = AutoTradeSwitch(tmp_path / "switch.json")
    sw.set_enabled(True)
    ks = PersistentKillSwitch(tmp_path / "ks.json")
    idem = IdempotencyStore(tmp_path / "idem.json")
    client = FakeMT5Client(
        demo=True,
        open_positions=[SimpleNamespace(ticket=111)],
        tick_time=datetime(2026, 12, 11, 9, 0, 0, tzinfo=timezone.utc),
    )

    res = execute_signal_on_mt5(
        signal=_sample_signal("BUY"),
        config=AutoTradeConfig(max_positions=1),
        switch=sw,
        kill_switch=ks,
        idempotency_store=idem,
        mt5_client=client,
        persist_db=False,
        now_utc=now,
    )
    assert res["executed"] is False
    assert res["status"] == "REJECTED_RISK"
    assert client.submitted_orders == []


def test_mt5_client_submit_market_order_builds_request_and_checks_demo():
    captured = {}

    class StubMT5:
        ACCOUNT_TRADE_MODE_DEMO = 0
        TRADE_ACTION_DEAL = 1
        ORDER_TYPE_BUY = 0
        ORDER_TYPE_SELL = 1
        ORDER_TIME_GTC = 0
        SYMBOL_FILLING_FOK = 1
        SYMBOL_FILLING_IOC = 2
        ORDER_FILLING_FOK = 0
        ORDER_FILLING_IOC = 1
        ORDER_FILLING_RETURN = 2
        TRADE_RETCODE_DONE = 10009
        TRADE_RETCODE_DONE_PARTIAL = 10010

        def __init__(self, demo: bool = True):
            self.demo = demo

        def account_info(self):
            return SimpleNamespace(trade_mode=0 if self.demo else 2, server="Demo" if self.demo else "Real")

        def symbol_select(self, symbol, enable):
            return True

        def symbol_info(self, symbol):
            return SimpleNamespace(filling_mode=2)

        def symbol_info_tick(self, symbol):
            return SimpleNamespace(bid=2650.0, ask=2650.2)

        def order_send(self, request):
            captured["request"] = request
            return SimpleNamespace(retcode=10009, order=555, deal=666, volume=request["volume"], price=request["price"], comment="OK")

        def last_error(self):
            return (0, "OK")

    client = MT5Client()
    client._mt5 = StubMT5(demo=True)
    res = client.submit_market_order(
        symbol="XAUUSD",
        side="BUY",
        volume=0.01,
        stop_loss=2645.0,
        take_profit=2660.0,
        demo_only=True,
    )
    assert res["ok"] is True
    assert res["order"] == 555
    assert captured["request"]["price"] == 2650.2
    assert captured["request"]["type_filling"] == StubMT5.ORDER_FILLING_IOC

    # Non-demo account must raise RuntimeError when demo_only=True
    client._mt5 = StubMT5(demo=False)
    with pytest.raises(RuntimeError, match="Demo"):
        client.submit_market_order(
            symbol="XAUUSD",
            side="BUY",
            volume=0.01,
            stop_loss=2645.0,
            demo_only=True,
        )
