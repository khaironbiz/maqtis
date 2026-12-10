from types import SimpleNamespace

import pytest

from src.dashboard.live_feed import quote_snapshot


def test_quote_snapshot_uses_last_trade_and_reports_bid_ask_spread():
    tick = SimpleNamespace(
        bid=100.0,
        ask=100.2,
        last=100.1,
        time=1796900000,
        time_msc=1796900000123,
    )
    quote = quote_snapshot(tick)
    assert quote["price"] == 100.1
    assert quote["mid"] == 100.1
    assert quote["spread"] == pytest.approx(0.2)
    assert quote["quote_time"].microsecond == 123000


def test_quote_snapshot_falls_back_to_mid_and_rejects_empty_tick():
    tick = SimpleNamespace(bid=100.0, ask=100.2, last=0, time=1796900000, time_msc=0)
    assert quote_snapshot(tick)["price"] == pytest.approx(100.1)
    with pytest.raises(ValueError):
        quote_snapshot(SimpleNamespace(bid=0, ask=0, last=0, time=0, time_msc=0))
