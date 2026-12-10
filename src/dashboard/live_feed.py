from datetime import datetime, timezone

from src.data.mt5_client import MT5Client


def quote_snapshot(tick) -> dict:
    bid = float(getattr(tick, "bid", 0.0) or 0.0)
    ask = float(getattr(tick, "ask", 0.0) or 0.0)
    last = float(getattr(tick, "last", 0.0) or 0.0)
    if bid <= 0 and ask <= 0 and last <= 0:
        raise ValueError("MT5 returned a tick without a usable price")

    mid = (bid + ask) / 2 if bid > 0 and ask > 0 else last or bid or ask
    price = last if last > 0 else mid
    time_msc = int(getattr(tick, "time_msc", 0) or 0)
    if time_msc > 0:
        quote_time = datetime.fromtimestamp(time_msc / 1000, tz=timezone.utc)
    else:
        quote_time = datetime.fromtimestamp(
            float(getattr(tick, "time", 0)),
            tz=timezone.utc,
        )
    return {
        "bid": bid or None,
        "ask": ask or None,
        "last": last or None,
        "mid": mid,
        "price": price,
        "spread": ask - bid if bid > 0 and ask > 0 else None,
        "quote_time": quote_time,
    }


def read_live_quote(symbol: str) -> dict:
    if not symbol.strip():
        raise ValueError("Broker symbol cannot be empty")
    with MT5Client() as client:
        tick = client.tick(symbol.strip())
    return quote_snapshot(tick)
