import argparse
from loguru import logger
from src.config import settings
from src.data.mt5_client import MT5Client
from src.data.validation import validate_candles
from src.db import upsert_candles

def main():
    p = argparse.ArgumentParser(description="MAQTIS MT5 data-only collector")
    p.add_argument("--symbol",default=settings.mt5_symbol, help="Exact broker symbol in MT5, e.g. XAUUSD.a")
    p.add_argument("--instrument",default="XAUUSD", help="Canonical MAQTIS instrument code from schema.sql")
    p.add_argument("--timeframe",default=settings.mt5_timeframe)
    p.add_argument("--bars",type=int,default=500)
    a = p.parse_args()
    with MT5Client() as client:
        account = client.account_info()
        logger.info("MT5 connected: server={} login={} currency={}",account.server,account.login,account.currency)
        raw = client.fetch_rates(a.symbol,a.timeframe,a.bars)
    # Last row is the currently forming candle in MT5's position-based request.
    if len(raw) > 1: raw = raw.iloc[:-1].copy()
    clean = validate_candles(raw)
    n = upsert_candles(clean,a.instrument,a.timeframe)
    logger.info("Stored {} completed candles for broker symbol {} / MAQTIS code {} ({})",n,a.symbol,a.instrument,a.timeframe)

if __name__ == "__main__": main()
