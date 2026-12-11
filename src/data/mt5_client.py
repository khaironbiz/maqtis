import pandas as pd
from src.config import settings

class MT5Client:
    def __enter__(self):
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise RuntimeError(
                "MetaTrader 5 is available only on Windows and cannot be used by this Linux Docker container"
            ) from exc
        self._mt5 = mt5
        self._timeframes = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1,
        }
        kwargs = {}
        if settings.mt5_path: kwargs["path"] = settings.mt5_path
        if settings.mt5_login and settings.mt5_password and settings.mt5_server:
            kwargs.update(login=settings.mt5_login,password=settings.mt5_password,server=settings.mt5_server)
        if not mt5.initialize(**kwargs):
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
        return self

    def __exit__(self, exc_type, exc, tb):
        mt5 = getattr(self, "_mt5", None)
        if mt5 is not None:
            mt5.shutdown()

    def account_info(self):
        info = self._mt5.account_info()
        if info is None: raise RuntimeError(f"MT5 account_info failed: {self._mt5.last_error()}")
        return info

    def fetch_rates(self, symbol: str, timeframe: str, bars: int = 500) -> pd.DataFrame:
        if timeframe not in self._timeframes: raise ValueError(f"Unsupported timeframe: {timeframe}")
        if not self._mt5.symbol_select(symbol, True): raise RuntimeError(f"symbol_select failed: {self._mt5.last_error()}")
        rates = self._mt5.copy_rates_from_pos(symbol, self._timeframes[timeframe], 0, bars)
        if rates is None or len(rates) == 0: raise RuntimeError(f"No rates: {self._mt5.last_error()}")
        return self._rates_frame(rates)

    def fetch_rates_range(self, symbol: str, timeframe: str, date_from, date_to) -> pd.DataFrame:
        if timeframe not in self._timeframes:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        if date_from.tzinfo is None or date_to.tzinfo is None:
            raise ValueError("MT5 history range timestamps must be timezone-aware")
        if date_from >= date_to:
            raise ValueError("History range start must precede end")
        if not self._mt5.symbol_select(symbol, True):
            raise RuntimeError(f"symbol_select failed: {self._mt5.last_error()}")
        rates = self._mt5.copy_rates_range(
            symbol,
            self._timeframes[timeframe],
            date_from,
            date_to,
        )
        if rates is None:
            raise RuntimeError(f"copy_rates_range failed: {self._mt5.last_error()}")
        if len(rates) == 0:
            return pd.DataFrame(columns=[
                "candle_time", "open", "high", "low", "close",
                "tick_volume", "real_volume", "spread_points",
            ])
        return self._rates_frame(rates)

    @staticmethod
    def _rates_frame(rates) -> pd.DataFrame:
        df = pd.DataFrame(rates)
        df["candle_time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        return df[["candle_time","open","high","low","close","tick_volume","real_volume","spread"]].rename(columns={"spread":"spread_points"})

    def is_demo_account(self) -> bool:
        account = self.account_info()
        trade_mode = getattr(account, "trade_mode", None)
        demo_mode = getattr(self._mt5, "ACCOUNT_TRADE_MODE_DEMO", None)
        if demo_mode is not None and trade_mode is not None:
            return trade_mode == demo_mode
        return str(getattr(account, "server", "")).lower().find("demo") >= 0

    def positions(self, symbol: str | None = None):
        if symbol:
            positions = self._mt5.positions_get(symbol=symbol)
        else:
            positions = self._mt5.positions_get()
        if positions is None:
            error = self._mt5.last_error()
            if error and error[0] != 0:
                raise RuntimeError(f"positions_get failed: {error}")
            return []
        return list(positions)

    def orders(self, symbol: str | None = None):
        if symbol:
            orders = self._mt5.orders_get(symbol=symbol)
        else:
            orders = self._mt5.orders_get()
        if orders is None:
            error = self._mt5.last_error()
            if error and error[0] != 0:
                raise RuntimeError(f"orders_get failed: {error}")
            return []
        return list(orders)

    def symbol_info(self, symbol: str):
        if not self._mt5.symbol_select(symbol, True):
            raise RuntimeError(f"symbol_select failed: {self._mt5.last_error()}")
        info = self._mt5.symbol_info(symbol)
        if info is None:
            raise RuntimeError(f"symbol_info failed: {self._mt5.last_error()}")
        return info

    def tick(self, symbol: str):
        if not self._mt5.symbol_select(symbol, True):
            raise RuntimeError(f"symbol_select failed: {self._mt5.last_error()}")
        tick = self._mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(f"symbol_info_tick failed: {self._mt5.last_error()}")
        return tick

    def _resolve_filling_mode(self, symbol_info) -> int:
        filling_mode = int(getattr(symbol_info, "filling_mode", 0) or 0)
        fok_flag = int(getattr(self._mt5, "SYMBOL_FILLING_FOK", 1))
        ioc_flag = int(getattr(self._mt5, "SYMBOL_FILLING_IOC", 2))
        if filling_mode & ioc_flag:
            return int(getattr(self._mt5, "ORDER_FILLING_IOC", 1))
        if filling_mode & fok_flag:
            return int(getattr(self._mt5, "ORDER_FILLING_FOK", 0))
        return int(getattr(self._mt5, "ORDER_FILLING_RETURN", 2))

    def submit_market_order(
        self,
        *,
        symbol: str,
        side: str,
        volume: float,
        stop_loss: float,
        take_profit: float | None = None,
        deviation: int = 20,
        magic: int = 260400,
        comment: str = "MAQTIS_AUTO",
        demo_only: bool = True,
    ) -> dict:
        side_upper = str(side).upper()
        if side_upper not in ("BUY", "SELL"):
            raise ValueError(f"Unsupported order side: {side!r}")
        if demo_only and not self.is_demo_account():
            raise RuntimeError(
                "Auto-trade diblokir: akun MT5 terhubung bukan akun Demo."
            )

        info = self.symbol_info(symbol)
        tick = self.tick(symbol)
        price = float(tick.ask if side_upper == "BUY" else tick.bid)
        if price <= 0:
            raise RuntimeError(f"Invalid live quote price for {symbol}: {price}")

        order_type = (
            self._mt5.ORDER_TYPE_BUY
            if side_upper == "BUY"
            else self._mt5.ORDER_TYPE_SELL
        )
        request = {
            "action": self._mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(volume),
            "type": order_type,
            "price": price,
            "sl": float(stop_loss),
            "deviation": int(deviation),
            "magic": int(magic),
            "comment": str(comment)[:31],
            "type_time": self._mt5.ORDER_TIME_GTC,
            "type_filling": self._resolve_filling_mode(info),
        }
        if take_profit is not None:
            request["tp"] = float(take_profit)

        result = self._mt5.order_send(request)
        if result is None:
            raise RuntimeError(f"MT5 order_send returned None: {self._mt5.last_error()}")

        retcode = int(getattr(result, "retcode", -1))
        done_codes = {
            int(getattr(self._mt5, "TRADE_RETCODE_DONE", 10009)),
            int(getattr(self._mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)),
        }
        return {
            "ok": retcode in done_codes,
            "retcode": retcode,
            "order": getattr(result, "order", None),
            "deal": getattr(result, "deal", None),
            "volume": float(getattr(result, "volume", volume) or volume),
            "price": float(getattr(result, "price", price) or price),
            "requested_price": price,
            "stop_loss": float(stop_loss),
            "take_profit": float(take_profit) if take_profit is not None else None,
            "comment": str(getattr(result, "comment", "") or ""),
            "request": request,
        }
