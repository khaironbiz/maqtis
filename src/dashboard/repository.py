import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import bindparam, create_engine, text
from sqlalchemy.engine import Engine

from src.config import settings


engine = create_engine(settings.database_url, pool_pre_ping=True, future=True)
MAX_CANDLES = 5000


def _read(query, params: dict | None = None, db: Engine | None = None) -> list[dict]:
    with (db or engine).connect() as connection:
        statement = text(query) if isinstance(query, str) else query
        rows = connection.execute(statement, params or {}).mappings().all()
    return [dict(row) for row in rows]


def check_database(db: Engine | None = None) -> bool:
    rows = _read("SELECT 1 AS connected", db=db)
    return bool(rows and rows[0]["connected"] == 1)


def get_instruments(db: Engine | None = None) -> list[dict]:
    return _read("""
        SELECT i.code, i.broker_symbol, i.asset_class, i.enabled,
               COUNT(c.candle_id) AS candle_count,
               MAX(c.candle_time) AS latest_candle
        FROM instruments i
        LEFT JOIN market_candles c ON c.instrument_id = i.instrument_id
        GROUP BY i.instrument_id
        ORDER BY i.code
    """, db=db)


DISPLAY_TIMEFRAMES = ("D1", "H4", "H1", "M30", "M15")


def get_instrument_timeframe_counts(
    timeframes: tuple[str, ...] = DISPLAY_TIMEFRAMES,
    db: Engine | None = None,
) -> list[dict]:
    rows = _read("""
        SELECT i.code, i.broker_symbol, i.asset_class, i.enabled,
               c.timeframe, COUNT(c.candle_id) AS bar_count
        FROM instruments i
        LEFT JOIN market_candles c ON c.instrument_id = i.instrument_id
        GROUP BY i.instrument_id, i.code, i.broker_symbol, i.asset_class, i.enabled, c.timeframe
        ORDER BY i.code
    """, db=db)

    grouped: dict[str, dict] = {}
    for row in rows:
        code = str(row["code"])
        entry = grouped.get(code)
        if entry is None:
            entry = {
                "instrument": code,
                "broker_symbol": row.get("broker_symbol") or code,
                "asset_class": row.get("asset_class") or "",
                "enabled": bool(row.get("enabled")),
                **{tf: 0 for tf in timeframes},
            }
            grouped[code] = entry
        tf = row.get("timeframe")
        if tf in timeframes:
            entry[tf] = int(row.get("bar_count") or 0)

    result: list[dict] = []
    for index, entry in enumerate(grouped.values(), start=1):
        result.append({"no": index, **entry})
    return result


def get_timeframes(instrument: str, db: Engine | None = None) -> list[str]:
    rows = _read("""
        SELECT DISTINCT c.timeframe
        FROM market_candles c
        JOIN instruments i ON i.instrument_id = c.instrument_id
        WHERE i.code = :instrument
        ORDER BY c.timeframe
    """, {"instrument": instrument}, db)
    return [str(row["timeframe"]) for row in rows]


def get_market_data(
    instrument: str,
    timeframe: str,
    limit: int = 1000,
    db: Engine | None = None,
) -> pd.DataFrame:
    bounded_limit = max(1, min(int(limit), MAX_CANDLES))
    rows = _read("""
        SELECT c.candle_time, c.open, c.high, c.low, c.close,
               c.tick_volume, c.real_volume, c.spread_points
        FROM market_candles c
        JOIN instruments i ON i.instrument_id = c.instrument_id
        WHERE i.code = :instrument AND c.timeframe = :timeframe
        ORDER BY c.candle_time DESC
        LIMIT :limit
    """, {"instrument": instrument, "timeframe": timeframe, "limit": bounded_limit}, db)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["candle_time"] = pd.to_datetime(frame["candle_time"], utc=True)
        frame = frame.sort_values("candle_time").reset_index(drop=True)
    return frame


def get_feature_data(
    instrument: str,
    timeframe: str,
    candle_times: list,
    feature_set_version: str = "v1-basic-multitf",
    db: Engine | None = None,
) -> pd.DataFrame:
    if not candle_times:
        return pd.DataFrame()
    normalized_times = [
        value.isoformat(sep=" ")
        if isinstance(value, (pd.Timestamp, datetime))
        else value
        for value in candle_times
    ]
    query = text("""
        SELECT f.candle_time, f.features
        FROM feature_values f
        JOIN instruments i ON i.instrument_id = f.instrument_id
        WHERE i.code = :instrument
          AND f.timeframe = :timeframe
          AND f.feature_set_version = :version
          AND f.candle_time IN :times
        ORDER BY f.candle_time
    """).bindparams(bindparam("times", expanding=True))
    rows = _read(query, {
        "instrument": instrument,
        "timeframe": timeframe,
        "version": feature_set_version,
        "times": tuple(normalized_times),
    }, db)
    records = []
    for row in rows:
        features = row.get("features") or {}
        if isinstance(features, str):
            features = json.loads(features)
        records.append({"candle_time": pd.to_datetime(row["candle_time"], utc=True), **features})
    return pd.DataFrame(records)


def get_models(instrument: str | None = None, db: Engine | None = None) -> list[dict]:
    instrument_filter = "AND i.code = :instrument" if instrument else ""
    return _read(f"""
        SELECT i.code AS instrument, m.model_name, m.model_type, m.model_version,
               m.feature_set_version, m.training_start, m.training_end,
               m.validation_metrics, m.status, m.created_at
        FROM model_registry m
        JOIN instruments i ON i.instrument_id = m.instrument_id
        WHERE TRUE {instrument_filter}
        ORDER BY m.created_at DESC
        LIMIT 100
    """, {"instrument": instrument} if instrument else {}, db)


def get_predictions(
    instrument: str,
    timeframe: str,
    limit: int = 500,
    db: Engine | None = None,
) -> pd.DataFrame:
    rows = _read("""
        SELECT p.candle_time, p.prediction_type, p.probability_buy,
               p.probability_sell, p.probability_no_trade,
               p.predicted_regime, p.raw_output, m.model_version
        FROM model_predictions p
        JOIN instruments i ON i.instrument_id = p.instrument_id
        LEFT JOIN model_registry m ON m.model_id = p.model_id
        WHERE i.code = :instrument AND p.timeframe = :timeframe
        ORDER BY p.candle_time DESC
        LIMIT :limit
    """, {"instrument": instrument, "timeframe": timeframe, "limit": max(1, min(limit, 2000))}, db)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["candle_time"] = pd.to_datetime(frame["candle_time"], utc=True)
    return frame


def get_latest_risk_checks(instrument: str | None = None, db: Engine | None = None) -> list[dict]:
    instrument_filter = "AND i.code = :instrument" if instrument else ""
    return _read(f"""
        SELECT rc.checked_at, rc.approved, rc.risk_fraction, rc.risk_amount,
               rc.estimated_lot, rc.checks, rc.rejection_reason,
               s.direction, s.signal_time, i.code AS instrument
        FROM risk_checks rc
        LEFT JOIN trading_signals s ON s.signal_id = rc.signal_id
        LEFT JOIN instruments i ON i.instrument_id = s.instrument_id
        WHERE TRUE {instrument_filter}
        ORDER BY rc.checked_at DESC
        LIMIT 100
    """, {"instrument": instrument} if instrument else {}, db)


def get_latest_snapshots(limit: int = 20, db: Engine | None = None) -> list[dict]:
    return _read("""
        SELECT captured_at, broker_server, currency, balance, equity,
               margin, free_margin, margin_level
        FROM account_snapshots
        ORDER BY captured_at DESC
        LIMIT :limit
    """, {"limit": max(1, min(limit, 100))}, db)


def get_system_events(limit: int = 100, db: Engine | None = None) -> list[dict]:
    return _read("""
        SELECT event_time, level, component, event_type, message, payload
        FROM system_events
        ORDER BY event_time DESC
        LIMIT :limit
    """, {"limit": max(1, min(limit, 500))}, db)


def get_risk_events(limit: int = 100, db: Engine | None = None) -> list[dict]:
    return _read("""
        SELECT event_time, severity, event_type, details, resolved_at
        FROM risk_events
        ORDER BY event_time DESC
        LIMIT :limit
    """, {"limit": max(1, min(limit, 500))}, db)


def get_open_positions(instrument: str | None = None, db: Engine | None = None) -> list[dict]:
    instrument_filter = "AND i.code = :instrument" if instrument else ""
    return _read(f"""
        SELECT i.code AS instrument, p.mt5_position_ticket, p.side, p.volume,
               p.open_price, p.current_sl, p.current_tp, p.opened_at,
               p.last_synced_at
        FROM positions p
        JOIN instruments i ON i.instrument_id = p.instrument_id
        WHERE p.status = 'OPEN' {instrument_filter}
        ORDER BY p.opened_at DESC
        LIMIT 500
    """, {"instrument": instrument} if instrument else {}, db)


def get_orders(instrument: str | None = None, db: Engine | None = None) -> list[dict]:
    instrument_filter = "WHERE i.code = :instrument" if instrument else ""
    return _read(f"""
        SELECT i.code AS instrument, o.mt5_ticket, o.client_order_key, o.side,
               o.order_type, o.volume, o.requested_price, o.filled_price,
               o.stop_loss, o.take_profit, o.status, o.updated_at
        FROM orders o
        JOIN instruments i ON i.instrument_id = o.instrument_id
        {instrument_filter}
        ORDER BY o.updated_at DESC
        LIMIT 500
    """, {"instrument": instrument} if instrument else {}, db)


def list_backtest_reports(directory: str | Path = "artifacts") -> list[Path]:
    reports = Path(directory)
    if not reports.is_dir():
        return []
    return sorted(
        (path for path in reports.glob("*phase4-report*.json") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def get_backtest_reports(
    instrument_code: str,
    timeframe: str | None = None,
    db: Engine | None = None,
) -> list[dict]:
    if timeframe:
        sql = """
            SELECT b.report_id, i.code AS instrument, b.timeframe,
                   b.model_version, b.model_type, b.use_multitf,
                   b.confidence_threshold, b.report_path,
                   b.test_start, b.test_end,
                   b.assumptions, b.model_metrics, b.rule_metrics,
                   b.created_at
            FROM backtest_reports b
            JOIN instruments i ON i.instrument_id = b.instrument_id
            WHERE i.code = :instrument AND b.timeframe = :timeframe
            ORDER BY b.created_at DESC
        """
        params = {"instrument": instrument_code, "timeframe": timeframe}
    else:
        sql = """
            SELECT b.report_id, i.code AS instrument, b.timeframe,
                   b.model_version, b.model_type, b.use_multitf,
                   b.confidence_threshold, b.report_path,
                   b.test_start, b.test_end,
                   b.assumptions, b.model_metrics, b.rule_metrics,
                   b.created_at
            FROM backtest_reports b
            JOIN instruments i ON i.instrument_id = b.instrument_id
            WHERE i.code = :instrument
            ORDER BY b.created_at DESC
        """
        params = {"instrument": instrument_code}
    rows = _read(sql, params, db=db)
    results = []
    for row in rows:
        item = dict(row)
        for field in ("assumptions", "model_metrics", "rule_metrics"):
            value = item.get(field)
            if isinstance(value, str):
                item[field] = json.loads(value)
        results.append(item)
    return results


def load_backtest_report(path: str | Path, directory: str | Path = "artifacts") -> dict:
    candidate = Path(path)
    root = Path(directory).resolve()
    candidate = candidate.resolve()
    if candidate.parent != root:
        raise ValueError("Backtest report must be located in the artifacts directory")
    if "phase4-report" not in candidate.name:
        raise ValueError("Only Phase 4 report files can be loaded")
    if candidate.suffix.lower() != ".json":
        raise ValueError("Backtest report must be JSON")
    if candidate.stat().st_size > 25_000_000:
        raise ValueError("Backtest report exceeds the 25 MB dashboard limit")
    with candidate.open("r", encoding="utf-8") as file:
        report = json.load(file)
    if not isinstance(report, dict):
        raise ValueError("Backtest report root must be a JSON object")
    return report
