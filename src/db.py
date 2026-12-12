from sqlalchemy import create_engine, text
from src.config import settings
import json
import math
from datetime import datetime
import uuid
import pandas as pd
engine = create_engine(settings.database_url, pool_pre_ping=True, future=True)

def upsert_candles(df, instrument_code: str, timeframe: str) -> int:
    if df.empty:
        return 0
    with engine.begin() as conn:
        iid = conn.execute(text("SELECT instrument_id FROM instruments WHERE code=:c"), {"c": instrument_code}).scalar_one_or_none()
        if iid is None:
            raise ValueError(f"Instrument {instrument_code!r} is not registered in schema.sql")
        statement = text('''
                INSERT INTO market_candles
                (instrument_id,timeframe,candle_time,open,high,low,close,tick_volume,real_volume,spread_points,source)
                VALUES (:iid,:tf,:t,:o,:h,:l,:c,:tv,:rv,:sp,'MT5')
                ON CONFLICT(instrument_id,timeframe,candle_time) DO UPDATE SET
                open=EXCLUDED.open,high=EXCLUDED.high,low=EXCLUDED.low,close=EXCLUDED.close,
                tick_volume=EXCLUDED.tick_volume,real_volume=EXCLUDED.real_volume,spread_points=EXCLUDED.spread_points
            ''')
        records = []
        for row in df.to_dict(orient="records"):
            timestamp = row["candle_time"]
            if hasattr(timestamp, "to_pydatetime"):
                timestamp = timestamp.to_pydatetime()
            records.append({
                "iid": iid,
                "tf": timeframe,
                "t": timestamp,
                "o": row["open"],
                "h": row["high"],
                "l": row["low"],
                "c": row["close"],
                "tv": int(row["tick_volume"]) if not pd.isna(row["tick_volume"]) else None,
                "rv": int(row["real_volume"]) if not pd.isna(row["real_volume"]) else None,
                "sp": int(row["spread_points"]) if not pd.isna(row["spread_points"]) else None,
            })
        conn.execute(statement, records)
    return len(df)


def load_candles(instrument_code: str, timeframe: str, *, limit: int | None = None) -> pd.DataFrame:
    if limit is not None and int(limit) > 0:
        query = text("""
            SELECT c.candle_time, c.open, c.high, c.low, c.close,
                   c.tick_volume, c.real_volume, c.spread_points
            FROM market_candles c
            JOIN instruments i ON i.instrument_id = c.instrument_id
            WHERE i.code = :instrument AND c.timeframe = :timeframe
            ORDER BY c.candle_time DESC
            LIMIT :limit
        """)
        params = {"instrument": instrument_code, "timeframe": timeframe, "limit": int(limit)}
    else:
        query = text("""
            SELECT c.candle_time, c.open, c.high, c.low, c.close,
                   c.tick_volume, c.real_volume, c.spread_points
            FROM market_candles c
            JOIN instruments i ON i.instrument_id = c.instrument_id
            WHERE i.code = :instrument AND c.timeframe = :timeframe
            ORDER BY c.candle_time
        """)
        params = {"instrument": instrument_code, "timeframe": timeframe}
    with engine.connect() as conn:
        rows = conn.execute(query, params).mappings().all()
    if not rows:
        return pd.DataFrame(columns=[
            "candle_time", "open", "high", "low", "close",
            "tick_volume", "real_volume", "spread_points",
        ])
    out = pd.DataFrame(rows)
    out["candle_time"] = pd.to_datetime(out["candle_time"], utc=True)
    for column in ("open", "high", "low", "close"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out.sort_values("candle_time").reset_index(drop=True)


def upsert_features(df: pd.DataFrame, instrument_code: str, timeframe: str, feature_set_version: str) -> int:
    if df.empty:
        return 0
    with engine.begin() as conn:
        iid = conn.execute(
            text("SELECT instrument_id FROM instruments WHERE code=:c"),
            {"c": instrument_code},
        ).scalar_one_or_none()
        if iid is None:
            raise ValueError(f"Instrument {instrument_code!r} is not registered in schema.sql")

        for row in df.to_dict(orient="records"):
            timestamp = row["candle_time"]
            if hasattr(timestamp, "to_pydatetime"):
                timestamp = timestamp.to_pydatetime()
            features = {}
            for key, value in row.items():
                if key in ("candle_time", "open", "high", "low", "close",
                           "tick_volume", "real_volume", "spread_points"):
                    continue
                if value is None:
                    continue
                try:
                    if pd.isna(value):
                        continue
                except (TypeError, ValueError):
                    pass
                if hasattr(value, "item"):
                    value = value.item()
                if isinstance(value, float) and not math.isfinite(value):
                    continue
                features[key] = value
            conn.execute(text("""
                INSERT INTO feature_values
                    (instrument_id, timeframe, candle_time, feature_set_version, features)
                VALUES
                    (:iid, :tf, :timestamp, :version, CAST(:features AS JSONB))
                ON CONFLICT (instrument_id, timeframe, candle_time, feature_set_version)
                DO UPDATE SET features = EXCLUDED.features
            """), {
                "iid": iid,
                "tf": timeframe,
                "timestamp": timestamp,
                "version": feature_set_version,
                "features": json.dumps(features, default=str),
            })
    return len(df)


def load_feature_frames(
    instrument_code: str,
    timeframe: str,
    feature_set_version: str,
    *,
    limit: int | None = None,
) -> pd.DataFrame:
    order_clause = "ORDER BY c.candle_time DESC LIMIT :limit" if (limit is not None and int(limit) > 0) else "ORDER BY c.candle_time"
    query = text(f"""
        SELECT c.candle_time, c.open, c.high, c.low, c.close,
               c.tick_volume, c.real_volume, c.spread_points,
               f.features
        FROM market_candles c
        JOIN instruments i ON i.instrument_id = c.instrument_id
        LEFT JOIN feature_values f
          ON f.instrument_id = c.instrument_id
         AND f.timeframe = c.timeframe
         AND f.candle_time = c.candle_time
         AND f.feature_set_version = :version
        WHERE i.code = :instrument AND c.timeframe = :timeframe
        {order_clause}
    """)
    params: dict = {
        "instrument": instrument_code,
        "timeframe": timeframe,
        "version": feature_set_version,
    }
    if limit is not None and int(limit) > 0:
        params["limit"] = int(limit)
    with engine.connect() as conn:
        rows = conn.execute(query, params).mappings().all()
    if not rows:
        return pd.DataFrame()

    records = []
    for row in rows:
        record = dict(row)
        features = record.pop("features") or {}
        if isinstance(features, str):
            features = json.loads(features)
        record.update(features)
        records.append(record)
    out = pd.DataFrame(records)
    out["candle_time"] = pd.to_datetime(out["candle_time"], utc=True)
    for column in ("open", "high", "low", "close"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    return out.sort_values("candle_time").reset_index(drop=True)


def persist_model_run(
    instrument_code: str,
    timeframe: str,
    feature_set_version: str,
    model_name: str,
    model_version: str,
    artifact_uri: str | None,
    training_start: datetime | None,
    training_end: datetime | None,
    validation_metrics: dict,
    status: str = "VALIDATED",
) -> str:
    model_id = uuid.uuid4()
    with engine.begin() as conn:
        iid = conn.execute(
            text("SELECT instrument_id FROM instruments WHERE code=:c"),
            {"c": instrument_code},
        ).scalar_one_or_none()
        if iid is None:
            raise ValueError(f"Instrument {instrument_code!r} is not registered in schema.sql")
        conn.execute(text("""
            INSERT INTO model_registry
                (model_id, instrument_id, model_name, model_type, model_version,
                 artifact_uri, feature_set_version, training_start, training_end,
                 validation_metrics, status)
            VALUES
                (:model_id, :iid, :name, 'LOGISTIC_REGRESSION', :version,
                 :artifact, :feature_version, :training_start, :training_end,
                 CAST(:metrics AS JSONB), :status)
            ON CONFLICT (instrument_id, model_name, model_version)
            DO UPDATE SET
                artifact_uri = EXCLUDED.artifact_uri,
                feature_set_version = EXCLUDED.feature_set_version,
                training_start = EXCLUDED.training_start,
                training_end = EXCLUDED.training_end,
                validation_metrics = EXCLUDED.validation_metrics,
                status = EXCLUDED.status
        """), {
            "model_id": model_id,
            "iid": iid,
            "name": model_name,
            "version": model_version,
            "artifact": artifact_uri,
            "feature_version": feature_set_version,
            "training_start": training_start,
            "training_end": training_end,
            "metrics": json.dumps(validation_metrics, default=str),
            "status": status,
        })
        persisted_model_id = conn.execute(text("""
            SELECT model_id FROM model_registry
            WHERE instrument_id = :iid
              AND model_name = :name
              AND model_version = :version
        """), {
            "iid": iid,
            "name": model_name,
            "version": model_version,
        }).scalar_one()
    return str(persisted_model_id)


def persist_predictions(
    model_id: str,
    instrument_code: str,
    timeframe: str,
    predictions: pd.DataFrame,
) -> int:
    if predictions.empty:
        return 0
    with engine.begin() as conn:
        iid = conn.execute(
            text("SELECT instrument_id FROM instruments WHERE code=:c"),
            {"c": instrument_code},
        ).scalar_one_or_none()
        if iid is None:
            raise ValueError(f"Instrument {instrument_code!r} is not registered in schema.sql")

        for row in predictions.to_dict(orient="records"):
            timestamp = row["candle_time"]
            if hasattr(timestamp, "to_pydatetime"):
                timestamp = timestamp.to_pydatetime()
            conn.execute(text("""
                DELETE FROM model_predictions
                WHERE instrument_id = :iid
                  AND model_id = :model_id
                  AND timeframe = :tf
                  AND candle_time = :timestamp
            """), {
                "iid": iid,
                "model_id": uuid.UUID(model_id),
                "tf": timeframe,
                "timestamp": timestamp,
            })
            conn.execute(text("""
                INSERT INTO model_predictions
                    (instrument_id, model_id, timeframe, candle_time, prediction_type,
                     probability_buy, probability_sell, probability_no_trade,
                     predicted_regime, raw_output)
                VALUES
                    (:iid, :model_id, :tf, :timestamp, 'BREAKOUT',
                     :buy, :sell, :flat, NULL, CAST(:raw AS JSONB))
            """), {
                "iid": iid,
                "model_id": uuid.UUID(model_id),
                "tf": timeframe,
                "timestamp": timestamp,
                "buy": row.get("probability_BUY"),
                "sell": row.get("probability_SELL"),
                "flat": row.get("probability_FLAT"),
                "raw": json.dumps({
                    "predicted_label": row.get("predicted_label"),
                    "barrier_hit": row.get("barrier_hit"),
                }, default=str),
            })
    return len(predictions)


def persist_account_snapshot(account: dict) -> int:
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO account_snapshots
                (broker_server, account_login, currency, balance, equity,
                 margin, free_margin, margin_level)
            VALUES
                (:server, :login, :currency, :balance, :equity,
                 :margin, :free_margin, :margin_level)
        """), {
            "server": account.get("server"),
            "login": account.get("login"),
            "currency": account.get("currency"),
            "balance": account.get("balance"),
            "equity": account.get("equity"),
            "margin": account.get("margin"),
            "free_margin": account.get("free_margin"),
            "margin_level": account.get("margin_level"),
        })
    return 1


def persist_system_event(
    *,
    level: str,
    component: str,
    event_type: str,
    message: str,
    payload: dict | None = None,
) -> int:
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO system_events
                (level, component, event_type, message, payload)
            VALUES
                (:level, :component, :event_type, :message,
                 CAST(:payload AS JSONB))
        """), {
            "level": level,
            "component": component,
            "event_type": event_type,
            "message": message,
            "payload": json.dumps(payload or {}, default=str),
        })
    return 1


def persist_backtest_report(
    *,
    instrument_code: str,
    timeframe: str,
    report_path: str,
    model_version: str | None = None,
    model_type: str = "logistic",
    use_multitf: bool = False,
    confidence_threshold: float = 0.0,
    test_start: datetime | None = None,
    test_end: datetime | None = None,
    assumptions: dict | None = None,
    model_metrics: dict | None = None,
    rule_metrics: dict | None = None,
) -> int:
    normalized_path = str(report_path).replace("\\", "/")
    with engine.begin() as conn:
        iid = conn.execute(
            text("SELECT instrument_id FROM instruments WHERE code=:c"),
            {"c": instrument_code},
        ).scalar_one_or_none()
        if iid is None:
            raise ValueError(f"Instrument {instrument_code!r} is not registered in schema.sql")
        row_id = conn.execute(text("""
            INSERT INTO backtest_reports
                (instrument_id, timeframe, model_version, model_type, use_multitf,
                 confidence_threshold, report_path, test_start, test_end,
                 assumptions, model_metrics, rule_metrics)
            VALUES
                (:iid, :tf, :model_version, :model_type, :use_multitf,
                 :confidence_threshold, :report_path, :test_start, :test_end,
                 CAST(:assumptions AS JSONB), CAST(:model_metrics AS JSONB),
                 CAST(:rule_metrics AS JSONB))
            ON CONFLICT (report_path) DO UPDATE SET
                instrument_id = EXCLUDED.instrument_id,
                timeframe = EXCLUDED.timeframe,
                model_version = EXCLUDED.model_version,
                model_type = EXCLUDED.model_type,
                use_multitf = EXCLUDED.use_multitf,
                confidence_threshold = EXCLUDED.confidence_threshold,
                test_start = EXCLUDED.test_start,
                test_end = EXCLUDED.test_end,
                assumptions = EXCLUDED.assumptions,
                model_metrics = EXCLUDED.model_metrics,
                rule_metrics = EXCLUDED.rule_metrics,
                created_at = NOW()
            RETURNING report_id
        """), {
            "iid": iid,
            "tf": timeframe,
            "model_version": model_version,
            "model_type": model_type,
            "use_multitf": bool(use_multitf),
            "confidence_threshold": float(confidence_threshold),
            "report_path": normalized_path,
            "test_start": test_start,
            "test_end": test_end,
            "assumptions": json.dumps(assumptions or {}, default=str),
            "model_metrics": json.dumps(model_metrics or {}, default=str),
            "rule_metrics": json.dumps(rule_metrics or {}, default=str),
        }).scalar_one()
    return int(row_id)


def persist_mt5_order(
    *,
    instrument_code: str,
    client_order_key: str,
    side: str,
    order_type: str,
    volume: float,
    requested_price: float,
    filled_price: float | None,
    stop_loss: float,
    take_profit: float | None,
    status: str,
    mt5_ticket: int | None = None,
    broker_comment: str = "",
) -> int:
    key_uuid = uuid.uuid5(uuid.NAMESPACE_URL, str(client_order_key))
    with engine.begin() as conn:
        iid = conn.execute(
            text("SELECT instrument_id FROM instruments WHERE code=:c"),
            {"c": instrument_code},
        ).scalar_one_or_none()
        if iid is None:
            raise ValueError(f"Instrument {instrument_code!r} is not registered in schema.sql")
        order_id = conn.execute(text("""
            INSERT INTO orders
                (instrument_id, mt5_ticket, client_order_key, side, order_type,
                 volume, requested_price, filled_price, stop_loss, take_profit,
                 status, broker_comment, submitted_at)
            VALUES
                (:iid, :ticket, :client_key, :side, :order_type,
                 :volume, :req_price, :fill_price, :sl, :tp,
                 :status, :comment, NOW())
            ON CONFLICT (client_order_key) DO UPDATE SET
                mt5_ticket = COALESCE(EXCLUDED.mt5_ticket, orders.mt5_ticket),
                filled_price = COALESCE(EXCLUDED.filled_price, orders.filled_price),
                status = EXCLUDED.status,
                broker_comment = EXCLUDED.broker_comment,
                updated_at = NOW()
            RETURNING order_id
        """), {
            "iid": iid,
            "ticket": int(mt5_ticket) if mt5_ticket else None,
            "client_key": key_uuid,
            "side": str(side).upper(),
            "order_type": str(order_type),
            "volume": float(volume),
            "req_price": float(requested_price),
            "fill_price": float(filled_price) if filled_price is not None else None,
            "sl": float(stop_loss),
            "tp": float(take_profit) if take_profit is not None else None,
            "status": str(status),
            "comment": str(broker_comment),
        }).scalar_one()
    return int(order_id)
