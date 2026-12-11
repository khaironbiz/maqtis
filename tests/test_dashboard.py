import json

import pytest
from sqlalchemy import create_engine, text

from src.dashboard import repository


@pytest.fixture
def dashboard_db():
    db = create_engine("sqlite+pysqlite:///:memory:", future=True)
    with db.begin() as connection:
        connection.execute(text("""
            CREATE TABLE instruments (
                instrument_id INTEGER PRIMARY KEY,
                code TEXT NOT NULL,
                broker_symbol TEXT,
                asset_class TEXT,
                enabled BOOLEAN
            )
        """))
        connection.execute(text("""
            CREATE TABLE market_candles (
                candle_id INTEGER PRIMARY KEY,
                instrument_id INTEGER,
                timeframe TEXT,
                candle_time TEXT,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                tick_volume INTEGER,
                real_volume INTEGER,
                spread_points INTEGER
            )
        """))
        connection.execute(text("""
            CREATE TABLE feature_values (
                instrument_id INTEGER,
                timeframe TEXT,
                candle_time TEXT,
                feature_set_version TEXT,
                features TEXT
            )
        """))
        connection.execute(text("""
            CREATE TABLE model_registry (
                model_id TEXT,
                instrument_id INTEGER,
                model_name TEXT,
                model_type TEXT,
                model_version TEXT,
                feature_set_version TEXT,
                training_start TEXT,
                training_end TEXT,
                validation_metrics TEXT,
                status TEXT,
                created_at TEXT
            )
        """))
        connection.execute(text("""
            CREATE TABLE model_predictions (
                candle_time TEXT,
                prediction_type TEXT,
                probability_buy REAL,
                probability_sell REAL,
                probability_no_trade REAL,
                predicted_regime TEXT,
                raw_output TEXT,
                model_version TEXT,
                instrument_id INTEGER,
                timeframe TEXT,
                model_id TEXT
            )
        """))
        connection.execute(text("""
            INSERT INTO instruments VALUES (1, 'XAUUSD', 'XAUUSD', 'METAL', 1)
        """))
        connection.execute(text("""
            INSERT INTO market_candles VALUES
                (1, 1, 'M15', '2026-12-10 10:00:00+00:00', 100, 102, 99, 101, 50, 0, 20),
                (2, 1, 'M15', '2026-12-10 10:15:00+00:00', 101, 103, 100, 102, 60, 0, 22)
        """))
        connection.execute(text("""
            INSERT INTO feature_values VALUES
                (:iid, :tf, :time, :version, :features)
        """), [
            {"iid": 1, "tf": "M15", "time": "2026-12-10 10:00:00+00:00",
             "version": "v1-basic-multitf", "features": '{"ema_20": 100.5}'},
            {"iid": 1, "tf": "M15", "time": "2026-12-10 10:15:00+00:00",
             "version": "v1-basic-multitf", "features": '{"ema_20": 101.5}'},
        ])
        connection.execute(text("""
            INSERT INTO model_registry VALUES
                (:model_id, :iid, :name, :type, :version, :feature_version,
                 :training_start, :training_end, :metrics, :status, :created_at)
        """), {
            "model_id": "m1",
            "iid": 1,
            "name": "breakout",
            "type": "LOGISTIC_REGRESSION",
            "version": "v1",
            "feature_version": "v1-basic-multitf",
            "training_start": "2026-01-01",
            "training_end": "2026-02-01",
            "metrics": '{"validation":{"log_loss":1.2}}',
            "status": "DEVELOPMENT",
            "created_at": "2026-02-02",
        })
        connection.execute(text("""
            INSERT INTO model_predictions VALUES
                (:time, :type, :buy, :sell, :flat, :regime, :raw,
                 :version, :iid, :tf, :model_id)
        """), {
            "time": "2026-12-10 10:15:00+00:00",
            "type": "BREAKOUT",
            "buy": 0.4,
            "sell": 0.3,
            "flat": 0.3,
            "regime": None,
            "raw": '{"predicted_label":"BUY"}',
            "version": "v1",
            "iid": 1,
            "tf": "M15",
            "model_id": "m1",
        })
    yield db
    db.dispose()


def test_repository_reads_market_data_and_features(dashboard_db):
    assert repository.check_database(dashboard_db)
    instruments = repository.get_instruments(dashboard_db)
    assert instruments[0]["code"] == "XAUUSD"
    assert instruments[0]["candle_count"] == 2
    assert repository.get_timeframes("XAUUSD", dashboard_db) == ["M15"]

    candles = repository.get_market_data("XAUUSD", "M15", limit=1, db=dashboard_db)
    assert len(candles) == 1
    assert candles.iloc[0]["close"] == 102
    features = repository.get_feature_data(
        "XAUUSD",
        "M15",
        [candles.iloc[0]["candle_time"]],
        db=dashboard_db,
    )
    assert features.iloc[0]["ema_20"] == 101.5


def test_repository_reads_model_metrics_and_predictions(dashboard_db):
    models = repository.get_models("XAUUSD", dashboard_db)
    assert len(models) == 1
    metrics = models[0]["validation_metrics"]
    if isinstance(metrics, str):
        metrics = json.loads(metrics)
    assert metrics["validation"]["log_loss"] == 1.2

    predictions = repository.get_predictions("XAUUSD", "M15", db=dashboard_db)
    assert len(predictions) == 1
    assert predictions.iloc[0]["probability_buy"] == 0.4


def test_report_loader_only_reads_phase4_json_inside_artifacts(tmp_path):
    report_file = tmp_path / "phase4-report.json"
    report_file.write_text('{"instrument":"XAUUSD"}', encoding="utf-8")
    assert repository.load_backtest_report(report_file, tmp_path)["instrument"] == "XAUUSD"
    outside = tmp_path.parent / "other.json"
    outside.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        repository.load_backtest_report(outside, tmp_path)


def test_repository_reads_backtest_reports_by_instrument_and_timeframe(dashboard_db):
    with dashboard_db.begin() as connection:
        connection.execute(text("""
            CREATE TABLE backtest_reports (
                report_id INTEGER PRIMARY KEY,
                instrument_id INTEGER,
                timeframe TEXT,
                model_version TEXT,
                model_type TEXT,
                use_multitf BOOLEAN,
                confidence_threshold REAL,
                report_path TEXT,
                test_start TEXT,
                test_end TEXT,
                assumptions TEXT,
                model_metrics TEXT,
                rule_metrics TEXT,
                created_at TEXT
            )
        """))
        connection.execute(text("""
            INSERT INTO backtest_reports VALUES
                (:id, :iid, :tf, :ver, :mtype, :mtf, :thr, :path,
                 :ts, :te, :assump, :mmet, :rmet, :created)
        """), [
            {
                "id": 1, "iid": 1, "tf": "M15", "ver": "phase3-lgbm-v1",
                "mtype": "lightgbm", "mtf": 1, "thr": 0.55,
                "path": "artifacts/phase4-report-xauusd-m15-phase3-lgbm-v1.json",
                "ts": "2026-02-01", "te": "2026-12-10",
                "assump": '{"initial_equity":10000}',
                "mmet": '{"trade_count":100,"net_pnl":250.5,"win_rate":42.0}',
                "rmet": '{"trade_count":200,"net_pnl":-50.0,"win_rate":30.0}',
                "created": "2026-12-10 23:00:00+00:00",
            },
            {
                "id": 2, "iid": 1, "tf": "H1", "ver": "phase3-v1",
                "mtype": "logistic", "mtf": 0, "thr": 0.0,
                "path": "artifacts/phase4-report-xauusd-h1-phase3-v1.json",
                "ts": "2026-02-01", "te": "2026-12-10",
                "assump": '{"initial_equity":10000}',
                "mmet": '{"trade_count":50,"net_pnl":100.0,"win_rate":38.0}',
                "rmet": '{}',
                "created": "2026-12-10 22:00:00+00:00",
            },
        ])

    m15_only = repository.get_backtest_reports("XAUUSD", "M15", db=dashboard_db)
    assert len(m15_only) == 1
    assert m15_only[0]["model_type"] == "lightgbm"
    assert m15_only[0]["model_metrics"]["net_pnl"] == 250.5

    all_tf = repository.get_backtest_reports("XAUUSD", None, db=dashboard_db)
    assert len(all_tf) == 2


def test_repository_reads_instrument_timeframe_counts(dashboard_db):
    with dashboard_db.begin() as connection:
        connection.execute(text("""
            INSERT INTO instruments VALUES
                (2, 'EURUSD', 'EURUSD', 'FX', 0),
                (3, 'GBPUSD', 'GBPUSD.a', 'FX', 0)
        """))
        connection.execute(text("""
            INSERT INTO market_candles VALUES
                (3, 1, 'D1', '2026-12-09 00:00:00+00:00', 100, 105, 99, 104, 500, 0, 20),
                (4, 1, 'H4', '2026-12-10 04:00:00+00:00', 100, 102, 99, 101, 200, 0, 20),
                (5, 1, 'H1', '2026-12-10 09:00:00+00:00', 100, 102, 99, 101, 100, 0, 20),
                (6, 1, 'M30', '2026-12-10 09:30:00+00:00', 100, 102, 99, 101, 80, 0, 20),
                (7, 2, 'H1', '2026-12-10 09:00:00+00:00', 1.1, 1.2, 1.0, 1.15, 90, 0, 10)
        """))

    rows = repository.get_instrument_timeframe_counts(db=dashboard_db)
    assert [row["no"] for row in rows] == [1, 2, 3]
    assert [row["instrument"] for row in rows] == ["EURUSD", "GBPUSD", "XAUUSD"]

    eurusd, gbpusd, xauusd = rows
    assert eurusd["D1"] == 0
    assert eurusd["H4"] == 0
    assert eurusd["H1"] == 1
    assert eurusd["M30"] == 0
    assert eurusd["M15"] == 0

    assert gbpusd["broker_symbol"] == "GBPUSD.a"
    assert all(gbpusd[tf] == 0 for tf in ("D1", "H4", "H1", "M30", "M15"))

    assert xauusd["D1"] == 1
    assert xauusd["H4"] == 1
    assert xauusd["H1"] == 1
    assert xauusd["M30"] == 1
    assert xauusd["M15"] == 2
