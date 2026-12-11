CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS instruments (
 instrument_id BIGSERIAL PRIMARY KEY, code VARCHAR(32) NOT NULL UNIQUE,
 broker_symbol VARCHAR(64) NOT NULL, asset_class VARCHAR(24) NOT NULL,
 description TEXT, contract_size NUMERIC(20,8), tick_size NUMERIC(20,10),
 tick_value NUMERIC(20,8), volume_min NUMERIC(20,8), volume_max NUMERIC(20,8),
 volume_step NUMERIC(20,8), quote_currency VARCHAR(12), base_currency VARCHAR(12),
 enabled BOOLEAN NOT NULL DEFAULT FALSE, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
 updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
INSERT INTO instruments(code,broker_symbol,asset_class,description,enabled) VALUES
 ('XAUUSD','XAUUSD','METAL','Gold spot - pilot',TRUE),
 ('EURUSD','EURUSD','FX','Euro / US Dollar',FALSE),
 ('GBPUSD','GBPUSD','FX','British Pound / US Dollar',FALSE),
 ('NASDAQ','NAS100','INDEX','Broker-specific NASDAQ product; verify contract',FALSE),
 ('USDJPY','USDJPY','FX','US Dollar / Japanese Yen',FALSE)
ON CONFLICT(code) DO NOTHING;

CREATE TABLE IF NOT EXISTS market_candles (
 candle_id BIGSERIAL PRIMARY KEY, instrument_id BIGINT NOT NULL REFERENCES instruments,
 timeframe VARCHAR(8) NOT NULL, candle_time TIMESTAMPTZ NOT NULL,
 open NUMERIC(20,10) NOT NULL, high NUMERIC(20,10) NOT NULL,
 low NUMERIC(20,10) NOT NULL, close NUMERIC(20,10) NOT NULL,
 tick_volume BIGINT, real_volume BIGINT, spread_points INTEGER,
 source VARCHAR(32) NOT NULL DEFAULT 'MT5', created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
 UNIQUE(instrument_id,timeframe,candle_time),
 CHECK(high >= low AND high >= GREATEST(open,close) AND low <= LEAST(open,close))
);
CREATE INDEX IF NOT EXISTS ix_candles_symbol_tf_time ON market_candles(instrument_id,timeframe,candle_time DESC);

CREATE TABLE IF NOT EXISTS feature_values (
 feature_id BIGSERIAL PRIMARY KEY, instrument_id BIGINT NOT NULL REFERENCES instruments,
 timeframe VARCHAR(8) NOT NULL, candle_time TIMESTAMPTZ NOT NULL,
 feature_set_version VARCHAR(32) NOT NULL, features JSONB NOT NULL,
 created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
 UNIQUE(instrument_id,timeframe,candle_time,feature_set_version)
);
CREATE INDEX IF NOT EXISTS ix_features_lookup ON feature_values(instrument_id,timeframe,candle_time DESC);

CREATE TABLE IF NOT EXISTS model_registry (
 model_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
 instrument_id BIGINT NOT NULL REFERENCES instruments, model_name VARCHAR(80) NOT NULL,
 model_type VARCHAR(40) NOT NULL, model_version VARCHAR(32) NOT NULL, artifact_uri TEXT,
 feature_set_version VARCHAR(32) NOT NULL, training_start TIMESTAMPTZ, training_end TIMESTAMPTZ,
 validation_metrics JSONB, status VARCHAR(20) NOT NULL DEFAULT 'DEVELOPMENT'
 CHECK(status IN ('DEVELOPMENT','VALIDATED','PAPER','PRODUCTION','RETIRED')),
 created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), UNIQUE(instrument_id,model_name,model_version)
);

CREATE TABLE IF NOT EXISTS model_predictions (
 prediction_id BIGSERIAL PRIMARY KEY, instrument_id BIGINT NOT NULL REFERENCES instruments,
 model_id UUID REFERENCES model_registry, timeframe VARCHAR(8) NOT NULL,
 candle_time TIMESTAMPTZ NOT NULL, prediction_type VARCHAR(40) NOT NULL,
 probability_buy NUMERIC(10,8), probability_sell NUMERIC(10,8),
 probability_no_trade NUMERIC(10,8), predicted_regime VARCHAR(32), raw_output JSONB,
 created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_predictions_time ON model_predictions(instrument_id,candle_time DESC);

CREATE TABLE IF NOT EXISTS trading_signals (
 signal_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
 instrument_id BIGINT NOT NULL REFERENCES instruments, prediction_id BIGINT REFERENCES model_predictions,
 signal_time TIMESTAMPTZ NOT NULL, direction VARCHAR(8) NOT NULL CHECK(direction IN ('BUY','SELL','FLAT')),
 entry_type VARCHAR(20), proposed_entry NUMERIC(20,10), stop_loss NUMERIC(20,10),
 take_profit NUMERIC(20,10), risk_reward NUMERIC(12,6), confidence NUMERIC(10,8),
 status VARCHAR(20) NOT NULL DEFAULT 'CANDIDATE'
 CHECK(status IN ('CANDIDATE','APPROVED','REJECTED','EXPIRED','EXECUTED')),
 rejection_reason TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_signals_time ON trading_signals(instrument_id,signal_time DESC);

CREATE TABLE IF NOT EXISTS risk_checks (
 risk_check_id BIGSERIAL PRIMARY KEY, signal_id UUID REFERENCES trading_signals,
 checked_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), approved BOOLEAN NOT NULL,
 risk_fraction NUMERIC(10,8), risk_amount NUMERIC(20,8), estimated_lot NUMERIC(20,8),
 checks JSONB NOT NULL, rejection_reason TEXT
);

CREATE TABLE IF NOT EXISTS orders (
 order_id BIGSERIAL PRIMARY KEY, signal_id UUID REFERENCES trading_signals,
 instrument_id BIGINT NOT NULL REFERENCES instruments, mt5_ticket BIGINT UNIQUE,
 client_order_key UUID NOT NULL DEFAULT gen_random_uuid() UNIQUE,
 side VARCHAR(8) NOT NULL CHECK(side IN ('BUY','SELL')), order_type VARCHAR(24) NOT NULL,
 volume NUMERIC(20,8) NOT NULL, requested_price NUMERIC(20,10), filled_price NUMERIC(20,10),
 stop_loss NUMERIC(20,10), take_profit NUMERIC(20,10), status VARCHAR(24) NOT NULL,
 broker_comment TEXT, submitted_at TIMESTAMPTZ, updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_orders_status ON orders(instrument_id,status);

CREATE TABLE IF NOT EXISTS positions (
 position_id BIGSERIAL PRIMARY KEY, instrument_id BIGINT NOT NULL REFERENCES instruments,
 mt5_position_ticket BIGINT NOT NULL UNIQUE, side VARCHAR(8) NOT NULL CHECK(side IN ('BUY','SELL')),
 volume NUMERIC(20,8) NOT NULL, open_price NUMERIC(20,10) NOT NULL,
 current_sl NUMERIC(20,10), current_tp NUMERIC(20,10), opened_at TIMESTAMPTZ NOT NULL,
 last_synced_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
 status VARCHAR(16) NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN','CLOSED'))
);

CREATE TABLE IF NOT EXISTS trades (
 trade_id BIGSERIAL PRIMARY KEY, instrument_id BIGINT NOT NULL REFERENCES instruments,
 signal_id UUID REFERENCES trading_signals, mt5_position_ticket BIGINT, side VARCHAR(8) NOT NULL,
 volume NUMERIC(20,8) NOT NULL, entry_time TIMESTAMPTZ NOT NULL, exit_time TIMESTAMPTZ,
 entry_price NUMERIC(20,10) NOT NULL, exit_price NUMERIC(20,10), stop_loss NUMERIC(20,10),
 take_profit NUMERIC(20,10), gross_pnl NUMERIC(20,8), commission NUMERIC(20,8) DEFAULT 0,
 swap NUMERIC(20,8) DEFAULT 0, net_pnl NUMERIC(20,8), exit_reason VARCHAR(40),
 created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_trades_entry ON trades(instrument_id,entry_time DESC);

CREATE TABLE IF NOT EXISTS account_snapshots (
 snapshot_id BIGSERIAL PRIMARY KEY, captured_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
 broker_server VARCHAR(100), account_login BIGINT, currency VARCHAR(12),
 balance NUMERIC(20,8), equity NUMERIC(20,8), margin NUMERIC(20,8),
 free_margin NUMERIC(20,8), margin_level NUMERIC(20,8)
);
CREATE TABLE IF NOT EXISTS risk_events (
 risk_event_id BIGSERIAL PRIMARY KEY, event_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
 severity VARCHAR(12) NOT NULL, event_type VARCHAR(40) NOT NULL,
 instrument_id BIGINT REFERENCES instruments, details JSONB NOT NULL, resolved_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS model_monitoring (
 monitoring_id BIGSERIAL PRIMARY KEY, model_id UUID REFERENCES model_registry,
 measured_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), metric_name VARCHAR(80) NOT NULL,
 metric_value NUMERIC(24,10), metadata JSONB
);
CREATE TABLE IF NOT EXISTS system_events (
 event_id BIGSERIAL PRIMARY KEY, event_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
 level VARCHAR(12) NOT NULL, component VARCHAR(60) NOT NULL, event_type VARCHAR(80) NOT NULL,
 message TEXT NOT NULL, payload JSONB
);

CREATE TABLE IF NOT EXISTS backtest_reports (
 report_id BIGSERIAL PRIMARY KEY,
 instrument_id BIGINT NOT NULL REFERENCES instruments,
 timeframe VARCHAR(8) NOT NULL,
 model_version VARCHAR(64),
 model_type VARCHAR(40) NOT NULL DEFAULT 'logistic',
 use_multitf BOOLEAN NOT NULL DEFAULT FALSE,
 confidence_threshold NUMERIC(6,4) NOT NULL DEFAULT 0,
 report_path TEXT NOT NULL UNIQUE,
 test_start TIMESTAMPTZ,
 test_end TIMESTAMPTZ,
 assumptions JSONB NOT NULL DEFAULT '{}'::jsonb,
 model_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
 rule_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
 created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_backtest_reports_lookup
 ON backtest_reports(instrument_id, timeframe, created_at DESC);
