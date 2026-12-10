# MAQTIS 1.0 Starter Package

Pilot: XAUUSD | Data: MetaTrader 5 | Deployment: Local Windows PC/Laptop

## Operating policy
This first coding stage is DATA-ONLY: connect to MT5, collect completed candles, validate them, and store them in PostgreSQL. Live order placement is intentionally not implemented. Do not use this prototype for live automated trading.

## Requirements
- Windows 10/11, 64-bit Python 3.11, installed/running MetaTrader 5 terminal.
- PostgreSQL database `maqtis`.
- MT5 logged into a demo account for development.
- Broker-specific symbol names must be checked; XAUUSD may be `XAUUSD.a`, `GOLD`, etc.

## Setup (PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
psql -U postgres -d maqtis -f sql/schema.sql
python -m src.data.collector --symbol XAUUSD --instrument XAUUSD --timeframe M15 --bars 500
pytest -q
```
Edit `.env` and `config/instruments.yaml` to match your local database and broker symbol. If the broker calls gold `XAUUSD.a`, run `--symbol XAUUSD.a --instrument XAUUSD`.

## Architecture
MT5 -> data connector -> validation -> features -> instrument-specific AI models -> decision engine -> independent risk engine -> execution guard -> MT5 order manager -> monitoring/trade journal.

Dashboard lokal read-only tersedia melalui `src/dashboard/app.py`. Rencana, ruang lingkup, dan kriteria dashboard ada di [docs/DASHBOARD_PLAN.md](./docs/DASHBOARD_PLAN.md).

## Dashboard lokal

Jalankan dari PowerShell pada root proyek setelah PostgreSQL aktif dan `.env` menunjuk ke database lokal:

```powershell
python -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Buka `http://127.0.0.1:8501`. Dashboard memuat ringkasan, data pasar dan kualitas, model/prediksi, laporan backtest, risk/demo, serta audit.
Halaman **Panduan training** menjelaskan alur pengumpulan candle, pembuatan fitur, training baseline, dan evaluasi out-of-sample dengan perintah PowerShell.

Pada halaman **Data pasar**, aktifkan **Live market feed** untuk melihat harga tick MT5 (Bid/Ask/Last) dan grafik live yang diperbarui setiap 2 detik. Pastikan terminal MT5 terbuka dan masukkan nama simbol broker secara tepat bila berbeda. Fitur ini read-only, tidak menyimpan tick ke database, dan tidak mengirim order.

Dashboard menjalankan query baca saja. Jika halaman menampilkan error koneksi atau tabel, periksa PostgreSQL dan jalankan `sql/schema.sql`. Dashboard tidak mengirim order dan tidak menyediakan kontrol transaksi.

## Milestones
1. Foundation and MT5 data ingestion (included).
2. Data quality, multi-timeframe synchronization, feature engineering (included).
3. Triple-barrier labels and baseline ML (included).
4. Backtesting including spread, commission, swap, slippage and conservative intrabar assumptions (included).
5. Independent risk engine and simulated execution (included).
6. MT5 demo-account paper trading and broker reconciliation.
The Phase 6 CLI currently performs read-only demo reconciliation. Live order submission remains disabled.
7. Guarded automated execution only after formal validation.
8. Expand to EURUSD, GBPUSD, NASDAQ (define exact contract/product), USDJPY.

## Phase 2: feature pipeline

The Phase 2 pipeline adds versioned technical features and aligns completed higher-timeframe candles to completed lower-timeframe candles.

Run the quality report without database writes:

```powershell
python -m src.features.pipeline --instrument XAUUSD --base-timeframe M15 --timeframes D1 H4 H1 M15
```

Compute and persist the feature rows to PostgreSQL:

```powershell
python -m src.features.pipeline --instrument XAUUSD --base-timeframe M15 --timeframes D1 H4 H1 M15 --store --report artifacts/phase2-quality.json
```

The default feature-set version is `v1-basic-multitf`. Feature rows are stored in `feature_values`; repeated runs use idempotent upserts.

### Phase 2 acceptance
- D1, H4, H1, and M15 data are synchronized only after each higher-timeframe candle closes.
- ATR, RSI, EMA, MACD, ADX, candle ratio, range compression, breakout distance, and spread are reproducible.
- JSON quality reporting identifies row count, duplicates, invalid OHLC, missing required values, gaps, and data range.
- Phase 2 has no live order code or broker order calls.

## Phase 3: triple-barrier labels and baseline ML

Run leakage-safe labeling and chronological baseline training:

```powershell
python -m src.models.phase3 --instrument XAUUSD --timeframe M15
```

Persist the model registry record and test predictions:

```powershell
python -m src.models.phase3 --instrument XAUUSD --timeframe M15 --store --report artifacts/phase3-report.json
```

Defaults:
- Target barrier: 2 x ATR(14)
- Stop barrier: 1 x ATR(14)
- Time barrier: 16 M15 candles
- Chronological split: 60% train, 20% validation, 20% test
- 16-row purge/embargo around split boundaries
- Baseline: logistic regression with median imputation and standard scaling

If target and stop are hit by the same future candle, the row is conservatively labeled `FLAT`.

### Phase 3 acceptance
- Labels use completed future candles only.
- Chronological train/validation/test splits are separated with purge and embargo.
- Validation and test metrics are reported separately.
- Model artifact, registry metadata, and test predictions are persisted only with `--store`.
- Phase 3 performs no broker order calls and does not activate live execution.

## Phase 4: realistic backtest

Run the model and rule-baseline backtests on the out-of-sample test split:

```powershell
python -m src.backtest.phase4 --instrument XAUUSD --timeframe M15 --report artifacts/phase4-report.json
```

The default assumptions are:
- Initial equity: 10,000
- XAUUSD contract size: 100
- Volume: 0.01
- 20-point spread and 5-point slippage
- Entry on the following completed candle close
- If target and stop are both touched in one candle, stop fills first
- Horizontal target and stop use 2 ATR / 1 ATR
- Time exit: 16 candles

The report includes net P/L, expectancy, profit factor, win rate, maximum drawdown, Sharpe/Sortino, turnover, exposure, and total costs.

### Phase 4 acceptance
- Uses chronological test data and never executes live order calls.
- Includes spread, slippage, commission, swap, point value, contract size, and volume assumptions.
- Applies conservative same-candle stop-first intrabar handling.
- Compares the Phase 3 model against a rule-based EMA-slope baseline.
- Reported results are research evidence, not a trading approval.

## Phase 5: risk engine and simulated execution

Run a standalone risk check:

```powershell
python -m src.risk.phase5 --side BUY --entry 3780 --stop-loss 3770 --take-profit 3800
```

Run the paper-only simulator and duplicate test:

```powershell
python -m src.risk.phase5 --side BUY --entry 3780 --stop-loss 3770 --take-profit 3800 --simulate --partial-fill-ratio 0.5
```

Phase 5 uses a 0.5% per-trade limit, 2% aggregate open-risk limit, 2% daily-loss limit, 5% drawdown limit, and a three-position limit by default. Volume sizing uses equity, stop distance, tick size/value, contract size, and quote-to-account conversion.

### Phase 5 acceptance
- AI output is rejected by an independent risk gate.
- Protective stop, volume constraints, duplicate key, open risk, positions, drawdown, and daily loss are checked.
- Paper simulator supports idempotent retries and partial fills.
- Simulator reconciliation does not call MT5 and no live switch is enabled.

## Phase 6: demo reconciliation

Run read-only demo account status and reconciliation:

```powershell
python -m src.execution.phase6 --symbol XAUUSD
```

Persist account snapshot and reconciliation event:

```powershell
python -m src.execution.phase6 --symbol XAUUSD --store
```

Phase 6 requires `EXECUTION_MODE=DATA_ONLY` and `LIVE_EXECUTION_ENABLED=false`. The MT5 account must also report demo/contest mode. No order submission or modification function is included.

### Phase 6 acceptance
- Demo account is explicitly verified before reconciliation.
- Account, symbol metadata, tick, positions, and pending orders are read through MT5.
- Local/broker positions and orders are compared and drift is reported.
- Account snapshots and reconciliation events can be persisted.
- Live execution remains disabled.

## Phase 7: guarded automation gate

Run a safe preflight report:

```powershell
python -m src.execution.phase7 --phase3-validation --phase4-report artifacts/phase4-report.json --phase5-tests --phase6-demo-reconciled --quote-age-seconds 1 --spread-within-limit --account-demo --operator-approval "OPERATOR-NAME" --formal-signoff "SIGNOFF-NAME" --report artifacts/phase7-report.json
```

Activate or release the global kill switch:

```powershell
python -m src.execution.phase7 --activate-kill-switch "disconnect or market-risk incident"
python -m src.execution.phase7 --release-kill-switch "named-operator"
```

The guard remains default-off and reports `live_order_submission_enabled=false`. A `GUARDED_LIVE` configuration is not a live submission implementation.

### Phase 7 acceptance
- Live mode is blocked unless every preflight check passes.
- Operator approval and formal sign-off are explicit.
- Demo reconciliation and quote freshness are required.
- A persistent kill switch can be activated or released.
- Startup, shutdown, rollback, and incident procedures are documented.
- No live order submission call is added.

Forex/spot-gold tick volume is not consolidated exchange volume. MT5 timestamps are normalized to UTC. NASDAQ must be clarified as NAS100 CFD, NQ futures, MNQ futures, or another exact instrument.
#   m a q t i s  
 