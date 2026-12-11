# Dokumentasi Perangkat Lunak — MAQTIS
**(Multi-Asset Quantitative Trading Intelligence System)**

> **Tujuan Dokumen**: Dokumentasi teknis ini disusun sebagai bahan **Laporan Kinerja Mahasiswa** kepada **Dosen Pembimbing Lapangan (DPL)** untuk menggambarkan secara komprehensif desain arsitektur sistem, perancangan basis data, rekayasa fitur, model *machine learning*, mesin *backtest*, manajemen risiko, antarmuka dashboard, serta pengujian perangkat lunak pada proyek **MAQTIS**.

---

## 1. Ringkasan Eksekutif & Ruang Lingkup Proyek

**MAQTIS** adalah prototipe sistem riset pasar kuantitatif (*quantitative market research system*) yang dirancang untuk mengumpulkan data historis pasar keuangan dari terminal **MetaTrader 5 (MT5)**, menyimpannya secara terstruktur di **PostgreSQL**, membangun fitur teknikal multi-*timeframe* bebas kebocoran data (*anti-lookahead*), melatih dan mengoptimasi model *machine learning* untuk klasifikasi sinyal arah pasar (`BUY`, `SELL`, `FLAT`), melakukan simulasi *backtest* dengan perhitungan biaya transaksi realistis, serta menyajikan hasil pemantauan melalui **dashboard web interaktif berbasis Streamlit**.

### 1.1 Tujuan Pengembangan
1. Membangun pipeline data pasar yang andal, tervalidasi, dan idempoten dari MetaTrader 5 ke basis data relasional PostgreSQL.
2. Menyediakan pipeline rekayasa fitur teknikal stasioner (*scale-invariant*) dan penyelarasan multi-*timeframe* (`M15`, `H1`, `H4`, `D1`) yang bebas *lookahead bias*.
3. Mengembangkan dan membandingkan model *machine learning* (`LightGBM`, `XGBoost`, dan `Logistic Regression`) berbasis pelabelan *Symmetric Triple-Barrier* dengan evaluasi kronologis ketat.
4. Menyediakan mesin *backtest* realistis, modul manajemen risiko (*risk gate* & *position sizing*), simulator eksekusi, rekonsiliasi akun demo MT5, serta sistem pengaman (*preflight* & *kill switch*).
5. Menyajikan antarmuka pemantauan lokal (dashboard) dan notifikasi sinyal berbasis Telegram untuk mendukung analisis dan observabilitas.

### 1.2 Ruang Lingkup & Batas Keselamatan (*Safety Boundaries*)
- **Instrumen Pilot**: `XAUUSD` (Spot Gold) dengan kesiapan skema multi-aset (`EURUSD`, `GBPUSD`, `USDJPY`, `NASDAQ/NAS100`).
- **Status Fase Pengembangan**:
  - **Fase 0 – 6 (Selesai)**: Setup infrastruktur & skema DB, pengumpulan & validasi data MT5, rekayasa fitur multi-TF, pelatihan & optimasi model ML, mesin *backtest*, *risk engine* & simulator *paper trading*, serta rekonsiliasi akun demo MT5 (*read-only*).
  - **Fase 7 (Selesai — Mode Pengaman)**: Sistem *preflight check*, `ExecutionGuard`, dan `PersistentKillSwitch`. **Tidak mengaktifkan eksekusi order *live*.**
  - **Fase 8 (Tahap Persiapan)**: Ekspansi penuh multi-aset dan validasi kontrak per broker.
- **Prinsip Keselamatan**: Sistem ini murni untuk riset dan simulasi. Dashboard maupun modul eksekusi **tidak memiliki fungsi** untuk mengirim (*submit*), mengubah (*modify*), menutup (*close*), atau membatalkan (*cancel*) order pada akun *live*.

---

## 2. Desain Arsitektur Sistem

### 2.1 Arsitektur Tingkat Tinggi (*High-Level Architecture*)

MAQTIS menerapkan arsitektur modular berlapis (*layered modular architecture*) yang memisahkan lapisan akuisisi data, penyimpanan, komputasi fitur & ML, evaluasi risiko/eksekusi, serta lapisan presentasi & notifikasi.

```mermaid
flowchart TB
    subgraph External["Sumber Eksternal & Broker"]
        MT5["MetaTrader 5 Terminal\n(Windows Host)"]
        TGAPI["Telegram Bot API"]
    end

    subgraph DataLayer["1. Lapisan Akuisisi & Validasi Data"]
        Collector["src/data/collector.py & history.py\n(Batch 14-hari, Upsert)"]
        MT5Client["src/data/mt5_client.py\n(Adapter MT5 Read-Only)"]
        Validator["src/data/validation.py\n(Validasi OHLC & Duplikat)"]
    end

    subgraph Storage["2. Lapisan Penyimpanan"]
        PG[("PostgreSQL 16\n14 Tabel Relasional + JSONB")]
        Artifacts["Direktori artifacts/\n(.joblib, JSON Report, Kill Switch)"]
    end

    subgraph MLLayer["3. Lapisan Fitur, ML & Backtest"]
        FeatPipe["src/features/\n19 Fitur Stasioner x Multi-TF"]
        Labeler["src/labeling/triple_barrier.py\nPelabelan Triple-Barrier & Split Kronologis"]
        Trainer["src/models/\nLightGBM / XGBoost / Logistic\n+ Walk-Forward Auto-Optimize"]
        Backtest["src/backtest/\nSimulasi Trade, Biaya & Rule Baseline"]
    end

    subgraph RiskExec["4. Lapisan Risiko & Pengaman Eksekusi"]
        Risk["src/risk/engine.py\nRisk Gate & Lot Sizing"]
        Sim["src/execution/simulator.py\nPaper Execution Simulator"]
        Recon["src/execution/reconciliation.py\nRekonsiliasi Demo Read-Only"]
        Guard["src/execution/guard.py & preflight.py\nExecutionGuard & Kill Switch"]
    end

    subgraph Presentation["5. Lapisan Presentasi & Notifikasi"]
        Dash["src/dashboard/app.py\nStreamlit UI + Plotly (8 Halaman)"]
        Runners["download_runner.py & training_runner.py\nBackground Job Runner"]
        LiveFeed["live_feed.py\nPolling Tick MT5 (2 detik)"]
        Notif["src/notifications/telegram.py\nEvaluator & Pengirim Sinyal"]
    end

    MT5 --> MT5Client
    MT5Client --> Collector --> Validator --> PG
    MT5Client --> LiveFeed --> Dash
    MT5Client --> Recon --> PG

    PG --> FeatPipe --> PG
    PG --> Labeler --> Trainer
    Trainer --> Artifacts
    Trainer --> PG
    Artifacts --> Backtest
    PG --> Backtest
    Backtest --> Artifacts
    Backtest --> PG

    Risk --> Sim
    Guard --> Artifacts
    PG --> Dash
    Artifacts --> Dash
    Dash --> Runners
    PG --> Notif --> TGAPI
    Artifacts --> Notif
```

### 2.2 Alur Kerja Data & Machine Learning (*End-to-End Pipeline*)

```mermaid
flowchart LR
    A["1. Pengambilan Data\nMT5 (M15, H1, H4, D1)\nNormalisasi UTC"] --> B["2. Validasi & Simpan\nPostgreSQL\n(market_candles)"]
    B --> C["3. Rekayasa Fitur\n19 Fitur Stasioner\n+ Align Multi-TF\n(feature_values)"]
    C --> D["4. Pelabelan Target\nSymmetric Triple-Barrier\n(BUY / SELL / FLAT)"]
    D --> E["5. Split Kronologis\n60% Train / 20% Val / 20% Test\n+ Embargo 16 Bar"]
    E --> F["6. Training & Optimasi\nLightGBM / XGBoost / Logistic\n+ Walk-Forward Tuning"]
    F --> G["7. Persistensi Model\n.joblib + model_registry\n+ model_predictions"]
    G --> H["8. Evaluasi Backtest\nOut-of-Sample Test Set\nvs Rule Baseline"]
    H --> I["9. Observabilitas\nDashboard Streamlit\n& Sinyal Telegram"]
```

### 2.3 Struktur Direktori & Pemetaan Modul

| Paket / Direktori | Berkas Utama | Tanggung Jawab Fungsional |
|---|---|---|
| `src/` | `config.py`, `db.py` | Manajemen konfigurasi berbasis `pydantic-settings` (`.env`) dan lapisan akses basis data SQLAlchemy 2.0 (upsert, query terparameterisasi, persistensi model & laporan). |
| `src/data/` | `mt5_client.py`, `collector.py`, `history.py`, `validation.py` | Koneksi ke terminal MT5, pengunduhan candle historis bertahap (chunk 14 hari), pembuangan candle belum tutup (*incomplete bar*), dan validasi integritas OHLC. |
| `src/features/` | `indicators.py`, `pipeline.py` | Perhitungan 19 indikator teknikal stasioner & 14 indikator dasar, penyelarasan multi-*timeframe* anti-*lookahead*, serta laporan kualitas data (*gap*, duplikat). |
| `src/labeling/` | `triple_barrier.py` | Pelabelan target *Symmetric Triple-Barrier* (`BUY`, `SELL`, `FLAT`) dan pemisahan data kronologis dengan *purge/embargo*. |
| `src/models/` | `training.py`, `phase3.py`, `auto_optimize.py`, `breakout_model.py` | Konstruksi `sklearn.Pipeline` (LightGBM, XGBoost, Logistic), *confidence threshold tuning*, optimasi *walk-forward* otomatis, dan serialisasi artefak `.joblib`. |
| `src/backtest/` | `engine.py`, `phase4.py` | Simulasi eksekusi historis dengan asumsi spread, slippage, komisi, swap, ukuran kontrak per instrumen, serta perbandingan terhadap *Rule Baseline*. |
| `src/risk/` | `engine.py`, `phase5.py` | Evaluasi *risk gate* (10 kriteria keselamatan), perhitungan *lot size* berbasis spesifikasi kontrak broker, dan pemantauan batas *drawdown* / *daily loss*. |
| `src/execution/` | `simulator.py`, `reconciliation.py`, `guard.py`, `preflight.py`, `phase6.py`, `phase7.py` | Simulator *paper execution* dengan idempotensi, rekonsiliasi posisi & order akun demo MT5 (*read-only*), `ExecutionGuard`, *preflight check*, dan `PersistentKillSwitch`. |
| `src/dashboard/` | `app.py`, `repository.py`, `formatting.py`, `live_feed.py`, `download_runner.py`, `training_runner.py` | Antarmuka web Streamlit (8 halaman), lapisan query *read-only*, visualisasi Plotly, polling tick MT5 live (2 detik), serta manajemen *background job* unduh data & training. |
| `src/notifications/` | `telegram.py` | Evaluasi sinyal terbaru dari artefak model aktif dan pengiriman notifikasi terformat HTML melalui Telegram Bot API dengan pencatatan status pengiriman agar tidak duplikat. |
| `sql/` | `schema.sql` | Definisi DDL lengkap 14 tabel PostgreSQL, constraint integritas, indeks performa, dan data awal instrumen. |
| `config/` | `instruments.yaml` | Konfigurasi daftar instrumen pilot dan kandidat multi-aset beserta mapping simbol broker dan *timeframe*. |
| `tests/` | 17 berkas `test_*.py` | Pengujian otomatis (unit & integrasi) menggunakan `pytest` mencakup seluruh lapisan sistem. |

### 2.4 Arsitektur Deployment (Hybrid Windows + Docker)

Karena library resmi `MetaTrader5` untuk Python hanya berjalan pada sistem operasi **Windows** berdampingan dengan terminal MT5, sistem dirancang dengan topologi *hybrid*:
- **Container `db` (Docker Compose)**: Menjalankan `postgres:16` dengan volume persisten (`maqtis-postgres`) dan inisialisasi otomatis dari `sql/schema.sql`. Port container `5432` dipetakan ke `localhost:5433` pada host Windows.
- **Container `app` (Docker Compose)**: Berbasis image `python:3.11-slim` (+ `libgomp1` untuk LightGBM/XGBoost), menjalankan Streamlit Dashboard pada port `8501` dengan mount direktori `./artifacts:/app/artifacts`.
- **Host Windows (Python 3.11+ 64-bit)**: Menjalankan proses yang membutuhkan integrasi langsung dengan terminal MT5 (`collector.py`, `history.py`, `phase6.py` rekonsiliasi demo, serta opsional menjalankan dashboard lokal agar fitur *Live Market Feed* dapat membaca tick MT5 secara langsung).

### 2.5 Teknologi (*Technology Stack*)

| Kategori | Teknologi / Pustaka | Versi / Spesifikasi | Peran dalam Sistem |
|---|---|---|---|
| Bahasa Pemrograman | Python | 3.11+ (64-bit) | Bahasa utama seluruh pipeline, ML, dan UI |
| Basis Data | PostgreSQL | 16 (via Docker) | Penyimpanan relasional & JSONB terpusat |
| ORM / DB Driver | SQLAlchemy & `psycopg` | SQLAlchemy `>=2.0`, psycopg `>=3.2` | Connection pooling, query SQL terparameterisasi |
| Integrasi Broker | `MetaTrader5` | `>=5.0.45` | Pengambilan candle OHLCV, tick live, & info akun demo |
| Pengolahan Data | `pandas`, `numpy` | pandas `>=2.2`, numpy `>=1.26` | Manipulasi time-series, indikator teknikal, `merge_asof` |
| Machine Learning | `scikit-learn`, `lightgbm`, `xgboost`, `joblib` | sklearn `>=1.5`, lgbm `>=4.5`, xgb `>=2.1` | Pipeline preprocessing, klasifikasi multikelas, serialisasi |
| Visualisasi & UI | `streamlit`, `plotly` | streamlit `>=1.39`, plotly `>=5.24` | Dashboard web interaktif & grafik candlestick/ekuitas |
| Konfigurasi & Log | `pydantic-settings`, `python-dotenv`, `PyYAML`, `loguru` | Terbaru sesuai `requirements.txt` | Validasi konfigurasi `.env`, YAML instrumen, logging |
| Pengujian | `pytest`, `pytest-cov` | pytest `>=8.3` | Automated unit & integration testing |
| Kontainerisasi | Docker & Docker Compose | `postgres:16`, `python:3.11-slim` | Isolasi lingkungan DB dan aplikasi dashboard |

---

## 3. Desain Basis Data (*Database Design*)

Basis data **MAQTIS** menggunakan **PostgreSQL 16** dengan ekstensi `pgcrypto` untuk pembangkitan UUID otomatis (`gen_random_uuid()`). Skema basis data didefinisikan pada [`sql/schema.sql`](file:///c:/xampp/htdocs/MAQTIS/sql/schema.sql) dan terdiri dari **14 tabel relasional** yang dirancang dalam bentuk normalisasi terstruktur dengan pemanfaatan tipe data `JSONB` untuk atribut dinamis (fitur teknikal, metrik evaluasi, detail audit).

### 3.1 Entity-Relationship Diagram (ERD)

```mermaid
erDiagram
    instruments ||--o{ market_candles : "memiliki"
    instruments ||--o{ feature_values : "memiliki"
    instruments ||--o{ model_registry : "dilatih untuk"
    instruments ||--o{ model_predictions : "diprediksi"
    instruments ||--o{ trading_signals : "menghasilkan"
    instruments ||--o{ orders : "dieksekusi pada"
    instruments ||--o{ positions : "terbuka pada"
    instruments ||--o{ trades : "riwayat pada"
    instruments ||--o{ risk_events : "terkait"
    instruments ||--o{ backtest_reports : "dievaluasi pada"

    model_registry ||--o{ model_predictions : "menghasilkan"
    model_registry ||--o{ model_monitoring : "dipantau pada"
    model_predictions ||--o{ trading_signals : "memicu"
    trading_signals ||--o{ risk_checks : "divalidasi oleh"
    trading_signals ||--o{ orders : "diteruskan ke"
    trading_signals ||--o{ trades : "menghasilkan"

    instruments {
        bigserial instrument_id PK
        varchar code UK
        varchar broker_symbol
        varchar asset_class
        numeric contract_size
        numeric tick_size
        numeric tick_value
        boolean enabled
    }

    market_candles {
        bigserial candle_id PK
        bigint instrument_id FK
        varchar timeframe
        timestamptz candle_time
        numeric open
        numeric high
        numeric low
        numeric close
        bigint tick_volume
        integer spread_points
    }

    feature_values {
        bigserial feature_id PK
        bigint instrument_id FK
        varchar timeframe
        timestamptz candle_time
        varchar feature_set_version
        jsonb features
    }

    model_registry {
        uuid model_id PK
        bigint instrument_id FK
        varchar model_name
        varchar model_type
        varchar model_version
        text artifact_uri
        varchar feature_set_version
        jsonb validation_metrics
        varchar status
    }

    model_predictions {
        bigserial prediction_id PK
        bigint instrument_id FK
        uuid model_id FK
        varchar timeframe
        timestamptz candle_time
        numeric probability_buy
        numeric probability_sell
        numeric probability_no_trade
        jsonb raw_output
    }

    backtest_reports {
        bigserial report_id PK
        bigint instrument_id FK
        varchar timeframe
        varchar model_version
        varchar model_type
        boolean use_multitf
        numeric confidence_threshold
        text report_path UK
        jsonb assumptions
        jsonb model_metrics
        jsonb rule_metrics
    }

    trading_signals {
        uuid signal_id PK
        bigint instrument_id FK
        bigint prediction_id FK
        timestamptz signal_time
        varchar direction
        numeric proposed_entry
        numeric stop_loss
        numeric take_profit
        numeric confidence
        varchar status
    }

    risk_checks {
        bigserial risk_check_id PK
        uuid signal_id FK
        boolean approved
        numeric risk_fraction
        numeric estimated_lot
        jsonb checks
        text rejection_reason
    }

    orders {
        bigserial order_id PK
        uuid signal_id FK
        bigint instrument_id FK
        bigint mt5_ticket UK
        uuid client_order_key UK
        varchar side
        numeric volume
        varchar status
    }

    positions {
        bigserial position_id PK
        bigint instrument_id FK
        bigint mt5_position_ticket UK
        varchar side
        numeric volume
        numeric open_price
        varchar status
    }

    trades {
        bigserial trade_id PK
        bigint instrument_id FK
        uuid signal_id FK
        varchar side
        numeric volume
        numeric entry_price
        numeric exit_price
        numeric net_pnl
    }

    account_snapshots {
        bigserial snapshot_id PK
        timestamptz captured_at
        varchar broker_server
        bigint account_login
        numeric balance
        numeric equity
        numeric margin
    }

    risk_events {
        bigserial risk_event_id PK
        timestamptz event_time
        varchar severity
        varchar event_type
        bigint instrument_id FK
        jsonb details
    }

    model_monitoring {
        bigserial monitoring_id PK
        uuid model_id FK
        timestamptz measured_at
        varchar metric_name
        numeric metric_value
        jsonb metadata
    }

    system_events {
        bigserial event_id PK
        timestamptz event_time
        varchar level
        varchar component
        varchar event_type
        text message
        jsonb payload
    }
```

### 3.2 Spesifikasi Tabel Basis Data

| Kelompok | Nama Tabel | Primary Key | Fungsi Utama & Atribut Kunci |
|---|---|---|---|
| **Master Data** | `instruments` | `instrument_id` (`BIGSERIAL`) | Daftar aset (`XAUUSD`, `EURUSD`, `GBPUSD`, `NASDAQ`, `USDJPY`), mapping `broker_symbol`, `asset_class`, spesifikasi kontrak (`contract_size`, `tick_size`, `tick_value`, batas lot), dan flag `enabled`. |
| **Market & Feature** | `market_candles` | `candle_id` (`BIGSERIAL`) | Data OHLCV historis per instrumen & timeframe dalam `TIMESTAMPTZ` (UTC), dilengkapi `tick_volume`, `real_volume`, `spread_points`, dan constraint validasi OHLC. |
| **Market & Feature** | `feature_values` | `feature_id` (`BIGSERIAL`) | Penyimpanan vektor fitur teknikal berversi (`feature_set_version`, default `v1-basic-multitf`) dalam kolom `JSONB` untuk fleksibilitas penambahan indikator tanpa migrasi kolom. |
| **ML & Evaluasi** | `model_registry` | `model_id` (`UUID`) | Katalog model terlatih: nama, tipe algoritma, versi, lokasi artefak (`.joblib`), rentang waktu training, `validation_metrics` (`JSONB`), dan siklus hidup (`DEVELOPMENT`, `VALIDATED`, `PAPER`, `PRODUCTION`, `RETIRED`). |
| **ML & Evaluasi** | `model_predictions` | `prediction_id` (`BIGSERIAL`) | Hasil inferensi probabilitas kelas (`probability_buy`, `probability_sell`, `probability_no_trade`) dan `raw_output` (`JSONB`) per candle. |
| **ML & Evaluasi** | `backtest_reports` | `report_id` (`BIGSERIAL`) | Ringkasan hasil backtest terstruktur: konfigurasi model, `confidence_threshold`, rentang test set, asumsi biaya (`assumptions`), metrik model (`model_metrics`), dan metrik pembanding (`rule_metrics`). |
| **Trading & Risk** | `trading_signals` | `signal_id` (`UUID`) | Kandidat sinyal trading (`BUY`/`SELL`/`FLAT`), harga entry, SL, TP, rasio R:R, confidence, dan status (`CANDIDATE`, `APPROVED`, `REJECTED`, `EXPIRED`, `EXECUTED`). |
| **Trading & Risk** | `risk_checks` | `risk_check_id` (`BIGSERIAL`) | Jejak audit hasil pemeriksaan *risk gate* atas setiap sinyal, termasuk fraksi risiko, estimasi lot, hasil tiap cek (`JSONB`), dan alasan penolakan. |
| **Trading & Risk** | `orders` | `order_id` (`BIGSERIAL`) | Pencatatan order (simulasi/demo) dengan `client_order_key` unik (idempotensi) dan `mt5_ticket`. |
| **Trading & Risk** | `positions` | `position_id` (`BIGSERIAL`) | Status posisi terbuka/tertutup (`OPEN`/`CLOSED`) untuk kebutuhan rekonsiliasi dengan broker. |
| **Trading & Risk** | `trades` | `trade_id` (`BIGSERIAL`) | Riwayat transaksi selesai lengkap dengan `gross_pnl`, `commission`, `swap`, `net_pnl`, dan `exit_reason`. |
| **Audit & Monitoring** | `account_snapshots` | `snapshot_id` (`BIGSERIAL`) | Potret kondisi akun demo MT5 secara periodik (`balance`, `equity`, `margin`, `free_margin`, `margin_level`). |
| **Audit & Monitoring** | `risk_events` | `risk_event_id` (`BIGSERIAL`) | Log kejadian risiko (*severity*, `event_type`, detail `JSONB`, waktu resolusi). |
| **Audit & Monitoring** | `model_monitoring` | `monitoring_id` (`BIGSERIAL`) | Pencatatan metrik pemantauan performa/drift model dari waktu ke waktu. |
| **Audit & Monitoring** | `system_events` | `event_id` (`BIGSERIAL`) | Log operasional sistem lintas komponen (`level`, `component`, `event_type`, `message`, `payload`). |

### 3.3 Integritas Data, Indexing, & Strategi Idempotensi
1. **Validasi Tingkat Database (`CHECK` Constraints)**:
   - Tabel `market_candles` menerapkan `CHECK(high >= low AND high >= GREATEST(open,close) AND low <= LEAST(open,close))` untuk menjamin tidak ada data OHLC cacat masuk ke database.
   - Enumerasi status pada `model_registry`, `trading_signals`, `orders`, dan `positions` dijaga menggunakan `CHECK` constraint.
2. **Operasi Idempoten (*Upsert*)**:
   - Seluruh operasi tulis berulang (`upsert_candles`, `upsert_features`, `persist_model_run`, `persist_backtest_report`) menggunakan `ON CONFLICT ... DO UPDATE` pada kunci unik komposit (misalnya `(instrument_id, timeframe, candle_time)`), sehingga proses pengunduhan ulang atau hitung ulang fitur aman tanpa menimbulkan duplikasi.
3. **Indeks Kueri Time-Series**:
   - Indeks komposit terurut menurun (`DESC`) diterapkan pada `market_candles`, `feature_values`, `model_predictions`, `trading_signals`, `trades`, dan `backtest_reports` untuk mempercepat pemuatan data terbaru pada dashboard dan pipeline.
4. **Normalisasi Zona Waktu**: Seluruh kolom waktu menggunakan `TIMESTAMPTZ` yang dinormalisasi ke **UTC**.

---

## 4. Desain Rekayasa Fitur & Model Machine Learning

### 4.1 Rekayasa Fitur (*Feature Engineering*)

Modul [`src/features/indicators.py`](file:///c:/xampp/htdocs/MAQTIS/src/features/indicators.py) dan [`src/features/pipeline.py`](file:///c:/xampp/htdocs/MAQTIS/src/features/pipeline.py) menghitung fitur teknikal yang dirancang agar **stasioner dan bebas skala harga (*scale-invariant*)**. Hal ini sangat krusial pada instrumen seperti `XAUUSD` yang mengalami pergeseran level harga signifikan lintas tahun (misal dari USD 1.800 ke >USD 2.700), sehingga fitur mentah seperti nilai `EMA` absolut cenderung menyebabkan *covariate shift*.

#### Daftar 19 Fitur Stasioner Utama (`STATIONARY_FEATURE_COLUMNS`)
| Kategori | Nama Fitur | Formula / Makna Teknis |
|---|---|---|
| **Volatilitas** | `atr_pct` | `atr_14 / close` — volatilitas relatif terhadap harga |
| **Volatilitas** | `atr_percentile_100` | Peringkat persentil `atr_14` dalam jendela 100 bar terakhir |
| **Volatilitas** | `range_compression` | Rasio rata-rata True Range 20 bar terhadap median 100 bar |
| **Tren & Jarak Harga** | `close_vs_ema20_atr` | `(close - ema_20) / atr_14` — deviasi harga terhadap EMA 20 dalam satuan ATR |
| **Tren & Jarak Harga** | `close_vs_ema50_atr` | `(close - ema_50) / atr_14` — deviasi harga terhadap EMA 50 dalam satuan ATR |
| **Tren & Jarak Harga** | `ema_spread_atr` | `(ema_20 - ema_50) / atr_14` — jarak antar EMA ternormalisasi ATR |
| **Tren & Kekuatan** | `ema_slope_20` | Persentase perubahan `ema_20` dalam 5 bar terakhir |
| **Tren & Kekuatan** | `adx_14` | Average Directional Index 14 periode (*Wilder smoothing*) |
| **Momentum** | `rsi_14` | Relative Strength Index 14 periode |
| **Momentum** | `macd_atr`, `macd_hist_atr` | `macd / atr_14` dan `macd_histogram / atr_14` (MACD 12, 26, 9 ternormalisasi) |
| **Return Historis** | `return_1`, `return_4`, `return_16` | Perubahan persentase `close` dalam 1, 4, dan 16 candle |
| **Struktur & Breakout** | `candle_body_ratio` | `|close - open| / (high - low)` — dominasi body candle |
| **Struktur & Breakout** | `breakout_distance_up` | `(close - highest_high_20_prev) / highest_high_20_prev` |
| **Struktur & Breakout** | `breakout_distance_down` | `(lowest_low_20_prev - close) / lowest_low_20_prev` |
| **Siklus Sesi Waktu** | `hour_sin`, `hour_cos` | Encoding siklikal jam UTC (`sin`/`cos` dari `2π × jam / 24`) untuk menangkap sesi pasar Asia/London/New York |

#### Penyelarasan Multi-Timeframe Anti-*Lookahead*
Saat mode multi-*timeframe* (`--use-multitf`) diaktifkan, fitur dari *timeframe* lebih tinggi (`D1`, `H4`, `H1`) digabungkan ke *timeframe* dasar (misal `M15`) menggunakan `pd.merge_asof(..., direction="backward")` berdasarkan `availability_time = candle_time + durasi_timeframe`.
- **Jaminan Integritas Temporal**: Informasi candle `H4` atau `D1` baru tersedia bagi model **setelah candle tersebut benar-benar selesai terbentuk**, sehingga mencegah *lookahead bias*.
- Total fitur dalam mode multi-TF stasioner mencapai hingga **76 fitur** (19 fitur dasar + 19×3 fitur berprefiks `D1_`, `H4_`, `H1_`).

### 4.2 Pelabelan Target (*Symmetric Triple-Barrier Labeling*)

Diimplementasikan pada [`src/labeling/triple_barrier.py`](file:///c:/xampp/htdocs/MAQTIS/src/labeling/triple_barrier.py), metode ini menyelaraskan label pelatihan langsung dengan mekanisme *Take Profit* (TP) dan *Stop Loss* (SL) pada simulasi *backtest*:
- Pada setiap candle ke-$i$ dengan harga referensi $\text{entry} = \text{close}_i$, sistem mengevaluasi skenario posisi **Long** dan **Short** selama maksimum $H$ candle ke depan (`time_horizon`, default 16):
  - **Skenario Long**: $\text{TP}_{\text{long}} = \text{entry} + m_{\text{tp}} \cdot \text{ATR}_{14}$, $\text{SL}_{\text{long}} = \text{entry} - m_{\text{sl}} \cdot \text{ATR}_{14}$
  - **Skenario Short**: $\text{TP}_{\text{short}} = \text{entry} - m_{\text{tp}} \cdot \text{ATR}_{14}$, $\text{SL}_{\text{short}} = \text{entry} + m_{\text{sl}} \cdot \text{ATR}_{14}$
- **Aturan Pemberian Label**:
  - `BUY`: Skenario Long menyentuh TP sebelum SL (dan lebih cepat dari skenario Short jika keduanya menang).
  - `SELL`: Skenario Short menyentuh TP sebelum SL.
  - `FLAT`: Tidak ada skenario yang mencapai TP dalam `time_horizon`, atau TP dan SL tersentuh pada candle yang sama (aturan konservatif `SAME_CANDLE`).

### 4.3 Pemisahan Data Kronologis & Embargo (*Anti-Leakage*)

Data time-series **tidak pernah diacak (*no random shuffle*)**. Pemisahan dilakukan secara kronologis ketat:
- **Train Set (60%)**: Data historis paling awal untuk pelatihan (`fit`) model.
- **Validation Set (20%)**: Data tengah untuk evaluasi pemilihan model, *confidence threshold*, dan rasio R:R.
- **Test Set (20%)**: Data paling mutakhir yang disimpan khusus untuk evaluasi *out-of-sample* dan *backtest* akhir.
- **Embargo (16 candle)**: Diterapkan di antara batas Train–Validation dan Validation–Test agar jendela pelabelan `time_horizon` tidak saling tumpang tindih antar split.

### 4.4 Arsitektur Model Machine Learning yang Digunakan

Seluruh model dibungkus ke dalam `sklearn.pipeline.Pipeline` ([`src/models/training.py`](file:///c:/xampp/htdocs/MAQTIS/src/models/training.py)) agar transformasi pra-pemrosesan identik saat pelatihan dan inferensi:

| Algoritma (`model_type`) | Tahap Preprocessing | Konfigurasi Hyperparameter Utama | Karakteristik & Peran |
|---|---|---|---|
| **LightGBM** (`lightgbm`) | `SimpleImputer(strategy="median")` | `LGBMClassifier`: `n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `colsample_bytree=0.8`, `subsample=0.8`, `min_child_samples=40`, `class_weight="balanced"`, `random_state=42` | Model non-linear berbasis *gradient boosted decision trees* (leaf-wise); cepat dan efektif menangkap interaksi antar indikator teknikal. |
| **XGBoost** (`xgboost`) | `SimpleImputer(strategy="median")` | `StringLabelXGBClassifier` (wrapper `XGBClassifier` + `LabelEncoder` + `compute_sample_weight("balanced")`): `n_estimators=300`, `learning_rate=0.05`, `max_depth=5`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=10`, `eval_metric="mlogloss"` | Model *gradient boosting* depth-wise dengan regularisasi kuat untuk menekan *overfitting* pada data pasar yang bising (*noisy*). |
| **Logistic Regression** (`logistic`) | `SimpleImputer(strategy="median")` → `StandardScaler()` | `LogisticRegression`: `max_iter=2000`, `class_weight="balanced"` | Model baseline linear sebagai tolok ukur (*benchmark*) performa minimal. |

### 4.5 Penyetelan *Confidence Threshold* & Optimasi *Walk-Forward*

1. **Filtering Probabilitas (`apply_confidence_threshold`)**:
   Untuk mencegah *overtrading* pada sinyal dengan keyakinan rendah, kelas `BUY` hanya diterbitkan jika $P(\text{BUY}) \ge \tau$ dan $P(\text{BUY}) > P(\text{SELL})$ (demikian pula untuk `SELL`); jika tidak memenuhi ambang $\tau$, sinyal ditetapkan sebagai `FLAT`.
2. **Auto-Tuning Threshold (`tune_confidence_threshold`)**:
   Saat mode otomatis (`threshold = 0.0`), sistem menguji kandidat ambang `0.45, 0.50, 0.55, 0.60, 0.65, 0.70` **khusus pada split Validation** menggunakan simulasi backtest dan memilih ambang dengan *expectancy* terbaik (dengan syarat minimal 15 transaksi).
3. **Auto-Optimize Walk-Forward ([`src/models/auto_optimize.py`](file:///c:/xampp/htdocs/MAQTIS/src/models/auto_optimize.py))**:
   Sistem menyediakan modul optimasi otomatis yang mengeksplorasi grid kandidat kombinasi:
   - Algoritma: `lightgbm`, `xgboost`
   - Rasio Risk-Reward: `1.5:1`, `2:1`, `3:1`, `4:1`
   - Confidence threshold: `0.45`, `0.50`, `0.55`, `0.60`
   Evaluasi dilakukan memakai **3-fold expanding walk-forward validation** secara ketat pada 80% data pertama (dengan embargo 16 bar di setiap lipatan), sebelum model pemenang dilatih ulang dan diuji sekali pada 20% Test Set.

---

## 5. Mesin Backtest, Manajemen Risiko, & Pengaman Eksekusi

### 5.1 Mesin Backtest (Fase 4 — `src/backtest/`)
Mesin *backtest* ([`src/backtest/engine.py`](file:///c:/xampp/htdocs/MAQTIS/src/backtest/engine.py), [`src/backtest/phase4.py`](file:///c:/xampp/htdocs/MAQTIS/src/backtest/phase4.py)) mengevaluasi performa finansial prediksi model pada *Test Set* dan membandingkannya dengan **Rule Baseline** (strategi sederhana berdasarkan arah `ema_slope_20`):
- **Mekanisme Eksekusi Realistis**: Posisi dibuka pada harga `open` candle $i+1$ (harga pertama yang benar-benar tersedia setelah candle sinyal ke-$i$ tutup), bukan harga `close` candle $i$.
- **Model Biaya Transaksi**: Memperhitungkan *spread*, *slippage*, komisi per kontrak, dan *swap* harian.
- **Aturan Intrabar Konservatif**: Apabila dalam satu candle harga menyentuh level SL dan TP secara bersamaan, sistem selalu mengasumsikan **Stop Loss tereksekusi lebih dahulu** (skenario terburuk).
- **Spesifikasi Instrumen Otomatis (`get_instrument_specs`)**:
  - `XAUUSD`: `point_size=0.01`, `contract_size=100`, `spread=20 pt`, `slippage=5 pt`
  - `EURUSD` / `GBPUSD`: `point_size=0.00001`, `contract_size=100.000`, `spread=12–15 pt`, `slippage=3 pt`
  - `USDJPY`: `point_size=0.001`, `contract_size=100.000`, `spread=15 pt`, `slippage=3 pt`
  - `NASDAQ` / `NAS100`: `point_size=0.01`, `contract_size=1`, `spread=150 pt`, `slippage=20 pt`
- **Metrik Evaluasi**: `trade_count`, `net_pnl`, `return_pct`, `win_rate`, `profit_factor`, `expectancy`, `max_drawdown_pct`, `sharpe`, `sortino`, `turnover`, `exposure_pct`, `total_cost`, serta rata-rata durasi tahan posisi (`avg_holding_bars`).

### 5.2 Mesin Manajemen Risiko (Fase 5 — `src/risk/engine.py`)
Modul risiko menegakkan batas eksposur modal melalui dua komponen utama:
1. **Dynamic Position Sizing (`calculate_lot_size`)**:
   Menghitung ukuran lot berdasarkan ekuitas, fraksi risiko, jarak *stop-loss*, serta `tick_size`, `tick_value`, `volume_min`, `volume_max`, dan `volume_step` dari kontrak broker (dibulatkan ke bawah secara konservatif dengan `round_down_volume`).
2. **Risk Gate (`evaluate_risk_gate`)**:
   Memvalidasi **10 syarat keselamatan** sebelum sinyal dinyatakan layak:
   - Status `kill_switch` tidak aktif
   - Arah valid (`BUY`/`SELL`)
   - Keberadaan *protective stop-loss* pada sisi yang benar
   - Risiko per transaksi $\le 0.5\%$ (`max_risk_per_trade = 0.005`)
   - Total risiko terbuka $\le 2.0\%$ (`max_open_risk = 0.02`)
   - Jumlah posisi terbuka $< 3$ (`max_positions = 3`)
   - Batas kerugian harian $\le 2.0\%$ (`max_daily_loss = 0.02`)
   - Batas *drawdown* dari puncak ekuitas $\le 5.0\%$ (`max_drawdown = 0.05`)
   - Validasi posisi *take-profit* (jika ditetapkan)
   - Pemeriksaan **idempotensi** (`idempotency_key`) untuk mencegah eksekusi ganda.

### 5.3 Simulator, Rekonsiliasi Demo, & Pengaman Fase 7 (`src/execution/`)
- **`SimulatedExecution` (`simulator.py`)**: Mensimulasikan alur pengajuan order (*paper trading*) termasuk deteksi duplikat, penolakan risiko, *partial fill*, dan rekonsiliasi internal.
- **Rekonsiliasi Akun Demo MT5 (`reconciliation.py`, `phase6.py`)**: Membaca posisi dan order terbuka dari akun demo MT5 secara *read-only*, mencocokkannya dengan state lokal (`reconcile_positions`, `reconcile_orders`), dan mendeteksi selisih (*missing*, *unexpected*, atau perbedaan field).
- **Execution Guard, Preflight, & Kill Switch (`guard.py`, `preflight.py`, `phase7.py`)**:
  - `ExecutionGuard` memastikan mode `DATA_ONLY` dan `PAPER` menolak aktivasi *live switch*, sementara mode `GUARDED_LIVE` selalu menetapkan `live_order_submission_enabled = False`.
  - `PreflightEvidence` memeriksa 11 bukti kesiapan operasional (validasi Fase 3–6, kesegaran kuotasi $\le 5$ detik, batas spread, status *kill switch*, persetujuan operator, dan *formal sign-off*).
  - `PersistentKillSwitch` menyimpan status penghentian darurat secara persisten pada `artifacts/kill-switch.json` dan hanya dapat dilepas oleh operator bernama.

---

## 6. Antarmuka Pengguna (Dashboard) & Sistem Notifikasi

### 6.1 Dashboard Web Streamlit (`src/dashboard/`)
Dashboard lokal dibangun dengan **Streamlit** dan **Plotly** (diakses pada `http://127.0.0.1:8501`) dengan pemisahan lapisan query *read-only* pada [`repository.py`](file:///c:/xampp/htdocs/MAQTIS/src/dashboard/repository.py). Terdapat **8 halaman navigasi utama**:

1. **Ringkasan**: Status koneksi PostgreSQL & MT5, mode eksekusi, status *kill switch*, jumlah candle, waktu candle terakhir (UTC), serta indikator kualitas data.
2. **Instrumen & Unduh**: Manajemen instrumen aktif serta kontrol unduh data historis MT5 secara asinkron di latar belakang (`download_runner.py`) lengkap dengan pemantauan log & progres.
3. **Data pasar**: Grafik *candlestick* interaktif Plotly, overlay indikator teknikal (EMA, ATR, RSI, MACD, ADX), laporan kualitas & *gap* data, serta fitur opsional **Live Market Feed** (polling tick Bid/Ask/Last MT5 tiap 2 detik secara *read-only*).
4. **Model**: Daftar model dari `model_registry`, parameter, distribusi label *triple-barrier*, tabel probabilitas prediksi terbaru, serta metrik evaluasi terpisah antara Validation dan Test.
5. **Backtest**: Perbandingan metrik model vs *Rule Baseline*, kurva ekuitas, asumsi biaya transaksi, daftar transaksi, serta riwayat laporan dari `backtest_reports` / `artifacts/`.
6. **Risk & demo**: Parameter batas risiko, hasil *risk gate*, snapshot akun demo MT5, status rekonsiliasi broker, dan status visual *kill switch*.
7. **Audit**: Penelusuran `system_events`, `risk_events`, dan `account_snapshots` dengan filter waktu & *severity* tanpa membocorkan kredensial.
8. **Panduan training**: Antarmuka pelatihan model & *auto-optimize* terpadu (`training_runner.py`), konfigurasi sinyal Telegram, serta panduan perintah CLI PowerShell/Docker.

### 6.2 Notifikasi Sinyal Telegram (`src/notifications/telegram.py`)
Modul notifikasi mengevaluasi candle terbaru menggunakan artefak model `.joblib` pilihan, menerapkan *confidence threshold*, memformat pesan HTML (instrumen, timeframe, arah sinyal, probabilitas, level SL/TP indikatif berbasis ATR, serta disclaimer riset), dan mengirimkannya ke Telegram Bot API dengan pelacakan status pada `artifacts/telegram-last-sent.json` agar sinyal pada candle yang sama tidak dikirim berulang.

---

## 7. Pengujian Perangkat Lunak & Penjaminan Mutu

Penjaminan mutu dilakukan melalui pengujian otomatis berbasis `pytest` yang tersebar pada **17 berkas uji** di direktori `tests/`. Hasil verifikasi terbaru menunjukkan seluruh **55 pengujian lulus (100% passed)**.

| Area Pengujian | Berkas Uji | Cakupan Verifikasi |
|---|---|---|
| Konfigurasi & Validasi Data | `test_config.py`, `test_validation.py`, `test_history.py` | Parsing `.env`, validasi OHLC & penghapusan duplikat, pembagian rentang unduh 14 hari. |
| Rekayasa Fitur | `test_features.py` | Perhitungan indikator teknikal, fitur stasioner, dan penyelarasan multi-TF tanpa *lookahead bias*. |
| Labeling & Model ML | `test_phase3.py`, `test_model_optimization.py`, `test_auto_optimize.py` | *Symmetric triple-barrier*, split kronologis + embargo, training LightGBM/XGBoost/Logistic, tuning threshold, dan *walk-forward optimization*. |
| Backtest | `test_backtest.py` | Simulasi P/L, biaya spread/slippage, aturan intrabar konservatif, dan kalkulasi metrik risiko-imbal hasil. |
| Risk & Execution Guard | `test_phase5.py`, `test_phase6.py`, `test_phase7.py` | *Position sizing*, 10 cek *risk gate*, simulator eksekusi, rekonsiliasi demo, `ExecutionGuard`, *preflight*, dan *kill switch*. |
| Dashboard & Notifikasi | `test_dashboard.py`, `test_dashboard_formatting.py`, `test_dashboard_live_feed.py`, `test_dashboard_download_runner.py`, `test_dashboard_training_runner.py`, `test_telegram.py` | Query repositori, pemformatan tampilan, polling live feed, manajemen job unduh & training, serta evaluasi & pengiriman pesan Telegram. |

---

## 8. Keamanan, Operasional, & Rekomendasi Pengembangan Lanjutan

### 8.1 Praktik Keamanan
- Kredensial sensitif (`DATABASE_URL`, `MT5_LOGIN`, `MT5_PASSWORD`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) dikelola sepenuhnya melalui variabel lingkungan pada `.env` (diabaikan oleh `.gitignore`) dan tidak pernah ditampilkan di antarmuka maupun log.
- Dashboard di-bind secara lokal (`127.0.0.1:8501`) dan tidak mengekspos endpoint eksekusi transaksi.
- Prosedur operasional standar (*startup*, *normal shutdown*, *incident response*, dan *rollback*) terdokumentasi pada [`docs/PHASE7_RUNBOOK.md`](file:///c:/xampp/htdocs/MAQTIS/docs/PHASE7_RUNBOOK.md).

### 8.2 Rekomendasi Pengembangan Lanjutan
1. **Isolasi Hak Akses Database**: Membuat *PostgreSQL role* khusus *read-only* untuk sesi dashboard pada deployment produksi internal.
2. **Ekspansi Multi-Aset (Fase 8)**: Melakukan verifikasi spesifikasi kontrak broker dan *backtest* lintas rezim pasar untuk `EURUSD`, `GBPUSD`, `USDJPY`, dan `NAS100`.
3. **Pemantauan Drift Model Otomatis**: Memanfaatkan tabel `model_monitoring` untuk mendeteksi penurunan akurasi atau pergeseran distribusi fitur (*feature drift*) secara berkala.
4. **Pengayaan Fitur Makro & Kalender Ekonomi**: Menambahkan filter sesi berita berdampak tinggi (*high-impact news filter*) untuk menekan risiko lonjakan spread/slippage ekstrem.
5. **Pengembangan Model Sideways (Mean-Reversion) & Regime-Based Routing**:
   - **Filter Sesi & Regime**: Memisahkan kondisi pasar *trending/breakout* (sesi London–NY, mis. `07:00–18:00 UTC` / `10:00–18:00 UTC` atau `ADX >= 20`) dari kondisi *sideways/range-bound* (sesi Asia/Rollover atau `ADX < 20`), terutama untuk timeframe kecil (`M15`/`M30`).
   - **Model Khusus Sideways (*Mean-Reversion*)**: Melatih model terpisah khusus pasar *sideways* dengan fitur *mean-reversion* (mis. Bollinger Band `%B`, *z-score* jarak harga terhadap `EMA 20`, `RSI` ekstrem, *rejection wick*, dan `range_compression`) serta parameter TP/SL lebih dekat (target kembali ke *mean*, mis. `TP 1.0–1.2× ATR`, SL ketat bila terjadi *breakout*).
   - **Validasi Biaya Spread**: Memastikan rata-rata target profit sesi *sideways* tetap melampaui biaya *spread + slippage* broker; bila rasio tidak sehat, sistem tetap memilih `FLAT`.
   - **Regime Router**: Menambahkan mekanisme pemilihan model otomatis pada tahap backtest dan signal (Telegram/live) agar menggunakan model *breakout* saat tren aktif dan model *sideways* saat pasar *range-bound*.
