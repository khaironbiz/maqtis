# Panduan Pembuatan & Cara Kerja Model MAQTIS

Dokumen ini menjelaskan secara teknis bagaimana model prediksi MAQTIS dibangun — mulai dari pengambilan data candle, rekayasa fitur, pelabelan target, pemisahan data, pelatihan model, penyetelan *confidence threshold*, hingga evaluasi backtest.

> **Batas keselamatan**: Model dan hasil backtest bersifat riset/eksperimen dan bukan rekomendasi trading. Dashboard maupun pipeline training tidak memiliki fungsi eksekusi order live.

---

## Ringkasan Alur Pipeline

```mermaid
flowchart LR
    A["1. Data MT5\n(M15, H1, H4, D1)"] --> B["2. Validasi & Simpan\nPostgreSQL (market_candles)"]
    B --> C["3. Fitur Multi-TF\n14 indikator x hingga 4 TF\n(feature_values)"]
    C --> D["4. Pelabelan Triple-Barrier\nBUY / SELL / FLAT"]
    D --> E["5. Split Kronologis\n60% Train / 20% Val / 20% Test\n+ Embargo 16 bar"]
    E --> F["6. Training Pipeline\nLightGBM / XGBoost / Logistic"]
    F --> G["7. Tuning Threshold\n(hanya di Validation)"]
    G --> H["8. Simpan Artefak\n.joblib + model_registry\n+ model_predictions"]
    H --> I["9. Evaluasi Backtest\n(Test Set vs Rule Baseline)"]
```

---

## 1. Sumber Data & Validasi

- **Modul**: `src/data/history.py`, `src/data/collector.py`, `src/data/validation.py`
- Data candle OHLCV diambil dari MetaTrader 5 per potongan 14 hari (idempoten / upsert) untuk timeframe `M15`, `H1`, `H4`, dan `D1`.
- Semua waktu candle dinormalisasi ke **UTC**.
- Candle yang sedang terbentuk (*incomplete bar*) dibuang.
- Validasi OHLC memastikan:
  - `high >= low`
  - `high >= max(open, close)` dan `low <= min(open, close)`
  - seluruh harga `> 0`, tanpa duplikat timestamp.
- Data disimpan ke tabel PostgreSQL `market_candles`.

---

## 2. Rekayasa Fitur (*Feature Engineering*)

- **Modul**: `src/features/indicators.py`, `src/features/pipeline.py`
- Untuk setiap candle dihitung **14 fitur teknikal dasar**:

| Kategori | Kolom Fitur | Deskripsi Singkat |
|---|---|---|
| Volatilitas | `atr_14` | Average True Range 14 periode |
| Volatilitas | `atr_percentile_100` | Peringkat persentil `atr_14` dalam 100 bar terakhir |
| Volatilitas | `range_compression` | Rasio rata-rata True Range 20 bar terhadap median 100 bar |
| Tren | `ema_20`, `ema_50` | Exponential Moving Average 20 & 50 periode |
| Tren | `ema_slope_20` | Perubahan persentase `ema_20` dalam 5 bar |
| Tren | `adx_14` | Average Directional Index 14 periode (Wilder smoothing) |
| Momentum | `rsi_14` | Relative Strength Index 14 periode |
| Momentum | `macd`, `macd_signal`, `macd_histogram` | MACD (12, 26, 9) |
| Struktur & Breakout | `candle_body_ratio` | `abs(close - open) / (high - low)` |
| Struktur & Breakout | `breakout_distance_up` | Jarak relatif `close` terhadap highest high 20 bar sebelumnya |
| Struktur & Breakout | `breakout_distance_down` | Jarak relatif `close` terhadap lowest low 20 bar sebelumnya |

### Penyelarasan Multi-Timeframe (Anti-Lookahead)
- Fitur timeframe lebih tinggi (`D1`, `H4`, `H1`) digabungkan ke timeframe dasar memakai `pd.merge_asof(..., direction="backward")` berdasarkan `availability_time = candle_time + durasi_timeframe`.
- Artinya, fitur candle `H4` atau `D1` **baru boleh dipakai setelah candle tersebut benar-benar tutup** — mencegah kebocoran informasi masa depan (*lookahead bias*).
- Jika opsi **Fitur multi-TF** aktif (`--use-multitf`), model memakai hingga **56 fitur** (14 fitur dasar + 14×3 fitur berprefiks `D1_`, `H4_`, `H1_`).
- Seluruh fitur disimpan berversi (default `v1-basic-multitf`) ke tabel `feature_values`.

---

## 3. Pelabelan Target (Triple-Barrier)

- **Modul**: `src/labeling/triple_barrier.py`
- Untuk setiap candle `i` dengan harga masuk `entry = close[i]`, sistem memantau hingga `time_horizon` candle ke depan (default `16`):
  - **Batas atas (Target)**: `entry + target_atr_multiple × atr_14` (default `2.0 × ATR`)
  - **Batas bawah (Stop)**: `entry - stop_atr_multiple × atr_14` (default `1.0 × ATR`)
  - **Batas waktu**: `time_horizon` candle (default `16`)
- Aturan pemberian label:
  - **`BUY`**: batas atas tersentuh lebih dulu.
  - **`SELL`**: batas bawah tersentuh lebih dulu.
  - **`FLAT`**: tidak ada batas yang tersentuh dalam `time_horizon`, **atau** batas atas & bawah tersentuh di candle yang sama (aturan konservatif `SAME_CANDLE_CONSERVATIVE`).

> **Catatan distribusi kelas**: Dengan rasio default `+2× ATR` vs `-1× ATR`, batas bawah 2× lebih dekat dari batas atas sehingga label `SELL` secara alami muncul lebih banyak (~55–62%) dibanding `BUY`.

---

## 4. Pemisahan Data Kronologis & Embargo

- **Modul**: `src/labeling/triple_barrier.py` (`chronological_split`)
- Data **tidak pernah diacak** (*no random shuffle*) agar evaluasi mencerminkan kondisi real-time dan menghindari *data leakage*:
  - **Train**: `60%` data paling awal
  - **Validation**: `20%` data tengah (untuk evaluasi & tuning threshold/parameter)
  - **Test**: `20%` data paling baru (untuk evaluasi *out-of-sample* & backtest)
- Di antara batas Train–Validation dan Validation–Test dibuang **16 candle (embargo)** agar jendela pelabelan `time_horizon` tidak tumpang tindih antar split.

---

## 5. Arsitektur Model & Proses Pelatihan

- **Modul**: `src/models/training.py`, `src/models/phase3.py`
- Setiap model dibungkus dalam `sklearn.pipeline.Pipeline` agar preprocessing identik antara training dan inferensi:

| `model_type` | Preprocessing | Estimator | Catatan |
|---|---|---|---|
| `lightgbm` *(default UI)* | `SimpleImputer(median)` | `LGBMClassifier` (`300` trees, `lr=0.05`, `num_leaves=31`, `class_weight="balanced"`) | Non-linear, cepat, menangkap interaksi antar indikator |
| `xgboost` | `SimpleImputer(median)` | `XGBClassifier` (`300` trees, `lr=0.05`, `max_depth=5`, `sample_weight` balanced) | Non-linear dengan regularisasi tree |
| `logistic` *(baseline)* | `SimpleImputer(median)` → `StandardScaler` | `LogisticRegression(max_iter=2000, class_weight="balanced")` | Baseline linear sederhana |

- Model hanya di-`fit()` pada split **Train**.
- Metrik evaluasi yang dicatat untuk **Validation** dan **Test**: `balanced_accuracy`, `log_loss`, serta `precision`, `recall`, dan `f1-score` per kelas (`BUY`, `FLAT`, `SELL`).

---

## 6. Penyetelan *Confidence Threshold*

- **Modul**: `src/models/training.py` (`apply_confidence_threshold`, `tune_confidence_threshold`)
- Untuk mencegah *overtrading* akibat sinyal lemah (misal `P(BUY)=0.36` vs `P(SELL)=0.34`), prediksi disaring dengan ambang probabilitas:
  - `BUY` jika `P(BUY) >= threshold` dan `P(BUY) > P(SELL)`
  - `SELL` jika `P(SELL) >= threshold` dan `P(SELL) > P(BUY)`
  - selain itu → `FLAT` (tidak masuk posisi)
- Jika `confidence_threshold = 0.00` (mode **auto**), sistem menguji kandidat `0.45, 0.50, 0.55, 0.60, 0.65, 0.70` **khusus pada split Validation** menggunakan simulasi backtest dan memilih threshold dengan *expectancy* terbaik (minimal `15` trade).

---

## 7. Serialisasi, Registry, & Backtest Evaluasi

- **Artefak model**: disimpan ke `artifacts/<INSTRUMEN>_<TF>_<VERSI>.joblib` berisi objek `model`, `model_type`, `use_multitf`, `confidence_threshold`, `feature_columns`, dan `training_range`.
- **Database**:
  - Metadata & metrik validasi/test dicatat ke `model_registry`.
  - Probabilitas & label prediksi split **Test** disimpan ke `model_predictions`.
- **Backtest (Fase 4 — `src/backtest/phase4.py`, `src/backtest/engine.py`)**:
  - Menguji prediksi model pada split **Test** dan membandingkannya dengan **Rule Baseline** (sinyal dari tanda `ema_slope_20`).
  - Spesifikasi instrumen dipilih otomatis melalui `get_instrument_specs()`:
    - `XAUUSD`: `point_size=0.01`, `contract_size=100`, `spread=20 pt`, `slippage=5 pt`
    - `EURUSD` / `GBPUSD`: `point_size=0.00001`, `contract_size=100000`, `spread=12–15 pt`, `slippage=3 pt`
    - `USDJPY`: `point_size=0.001`, `contract_size=100000`, `spread=15 pt`, `slippage=3 pt`
    - `NASDAQ` / `NAS100`: `point_size=0.01`, `contract_size=1`, `spread=150 pt`, `slippage=20 pt`
  - Aturan intrabar bersifat konservatif: jika Stop Loss dan Take Profit tersentuh di candle yang sama, Stop Loss dianggap tereksekusi lebih dulu.
  - Laporan disimpan ke `artifacts/phase4-report-*.json` dan langsung terbaca di halaman **Backtest** pada dashboard.

---

## Cara Menjalankan Training

### Melalui Dashboard
Buka `http://localhost:8501` → menu **Panduan training** → pilih Instrumen, Timeframe, Algoritma model (`lightgbm` / `xgboost` / `logistic`), centang **Fitur multi-TF**, atur **Confidence threshold** (`0.00` untuk auto), lalu klik **Mulai Training**.

### Melalui CLI (Docker)
```powershell
# 1. Hitung & simpan fitur
docker compose exec app python -m src.features.pipeline --instrument XAUUSD --base-timeframe M15 --timeframes D1 H4 H1 M15 --store --report artifacts/xauusd-phase2-quality.json

# 2. Latih model (LightGBM + multi-TF + auto threshold di validation)
docker compose exec app python -m src.models.phase3 --instrument XAUUSD --timeframe M15 --feature-set-version v1-basic-multitf --time-horizon 16 --model-version phase3-lgbm-v1 --model-type lightgbm --use-multitf --confidence-threshold 0.0 --store --report artifacts/xauusd-phase3-report.json

# 3. Backtest pada test set
docker compose exec app python -m src.backtest.phase4 --instrument XAUUSD --timeframe M15 --model artifacts/XAUUSD_M15_phase3-lgbm-v1.joblib --report artifacts/phase4-report-xauusd-m15-phase3-lgbm-v1.json
```
