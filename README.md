# MAQTIS

Prototipe riset pasar XAUUSD dengan sumber data MetaTrader 5 (MT5), penyimpanan PostgreSQL, fitur teknikal, model baseline, backtest, dan dashboard lokal.

## Status dan batas keselamatan

- Fase 0-6 tersedia: ingestion data, fitur, baseline ML, backtest, risk gate, simulator, dan rekonsiliasi MT5 demo read-only.
- Fase 7 menyediakan preflight dan kill switch; bukan implementasi live trading.
- Fase 8 (ekspansi multi-aset) belum dikerjakan.
- Dashboard read-only. Tidak ada fungsi submit, modify, close, atau cancel order.
- Model/backtest adalah eksperimen, bukan nasihat atau jaminan trading. Hasil saat ini belum mendukung penggunaan live.

## Persyaratan

- Windows 10/11 dan Python 3.11 64-bit.
- Terminal MT5 aktif dan simbol broker yang benar.
- PostgreSQL; Docker Compose tersedia untuk menjalankan database lokal.

## Setup

Jalankan dari PowerShell di root proyek:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
docker compose up -d db
```

Pastikan `DATABASE_URL` pada `.env` menunjuk ke host/port PostgreSQL yang benar. Dengan port default pada `docker-compose.yml`, aplikasi Windows biasanya memakai `localhost:5433`; dari dalam container, gunakan host `db:5432`.

Jika database belum memiliki schema, jalankan:

```powershell
psql -h localhost -p 5433 -U postgres -d maqtis -f sql/schema.sql
```

Sesuaikan `MT5_SYMBOL` dan instrumen pada konfigurasi dengan nama simbol persis dari broker. Jangan masukkan kredensial ke dokumen atau log.

## Mengumpulkan candle

Collector berjalan di Windows bersama terminal MT5. Contoh mengambil 5.000 candle M15:

```powershell
python -m src.data.collector --symbol XAUUSD --instrument XAUUSD --timeframe M15 --bars 5000
```

Ganti `--symbol` jika broker menggunakan nama lain, misalnya `XAUUSD.a`. Collector mengabaikan candle yang sedang terbentuk. Untuk mengunduh histori lima tahun bertahap bagi M15, H1, H4, dan D1:

```powershell
python -m src.data.history --symbol XAUUSD --instrument XAUUSD --years 5 --timeframes M15 H1 H4 D1
```

Unduhan diproses per rentang 14 hari dan aman dijalankan ulang (upsert). Periksa `start_coverage_complete` pada laporan. Jika `false`, naikkan **Max bars in chart** di MT5 (Tools > Options > Charts), lalu jalankan ulang perintah. Histori aktual tetap bergantung pada broker.

## Menjalankan dashboard

Pastikan PostgreSQL aktif, lalu jalankan:

```powershell
python -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Buka [http://127.0.0.1:8501](http://127.0.0.1:8501). Dashboard menyediakan ringkasan, data pasar, model, backtest, risk/demo, audit, serta panduan training.

Pada halaman **Data pasar**, aktifkan **Live market feed** untuk melihat Bid/Ask/Last dan grafik tick MT5 yang diperbarui setiap dua detik. Feed ini bersifat read-only, tidak menyimpan tick ke database, dan memerlukan terminal MT5 serta simbol broker yang tepat.

## Alur fitur dan training

### 1. Hitung dan simpan fitur

Jalankan laporan kualitas tanpa menulis fitur terlebih dahulu:

```powershell
python -m src.features.pipeline --instrument XAUUSD --base-timeframe M15 --timeframes D1 H4 H1 M15 --report artifacts/phase2-quality.json
```

Jika datanya sesuai, simpan fitur berversi:

```powershell
python -m src.features.pipeline --instrument XAUUSD --base-timeframe M15 --timeframes D1 H4 H1 M15 --store --report artifacts/phase2-quality.json
```

Versi fitur default adalah `v1-basic-multitf`. Fitur timeframe tinggi diselaraskan hanya setelah candle selesai. Model baseline saat ini memakai fitur timeframe yang dipilih; fitur timeframe lain belum otomatis digunakan sebagai input classifier.

### 2. Latih baseline

```powershell
python -m src.models.phase3 --instrument XAUUSD --timeframe M15 --feature-set-version v1-basic-multitf --time-horizon 16 --model-version phase3-v1 --report artifacts/phase3-report.json
```

Tambahkan `--store` untuk mencatat model di registry dan menyimpan prediksi test ke PostgreSQL:

```powershell
python -m src.models.phase3 --instrument XAUUSD --timeframe M15 --feature-set-version v1-basic-multitf --time-horizon 16 --model-version phase3-v1 --store --report artifacts/phase3-report.json
```

Label triple-barrier default memakai target 2x ATR, stop 1x ATR, dan horizon 16 candle. Split bersifat kronologis dengan purge/embargo. Gunakan validation untuk evaluasi atau pemilihan parameter; jangan tuning menggunakan test set. Histori yang pendek atau tidak mencakup beragam kondisi pasar membuat hasil tidak stabil.

### 3. Jalankan backtest

```powershell
python -m src.backtest.phase4 --instrument XAUUSD --timeframe M15 --model artifacts/XAUUSD_M15_phase3-v1.joblib --report artifacts/phase4-report.json
```

Backtest membandingkan model dengan rule baseline dan memasukkan asumsi biaya/fill. Pastikan spread, slippage, komisi, swap, ukuran kontrak, dan volume sesuai broker sebelum menafsirkan hasil.

## Operasional risk dan demo

Pemeriksaan risk dan simulator paper:

```powershell
python -m src.risk.phase5 --side BUY --entry 3780 --stop-loss 3770 --take-profit 3800 --simulate
```

Rekonsiliasi MT5 demo read-only:

```powershell
python -m src.execution.phase6 --symbol XAUUSD
```

Preflight Fase 7 dan kill switch dijelaskan di [docs/PHASE7_RUNBOOK.md](./docs/PHASE7_RUNBOOK.md). Preflight/guard tidak mengaktifkan live order submission.

## Pengujian

```powershell
python -m pytest -q
```

## Dokumentasi terkait

- [Panduan pembuatan & cara kerja model](./docs/MODEL_GUIDE.md)
- [Rencana dashboard](./docs/DASHBOARD_PLAN.md)
- [Runbook Fase 7](./docs/PHASE7_RUNBOOK.md)

Spot gold/forex tick volume adalah volume dari broker, bukan volume global terkonsolidasi. Semua waktu candle dinormalisasi ke UTC. Produk NASDAQ perlu ditentukan secara spesifik (contoh CFD NAS100, NQ, atau MNQ) sebelum konfigurasi.
