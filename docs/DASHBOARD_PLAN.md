# Rencana Dashboard MAQTIS

## 1. Tujuan

Menyediakan dashboard lokal untuk memantau data pasar, kualitas data, hasil riset model, simulasi/backtest, risk gate, dan status koneksi MT5. Dashboard tahap awal bersifat **read-only** dan tidak melakukan transaksi.

## 2. Kondisi saat ini

- Streamlit dan Plotly sudah tercantum di `requirements.txt`.
- Data dan hasil proses disimpan di PostgreSQL.
- Pipeline data, fitur, labeling/model, backtest, risk simulator, rekonsiliasi MT5 demo, serta guard preflight tersedia.
- Dashboard MVP read-only tersedia di `src/dashboard/app.py`.
- Dashboard dapat dijalankan lokal pada `http://127.0.0.1:8501`.
- Halaman Data Pasar menyediakan polling tick MT5 read-only setiap 2 detik saat diaktifkan operator.
- Live order submission tetap nonaktif dan tidak termasuk ruang lingkup dashboard.

## 3. Pengguna dan deployment

- Pengguna: operator lokal MAQTIS.
- Platform: Windows 10/11, Python 3.11 64-bit.
- Framework UI: Streamlit; visualisasi: Plotly.
- Deployment: lokal, bind ke `127.0.0.1` secara default.
- Database: PostgreSQL melalui SQLAlchemy.
- Dashboard harus tetap dapat menampilkan status parsial saat MT5 tidak tersedia, selama PostgreSQL dapat diakses.

## 4. Navigasi dan halaman

### 4.1 Ringkasan

- Status PostgreSQL dan MT5 dengan waktu pemeriksaan terakhir.
- Mode eksekusi dan status live switch/kill switch.
- Instrumen serta timeframe aktif.
- Waktu candle terakhir, jumlah candle, dan jumlah data pada timeframe terkait.
- Indikator kualitas: duplikat, OHLC invalid, dan gap.
- Penanda jelas jika timeframe belum memiliki data.

### 4.2 Data pasar dan kualitas

- Pilih instrumen dan timeframe.
- Grafik candle dengan volume/spread bila tersedia.
- Feed tick live opsional (Bid/Ask/Last) dan grafik harga, polling 2 detik.
- Overlay indikator fitur seperti ATR, RSI, EMA, MACD, dan ADX.
- Rentang waktu data dan tabel candle terbaru.
- Laporan kualitas dan gap data.
- Semua waktu ditampilkan dalam UTC; label zona waktu terlihat.

### 4.3 Model dan prediksi

- Versi model, status model, rentang data training, dan feature-set version.
- Distribusi label triple-barrier.
- Prediksi dan probabilitas, bila tersedia.
- Metrik validation dan test ditampilkan terpisah.
- Penjelasan bahwa metrik historis bukan jaminan performa mendatang.

### 4.4 Backtest

- Ringkasan transaksi, net P/L, profit factor, expectancy, win rate, max drawdown, Sharpe/Sortino, biaya, turnover, dan exposure.
- Kurva ekuitas dan tabel transaksi.
- Asumsi backtest: spread, slippage, komisi, swap, ukuran kontrak, volume, dan fill intrabar.
- Bandingkan hasil model dengan rule baseline.
- Hasil negatif atau sampel kecil ditandai jelas, bukan disamarkan.

### 4.5 Risk dan demo

- Batas risk per trade, agregat, daily loss, drawdown, serta jumlah posisi.
- Hasil risk gate terakhir beserta alasan reject.
- Snapshot akun demo dan informasi metadata kontrak/simbol.
- Jumlah posisi/order broker dan status rekonsiliasi.
- Kill switch diberi status visual yang menonjol.
- Tahap awal tidak memiliki tombol submit, modify, close, atau cancel order.

### 4.6 Audit dan sistem

- System events, risk events, dan snapshot akun.
- Waktu event, severity, komponen, ringkasan, dan payload terpilih.
- Filter waktu, instrumen, dan severity.
- Hindari menampilkan kredensial, password, atau data sensitif.

### 4.7 Panduan training

- Langkah pengumpulan candle per timeframe, pemeriksaan kualitas, penyimpanan fitur, training baseline, dan evaluasi.
- Perintah PowerShell yang dapat disalin.
- Batasan model, split kronologis, test-set, biaya backtest, dan tick volume.
- Tidak ada tombol untuk menjalankan training dari dashboard.

## 5. Sumber data

| Area UI | Sumber utama |
|---|---|
| Candle dan ringkasan kualitas | `market_candles`, `instruments` |
| Fitur | `feature_values` |
| Model dan metrik | `model_registry`, artifact model |
| Prediksi | `model_predictions` |
| Sinyal dan risk checks | `trading_signals`, `risk_checks` |
| Order, posisi, trade | `orders`, `positions`, `trades` |
| Akun dan audit | `account_snapshots`, `risk_events`, `system_events` |
| Backtest | Laporan JSON pada direktori `artifacts/` pada MVP |

Data MT5 live hanya dibaca melalui `symbol_info_tick` dari konektor; operator mengaktifkan feed secara manual. Dashboard tidak mengirim instruksi transaksi.

## 6. Arsitektur yang disarankan

```text
Browser lokal
  -> Streamlit pages/components
  -> service/query layer (read-only)
  -> SQLAlchemy
  -> PostgreSQL

Status MT5 demo -> adapter read-only yang sudah ada
Laporan backtest -> artifacts/*.json
```

- Buat modul `src/dashboard/` untuk entry point dan halaman.
- Buat modul query/service terpisah agar SQL dan aturan presentasi tidak bercampur.
- Gunakan query terparameterisasi dan batasi ukuran hasil.
- Gunakan koneksi database read-only khusus dashboard bila memungkinkan.
- Cache hanya data historis yang aman; status koneksi dan kill switch harus diperiksa ulang secara berkala.
- Tampilkan waktu pembaruan data dan pesan error yang eksplisit.

## 7. Tahapan implementasi

Status implementasi: tahap A-C tersedia; tahap D berjalan untuk penggunaan lokal. Penggunaan DB read-only dijaga oleh query SELECT di dashboard, tetapi penerapan PostgreSQL role read-only terpisah masih disarankan untuk deployment yang lebih ketat.

### Tahap A — MVP observabilitas

- Entry point Streamlit.
- Ringkasan koneksi, candle terbaru, kualitas data, dan grafik harga.
- Pilihan instrumen/timeframe dan rentang waktu.
- Empty state yang informatif ketika data tidak ada.

### Tahap B — Panel riset

- Fitur teknikal dan distribusi label.
- Informasi model, metrik validation/test.
- Backtest report, transaksi, kurva ekuitas, asumsi biaya, dan baseline.

### Tahap C — Panel operasional demo

- Snapshot akun, metadata simbol, status MT5.
- Rekonsiliasi posisi/order dan risk gate.
- Kill switch dan audit event yang mudah ditemukan.
- Tetap read-only; tidak ada aksi transaksi.

### Tahap D — Pengerasan dan rilis lokal

- Read-only database role, penanganan kegagalan koneksi, query timeout, logging.
- Uji halaman dan query, dokumentasi setup, serta smoke test browser.
- Konfigurasi host lokal, port, dan cara menjalankan dashboard.

## 8. Keamanan dan batasan

- Dashboard tahap awal hanya untuk penggunaan lokal.
- Feed live dimatikan secara default; operator harus mengaktifkannya dan memilih simbol MT5 yang tepat.
- Jangan menampilkan nilai `.env`, password MT5, atau kredensial database.
- Jangan menambahkan endpoint atau tombol yang dapat mengirim order.
- Jangan menganggap tampilan status `preflight` sebagai persetujuan live.
- Semua hasil model/backtest diberi disclaimer riset dan keterbatasan sampel.
- Jika akses MT5 gagal, tampilkan status unavailable; jangan membuat nilai sukses palsu.

## 9. Kriteria penerimaan MVP

- Dashboard dapat dijalankan lokal dan dibuka pada browser.
- Membaca PostgreSQL tanpa mengubah data.
- Menampilkan jumlah candle, waktu candle terakhir UTC, dan grafik sesuai filter.
- Membedakan dengan jelas kondisi data kosong, stale, dan koneksi gagal.
- Menampilkan kualitas data secara benar dan konsisten dengan pipeline.
- Tidak membocorkan kredensial dan tidak menyediakan fungsi trading.
- Tes unit untuk query/service, dan smoke test untuk halaman utama.
- README menjelaskan setup, perintah menjalankan, port, dan troubleshooting.

## 10. Perintah menjalankan dashboard

```powershell
python -m streamlit run src/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

URL lokal yang diharapkan: `http://127.0.0.1:8501`.

Dashboard saat ini menampilkan database yang tersedia dan snapshot/reconciliation MT5 terakhir yang tersimpan. Pembacaan status MT5 langsung maupun tindakan order tidak dijalankan otomatis oleh UI.
