import json
import logging
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import settings
from src.dashboard.formatting import candle_freshness
from src.dashboard.live_feed import read_live_quote
from src.dashboard import repository
from src.execution.guard import PersistentKillSwitch
from src.features.pipeline import compute_quality_report


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("maqtis.dashboard")

st.set_page_config(
    page_title="MAQTIS Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def show_db_error(error: Exception) -> None:
    logger.exception("Dashboard data query failed")
    st.error(
        f"Data tidak dapat dimuat ({type(error).__name__}). "
        "Periksa koneksi PostgreSQL dan lihat log terminal untuk detail."
    )


def format_utc(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")


def show_summary(instrument: str, timeframe: str) -> None:
    st.header("Ringkasan")
    try:
        database_ok = repository.check_database()
        instruments = repository.get_instruments()
        market = repository.get_market_data(instrument, timeframe, limit=5000)
        snapshots = repository.get_latest_snapshots(limit=1)
        latest_events = repository.get_system_events(limit=20)
    except Exception as error:
        show_db_error(error)
        return

    last_candle = market["candle_time"].iloc[-1] if not market.empty else None
    freshness = candle_freshness(last_candle, timeframe)
    latest_snapshot = snapshots[0] if snapshots else None
    last_reconciliation = next(
        (event for event in latest_events if event["event_type"] == "DEMO_RECONCILIATION"),
        None,
    )
    try:
        kill_active = PersistentKillSwitch().is_active()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        logger.exception("Unable to read kill-switch state")
        st.error(f"Status kill switch tidak dapat dibaca ({type(error).__name__}).")
        kill_active = None

    top = st.columns(4)
    top[0].metric("PostgreSQL", "Terhubung" if database_ok else "Tidak terhubung")
    top[1].metric("Mode", settings.execution_mode)
    top[2].metric("Live execution", "OFF" if not settings.live_execution_enabled else "AKTIF")
    top[3].metric(
        "Kill switch",
        "AKTIF" if kill_active else "OFF" if kill_active is False else "Tidak diketahui",
    )

    stats = st.columns(5)
    stats[0].metric("Instrumen terdaftar", len(instruments))
    stats[1].metric("Candle tersimpan", len(market))
    stats[2].metric("Candle terakhir (UTC)", format_utc(last_candle))
    stats[3].metric("Kesegaran candle", freshness["status"].replace("_", " ").upper())
    stats[4].metric(
        "Rekonsiliasi demo terakhir",
        "Ada" if last_reconciliation else "Belum tercatat",
    )
    if freshness["status"] in ("stale", "future_data"):
        st.warning(
            "Data candle mungkin tidak terkini atau timestamp berada di masa depan. "
            "Periksa collector, terminal MT5, dan zona waktu sumber."
        )

    if market.empty:
        st.info(f"Belum ada data candle untuk {instrument} / {timeframe}.")
    else:
        quality = compute_quality_report(market, timeframe)
        st.subheader("Kualitas data terbaru")
        qcols = st.columns(4)
        qcols[0].metric("Gap terdeteksi", quality["gap_count"])
        qcols[1].metric("Duplikat", quality["duplicate_count"])
        qcols[2].metric("OHLC invalid", quality["invalid_ohlc_count"])
        qcols[3].metric("Periode sampel", f"{format_utc(quality['start'])} - {format_utc(quality['end'])}")
        st.caption("Kualitas dihitung dari maksimal 5.000 candle terakhir untuk filter terpilih.")

    if latest_snapshot:
        st.subheader("Snapshot akun demo terakhir")
        st.caption(
            f"{latest_snapshot.get('broker_server') or 'Server tidak diketahui'} · "
            f"{latest_snapshot.get('currency') or 'Mata uang tidak diketahui'} · "
            f"{format_utc(latest_snapshot.get('captured_at'))}"
        )
        st.write(
            f"Balance: {latest_snapshot.get('balance')} · "
            f"Equity: {latest_snapshot.get('equity')} · "
            f"Free margin: {latest_snapshot.get('free_margin')}"
        )
    else:
        st.info("Belum ada snapshot akun tersimpan. Jalankan rekonsiliasi demo untuk mengisinya.")


def show_market_data(instrument: str, timeframe: str) -> None:
    st.header("Data pasar dan kualitas")
    broker_symbol = next(
        (
            item.get("broker_symbol")
            for item in repository.get_instruments()
            if item.get("code") == instrument
        ),
        instrument,
    )
    show_live = st.checkbox(
        "Aktifkan live market feed (read-only, polling 2 detik)",
        value=False,
        key=f"live_feed_enabled_{instrument}",
    )
    if show_live:
        live_symbol = st.text_input(
            "Simbol broker MT5",
            value=broker_symbol or settings.mt5_symbol,
            key=f"live_feed_symbol_{instrument}",
            help="Gunakan nama simbol persis seperti yang tampil di terminal MT5.",
        )
        show_live_market(live_symbol)

    limit = st.slider("Jumlah candle", min_value=100, max_value=5000, value=1000, step=100)
    try:
        market = repository.get_market_data(instrument, timeframe, limit=limit)
    except Exception as error:
        show_db_error(error)
        return

    if market.empty:
        st.info("Belum ada candle untuk pilihan ini.")
        return

    report = compute_quality_report(market, timeframe)
    freshness = candle_freshness(market["candle_time"].iloc[-1], timeframe)
    quality_cols = st.columns(5)
    quality_cols[0].metric("Bar sampel", report["row_count"])
    quality_cols[1].metric("Gap", report["gap_count"])
    quality_cols[2].metric("Duplikat", report["duplicate_count"])
    quality_cols[3].metric("OHLC invalid", report["invalid_ohlc_count"])
    quality_cols[4].metric("Kesegaran", freshness["status"].replace("_", " ").upper())
    st.caption(f"Rentang UTC: {format_utc(report['start'])} sampai {format_utc(report['end'])}")

    try:
        features = repository.get_feature_data(
            instrument,
            timeframe,
            market["candle_time"].tolist(),
        )
    except Exception as error:
        logger.exception("Dashboard feature query failed")
        features = pd.DataFrame()
        st.warning(f"Fitur belum dapat dimuat ({type(error).__name__}). Grafik candle tetap tersedia.")
    if not features.empty:
        market = market.merge(features, on="candle_time", how="left")

    figure = go.Figure(data=[go.Candlestick(
        x=market["candle_time"],
        open=market["open"],
        high=market["high"],
        low=market["low"],
        close=market["close"],
        name=f"{instrument} {timeframe}",
    )])
    for column, label, color in (
        ("ema_20", "EMA 20", "#f59e0b"),
        ("ema_50", "EMA 50", "#3b82f6"),
    ):
        if column in market and market[column].notna().any():
            figure.add_trace(go.Scatter(
                x=market["candle_time"],
                y=market[column],
                mode="lines",
                name=label,
                line={"color": color, "width": 1},
            ))
    figure.update_layout(
        height=600,
        xaxis_title="Waktu (UTC)",
        yaxis_title="Harga",
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h"},
    )
    st.plotly_chart(figure, width="stretch")

    if "tick_volume" in market and market["tick_volume"].notna().any():
        volume_chart = go.Figure(go.Bar(
            x=market["candle_time"],
            y=market["tick_volume"],
            name="Tick volume",
        ))
        volume_chart.update_layout(height=220, title="Tick volume broker (bukan volume global)")
        st.plotly_chart(volume_chart, width="stretch")

    columns = [
        column for column in (
            "candle_time", "open", "high", "low", "close",
            "tick_volume", "spread_points", "atr_14", "rsi_14", "adx_14",
        ) if column in market.columns
    ]
    st.subheader("Candle terbaru")
    table = market[columns].sort_values("candle_time", ascending=False).head(100).copy()
    table["candle_time"] = table["candle_time"].map(format_utc)
    st.dataframe(table, width="stretch", hide_index=True)


@st.fragment(run_every="2s")
def show_live_market(symbol: str) -> None:
    st.subheader(f"Live market · {symbol}")
    try:
        quote = read_live_quote(symbol)
    except (RuntimeError, ValueError) as error:
        logger.warning("Live market quote unavailable for %s: %s", symbol, type(error).__name__)
        st.error(
            f"Live quote tidak tersedia ({type(error).__name__}). "
            "Pastikan terminal MT5 aktif dan simbol broker benar."
        )
        return

    now = datetime.now(timezone.utc)
    age = (now - quote["quote_time"]).total_seconds()
    stale = age > 5 or age < -5
    if stale:
        st.warning(f"Tick terakhir stale atau waktunya tidak valid ({age:.1f} detik).")
    else:
        st.success(f"Tick diterima · {format_utc(quote['quote_time'])}")

    values = st.columns(4)
    values[0].metric("Bid", f"{quote['bid']:,.5f}" if quote["bid"] is not None else "—")
    values[1].metric("Ask", f"{quote['ask']:,.5f}" if quote["ask"] is not None else "—")
    values[2].metric("Last", f"{quote['last']:,.5f}" if quote["last"] is not None else "—")
    values[3].metric("Spread", f"{quote['spread']:,.5f}" if quote["spread"] is not None else "—")

    history_key = f"live_market_ticks_{symbol}"
    history = st.session_state.setdefault(history_key, [])
    history.append({"time": quote["quote_time"], "price": quote["price"]})
    del history[:-300]
    chart = go.Figure(go.Scatter(
        x=[item["time"] for item in history],
        y=[item["price"] for item in history],
        mode="lines",
        name="Live price",
        line={"color": "#22c55e", "width": 2},
    ))
    chart.update_layout(
        height=300,
        title="Pergerakan harga live (tick MT5)",
        xaxis_title="Waktu (UTC)",
        yaxis_title="Harga",
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
    )
    st.plotly_chart(chart, width="stretch")
    st.caption("Read-only. Data tick tidak disimpan ke PostgreSQL dan tidak ada instruksi order yang dikirim.")


def show_models(instrument: str, timeframe: str) -> None:
    st.header("Model dan prediksi")
    st.warning("Metrik historis bukan jaminan hasil mendatang; model belum disetujui untuk trading.")
    try:
        models = repository.get_models(instrument)
        predictions = repository.get_predictions(instrument, timeframe)
    except Exception as error:
        show_db_error(error)
        return

    if not models:
        st.info("Belum ada model terdaftar untuk instrumen ini.")
    else:
        for model in models:
            with st.expander(
                f"{model['model_name']} · {model['model_version']} · {model['status']}",
                expanded=True,
            ):
                cols = st.columns(3)
                cols[0].write(f"Jenis: {model['model_type']}")
                cols[1].write(f"Feature set: {model['feature_set_version']}")
                cols[2].write(f"Periode training: {format_utc(model['training_start'])} – {format_utc(model['training_end'])}")
                metrics = model.get("validation_metrics")
                if isinstance(metrics, str):
                    metrics = json.loads(metrics)
                if metrics:
                    st.json(metrics)

    if predictions.empty:
        st.info("Belum ada prediksi tersimpan untuk timeframe ini.")
    else:
        st.subheader("Prediksi terbaru")
        display = predictions.head(100).copy()
        display["candle_time"] = display["candle_time"].map(format_utc)
        st.dataframe(display, width="stretch", hide_index=True)
        probability_columns = [
            column for column in (
                "probability_buy", "probability_sell", "probability_no_trade",
            ) if column in predictions.columns and predictions[column].notna().any()
        ]
        if probability_columns:
            chart_data = predictions.sort_values("candle_time").tail(250)
            st.line_chart(chart_data.set_index("candle_time")[probability_columns])


def metric_value(metrics: dict, key: str, default=0):
    value = metrics.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def show_backtests() -> None:
    st.header("Backtest")
    st.warning("Backtest bersifat riset, menggunakan asumsi historis, dan bukan rekomendasi trading.")
    reports = repository.list_backtest_reports()
    if not reports:
        st.info("Belum ada laporan Phase 4 pada artifacts/phase4-report*.json.")
        return

    selected = st.selectbox("Laporan", reports, format_func=lambda path: path.name)
    try:
        report = repository.load_backtest_report(selected)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        st.error(f"Laporan tidak dapat dibaca ({type(error).__name__}).")
        return

    st.caption(
        f"{report.get('instrument', 'Instrumen tidak diketahui')} / "
        f"{report.get('timeframe', 'Timeframe tidak diketahui')} · "
        f"test {report.get('test_range', ['—', '—'])[0]} – "
        f"{report.get('test_range', ['—', '—'])[-1]}"
    )
    assumption = report.get("assumptions", {})
    if assumption:
        with st.expander("Asumsi simulasi", expanded=False):
            st.json(assumption)

    strategies = [
        ("Model", report.get("model_backtest", {})),
        ("Rule baseline", report.get("rule_baseline_backtest", {})),
    ]
    columns = st.columns(len(strategies))
    for column, (name, result) in zip(columns, strategies):
        metrics = result.get("metrics", {})
        column.subheader(name)
        column.metric("Net P/L", f"{metric_value(metrics, 'net_pnl'):,.2f}")
        column.metric("Profit factor", f"{metric_value(metrics, 'profit_factor'):.3f}")
        column.metric("Win rate", f"{metric_value(metrics, 'win_rate'):.1f}%")
        column.metric("Max drawdown", f"{metric_value(metrics, 'max_drawdown_pct'):.2f}%")
        column.caption(
            f"Transaksi: {metrics.get('trade_count', 0)} · "
            f"Expectancy: {metric_value(metrics, 'expectancy'):.2f} · "
            f"Biaya: {metric_value(metrics, 'total_cost'):.2f}"
        )

    selected_strategy = st.selectbox(
        "Rincian strategi",
        [name for name, result in strategies if result.get("trades")],
    ) if any(result.get("trades") for _, result in strategies) else None
    if selected_strategy:
        result = dict(strategies)[selected_strategy]
        trades = pd.DataFrame(result.get("trades", []))
        if not trades.empty:
            trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
            trades = trades.sort_values("entry_time")
            initial_equity = metric_value(
                report.get("assumptions", {}),
                "initial_equity",
                10000,
            )
            trades["equity"] = initial_equity + trades["net_pnl"].cumsum()
            st.subheader("Kurva ekuitas simulasi")
            st.line_chart(trades.set_index("entry_time")["equity"])
            st.subheader("Transaksi")
            display = trades.copy()
            display["entry_time"] = display["entry_time"].map(format_utc)
            if "exit_time" in display:
                display["exit_time"] = display["exit_time"].map(format_utc)
            st.dataframe(display, width="stretch", hide_index=True)


def show_risk_demo(instrument: str) -> None:
    st.header("Risk dan MT5 demo")
    try:
        snapshots = repository.get_latest_snapshots(limit=20)
        checks = repository.get_latest_risk_checks(instrument)
        positions = repository.get_open_positions(instrument)
        orders = repository.get_orders(instrument)
        events = repository.get_system_events(limit=100)
    except Exception as error:
        show_db_error(error)
        return

    try:
        kill_active = PersistentKillSwitch().is_active()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        logger.exception("Unable to read kill-switch state")
        st.error(f"Status kill switch tidak dapat dibaca ({type(error).__name__}).")
        kill_active = None

    if kill_active:
        st.error("KILL SWITCH AKTIF — periksa runbook sebelum tindakan operasional.")
    elif kill_active is False:
        st.success("Kill switch tidak aktif.")
    else:
        st.warning("Status kill switch tidak diketahui.")
    st.info(
        f"Mode: {settings.execution_mode} · "
        f"Live execution: {'ON' if settings.live_execution_enabled else 'OFF'}. "
        "Dashboard ini tidak memiliki kontrol transaksi."
    )

    if snapshots:
        snapshot = snapshots[0]
        cols = st.columns(4)
        cols[0].metric("Server terakhir", snapshot.get("broker_server") or "—")
        cols[1].metric("Equity", snapshot.get("equity") or "—")
        cols[2].metric("Free margin", snapshot.get("free_margin") or "—")
        cols[3].metric("Snapshot UTC", format_utc(snapshot.get("captured_at")))
    else:
        st.info("Belum ada snapshot akun demo.")

    reconciliation_events = [
        event for event in events
        if event["event_type"] == "DEMO_RECONCILIATION"
    ]
    if reconciliation_events:
        event = reconciliation_events[0]
        payload = event.get("payload") or {}
        if isinstance(payload, str):
            payload = json.loads(payload)
        st.write(
            f"Rekonsiliasi terakhir: {format_utc(event['event_time'])} · "
            f"{'konsisten' if payload.get('consistent') else 'perlu pemeriksaan'}"
        )
        if payload.get("position_reasons") or payload.get("order_reasons"):
            st.warning({"positions": payload.get("position_reasons"), "orders": payload.get("order_reasons")})
    else:
        st.warning("Belum ada event rekonsiliasi demo yang tercatat.")

    cols = st.columns(2)
    cols[0].subheader("Posisi lokal OPEN")
    cols[0].dataframe(pd.DataFrame(positions), width="stretch", hide_index=True)
    cols[1].subheader("Order tercatat")
    cols[1].dataframe(pd.DataFrame(orders), width="stretch", hide_index=True)

    st.subheader("Risk checks terbaru")
    if checks:
        frame = pd.DataFrame(checks)
        frame["checked_at"] = frame["checked_at"].map(format_utc)
        st.dataframe(frame, width="stretch", hide_index=True)
    else:
        st.info("Belum ada risk check yang tersimpan di database.")


def show_audit() -> None:
    st.header("Audit dan sistem")
    limit = st.select_slider("Jumlah event", options=[20, 50, 100, 250, 500], value=100)
    try:
        system_events = repository.get_system_events(limit)
        risk_events = repository.get_risk_events(limit)
        snapshots = repository.get_latest_snapshots(limit=min(limit, 100))
    except Exception as error:
        show_db_error(error)
        return

    if system_events:
        frame = pd.DataFrame(system_events)
        frame["event_time"] = frame["event_time"].map(format_utc)
        st.subheader("System events")
        st.dataframe(frame, width="stretch", hide_index=True)
    else:
        st.info("Belum ada system event.")
    if risk_events:
        frame = pd.DataFrame(risk_events)
        frame["event_time"] = frame["event_time"].map(format_utc)
        st.subheader("Risk events")
        st.dataframe(frame, width="stretch", hide_index=True)
    else:
        st.info("Belum ada risk event.")
    if snapshots:
        frame = pd.DataFrame(snapshots)
        frame["captured_at"] = frame["captured_at"].map(format_utc)
        st.subheader("Account snapshots")
        st.dataframe(frame, width="stretch", hide_index=True)


def show_training_guide() -> None:
    st.header("Panduan training data dan model")
    st.warning(
        "Panduan ini menjalankan training lewat PowerShell. Dashboard hanya menampilkan data "
        "dan tidak menjalankan job training atau trading."
    )

    st.subheader("1. Siapkan lingkungan")
    st.markdown(
        "Jalankan perintah dari root proyek. Pastikan PostgreSQL hidup, `.env` menunjuk "
        "ke database yang benar, dan terminal MT5 terbuka. Ganti `XAUUSD` pada argumen "
        "`--symbol` jika broker memakai nama lain seperti `XAUUSD.a` atau `GOLD`."
    )
    st.code(
        "python -m src.data.collector --symbol XAUUSD --instrument XAUUSD "
        "--timeframe M15 --bars 5000\n"
        "python -m src.data.collector --symbol XAUUSD --instrument XAUUSD "
        "--timeframe H1 --bars 2000\n"
        "python -m src.data.collector --symbol XAUUSD --instrument XAUUSD "
        "--timeframe H4 --bars 1000\n"
        "python -m src.data.collector --symbol XAUUSD --instrument XAUUSD "
        "--timeframe D1 --bars 500",
        language="powershell",
    )
    st.caption(
        "Collector mengecualikan candle yang sedang terbentuk. Jumlah tersebut adalah "
        "saran awal, bukan jaminan data cukup; tambah histori dan cakupan kondisi pasar "
        "jika broker menyediakannya."
    )

    st.subheader("2. Periksa dan hitung fitur")
    st.markdown(
        "Jalankan pemeriksaan dahulu tanpa `--store`. Pastikan setiap timeframe memiliki "
        "data dan perhatikan gap. Setelah itu simpan fitur berversi ke PostgreSQL."
    )
    st.code(
        "python -m src.features.pipeline --instrument XAUUSD "
        "--base-timeframe M15 --timeframes D1 H4 H1 M15 "
        "--report artifacts/phase2-quality.json\n\n"
        "python -m src.features.pipeline --instrument XAUUSD "
        "--base-timeframe M15 --timeframes D1 H4 H1 M15 --store "
        "--report artifacts/phase2-quality.json",
        language="powershell",
    )
    st.caption(
        "Versi fitur default: `v1-basic-multitf`. Menjalankan perintah kedua berulang "
        "kali memperbarui baris fitur yang sama (upsert)."
    )

    st.subheader("3. Latih baseline dan simpan laporan")
    st.markdown(
        "Triple-barrier default memakai target 2x ATR, stop 1x ATR, dan horizon 16 candle. "
        "Data dibagi secara kronologis train/validation/test dengan purge/embargo 16 bar."
    )
    st.code(
        "python -m src.models.phase3 --instrument XAUUSD --timeframe M15 "
        "--feature-set-version v1-basic-multitf --time-horizon 16 "
        "--model-version phase3-v2 --report artifacts/phase3-report-v2.json",
        language="powershell",
    )
    st.markdown(
        "Jika ingin mencatat model di registry dan menyimpan prediksi test ke PostgreSQL, "
        "tambahkan `--store`:"
    )
    st.code(
        "python -m src.models.phase3 --instrument XAUUSD --timeframe M15 "
        "--feature-set-version v1-basic-multitf --time-horizon 16 "
        "--model-version phase3-v2 --store "
        "--report artifacts/phase3-report-v2.json",
        language="powershell",
    )

    st.subheader("4. Evaluasi pada test set")
    st.markdown(
        "Lihat metrik validation/test pada halaman Model. Jalankan backtest menggunakan "
        "file model yang baru dibuat dan periksa halaman Backtest:"
    )
    st.code(
        "python -m src.backtest.phase4 --instrument XAUUSD --timeframe M15 "
        "--model artifacts/XAUUSD_M15_phase3-v2.joblib "
        "--report artifacts/phase4-report.json",
        language="powershell",
    )

    with st.expander("Catatan penting untuk interpretasi"):
        st.markdown(
            "- Jangan tuning parameter menggunakan test set; gunakan validation set.\n"
            "- Sampel kecil atau kelas label yang tidak seimbang membuat metrik tidak stabil.\n"
            "- Model baseline saat ini menggunakan fitur timeframe yang dipilih; data timeframe "
            "lain disimpan/aligned, tetapi belum otomatis menjadi input classifier.\n"
            "- Backtest memerlukan asumsi spread, slippage, komisi, swap, dan kontrak yang "
            "sesuai broker; nilai default hanyalah asumsi simulasi.\n"
            "- Tick volume XAUUSD/forex adalah volume dari broker, bukan volume global.\n"
            "- Hasil training/backtest bukan rekomendasi trading. Live execution tetap OFF."
        )


def main() -> None:
    st.title("MAQTIS")
    st.caption("Dashboard monitoring lokal · read-only · semua waktu UTC")

    try:
        if not repository.check_database():
            st.error("Koneksi PostgreSQL tidak memberikan respons yang valid.")
            return
        instruments = repository.get_instruments()
    except Exception as error:
        show_db_error(error)
        return

    if not instruments:
        st.warning("Tabel instrumen kosong. Jalankan schema.sql sebelum menggunakan dashboard.")
        return

    sidebar = st.sidebar
    sidebar.title("Navigasi")
    page = sidebar.radio(
        "Halaman",
        [
            "Ringkasan", "Data pasar", "Model", "Backtest",
            "Risk & demo", "Audit", "Panduan training",
        ],
    )
    instrument_codes = [item["code"] for item in instruments]
    default_instrument = "XAUUSD" if "XAUUSD" in instrument_codes else instrument_codes[0]
    instrument = sidebar.selectbox(
        "Instrumen",
        instrument_codes,
        index=instrument_codes.index(default_instrument),
    )
    timeframes = repository.get_timeframes(instrument)
    timeframe = sidebar.selectbox(
        "Timeframe",
        timeframes or ["M15"],
        index=(timeframes.index("M15") if "M15" in timeframes else 0),
    )
    sidebar.caption(f"Data diperbarui saat halaman dimuat · {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}")
    if sidebar.button("Refresh"):
        st.rerun()

    if page == "Ringkasan":
        show_summary(instrument, timeframe)
    elif page == "Data pasar":
        show_market_data(instrument, timeframe)
    elif page == "Model":
        show_models(instrument, timeframe)
    elif page == "Backtest":
        show_backtests()
    elif page == "Risk & demo":
        show_risk_demo(instrument)
    elif page == "Panduan training":
        show_training_guide()
    else:
        show_audit()

    st.divider()
    st.caption("Riset/simulasi saja. Tidak ada fungsi submit, modify, close, atau cancel order.")


if __name__ == "__main__":
    main()
