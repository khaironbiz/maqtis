import json
import logging
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import settings
from src.dashboard.formatting import (
    build_trades_excel,
    candle_freshness,
    summarize_drawdowns,
    summarize_trades_by_direction,
)
from src.dashboard.live_feed import read_live_quote
import importlib
from src.dashboard import auto_trade_runner
from src.dashboard import download_runner
from src.dashboard import repository
from src.dashboard import training_runner
from src.execution.auto_trader import (
    AutoTradeConfig,
    AutoTradeSwitch,
    IdempotencyStore,
)
from src.execution.guard import PersistentKillSwitch
from src.features.pipeline import compute_quality_report
from src.notifications import telegram as telegram_notifier

if not hasattr(telegram_notifier, "build_multitimeframe_features"):
    importlib.reload(telegram_notifier)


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


def format_utc(value, *, include_suffix: bool = True) -> str:
    if value is None or pd.isna(value):
        return "—"
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.strftime("%Y-%m-%d %H:%M:%S UTC" if include_suffix else "%Y-%m-%d %H:%M:%S")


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

    auto_trade_on = AutoTradeSwitch().is_enabled()

    top = st.columns(5)
    top[0].metric("PostgreSQL", "Terhubung" if database_ok else "Tidak terhubung")
    top[1].metric("Mode", settings.execution_mode)
    top[2].metric("Auto-Trade Demo", "ON (DEMO)" if auto_trade_on else "OFF")
    top[3].metric("Live execution", "OFF" if not settings.live_execution_enabled else "AKTIF")
    top[4].metric(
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


def _render_download_status() -> None:
    status = download_runner.read_download_status()
    if not status:
        st.caption("Belum ada proses unduh histori yang dijalankan dari dashboard.")
        return

    job_status = status.get("status", "unknown")
    cfg = status.get("config") or {}
    tfs = ", ".join(cfg.get("timeframes") or [])
    label = f"{cfg.get('instrument', '?')} ({cfg.get('symbol', '?')}) · {tfs} · {cfg.get('years', '?')} tahun"

    if job_status == "running":
        st.info(
            f"Mengunduh histori **{label}** — tahap saat ini: **{status.get('current_stage') or '…'}**"
        )
    elif job_status == "completed":
        st.success(f"Unduh histori selesai untuk **{label}** (selesai: {format_utc(status.get('finished_at'))}).")
    elif job_status == "failed":
        st.error(f"Unduh histori gagal untuk **{label}**: {status.get('error') or 'Lihat log untuk detail.'}")
    else:
        st.warning(f"Status terakhir untuk **{label}**: {job_status}. {status.get('error') or ''}")

    stage_icons = {"pending": "⏳", "running": "🔄", "done": "✅", "failed": "❌"}
    stages = status.get("stages") or []
    if stages:
        cols = st.columns(len(stages))
        for col, stage in zip(cols, stages):
            icon = stage_icons.get(stage.get("status"), "•")
            col.metric(stage.get("label", stage.get("key", "")), f"{icon} {str(stage.get('status', '')).upper()}")

    log_text = download_runner.read_download_log()
    if log_text:
        with st.expander("Log proses unduh histori", expanded=(job_status in ("running", "failed"))):
            st.code(log_text, language="text")


def show_instruments_and_download(default_instrument: str) -> None:
    st.header("Daftar Instrumen & Timeframe")
    st.caption("Jumlah bar candle tersimpan di PostgreSQL untuk setiap instrumen dan timeframe.")

    try:
        rows = repository.get_instrument_timeframe_counts()
    except Exception as error:
        show_db_error(error)
        return

    if not rows:
        st.info("Belum ada instrumen terdaftar di database.")
        return

    table = pd.DataFrame([
        {
            "No": row["no"],
            "Instrument": row["instrument"],
            "TF D1": row["D1"],
            "TF H4": row["H4"],
            "TF H1": row["H1"],
            "TF M30": row["M30"],
            "TF M15": row["M15"],
        }
        for row in rows
    ])
    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "No": st.column_config.NumberColumn("No", format="%d", width="small"),
            "Instrument": st.column_config.TextColumn("Instrument"),
            "TF D1": st.column_config.NumberColumn("TF D1", format="%d"),
            "TF H4": st.column_config.NumberColumn("TF H4", format="%d"),
            "TF H1": st.column_config.NumberColumn("TF H1", format="%d"),
            "TF M30": st.column_config.NumberColumn("TF M30", format="%d"),
            "TF M15": st.column_config.NumberColumn("TF M15", format="%d"),
        },
    )

    st.divider()
    st.subheader("Unduh Data Histori Timeframe (MT5)")
    st.caption(
        "Pilih instrumen, rentang tahun kebelakang (5, 10, 15, atau 20 tahun), dan timeframe yang ingin diunduh dari MT5 ke PostgreSQL. "
        "Download bersifat idempotent (upsert)."
    )

    instrument_codes = [row["instrument"] for row in rows]
    broker_map = {row["instrument"]: row["broker_symbol"] for row in rows}
    running = download_runner.is_download_running()

    c1, c2, c3 = st.columns([1.4, 1.6, 1.4])
    selected_instrument = c1.selectbox(
        "Instrument",
        instrument_codes,
        index=(instrument_codes.index(default_instrument) if default_instrument in instrument_codes else 0),
        key="dl_instrument",
    )
    broker_symbol = c2.text_input(
        "Simbol broker MT5",
        value=broker_map.get(selected_instrument, selected_instrument),
        key=f"dl_broker_symbol_{selected_instrument}",
        help="Sesuaikan dengan nama simbol persis di terminal MT5 (mis. XAUUSD, XAUUSD.a, NAS100).",
    )
    selected_years = c3.selectbox(
        "Rentang histori",
        list(download_runner.VALID_DOWNLOAD_YEARS),
        index=0,
        format_func=lambda y: f"{y} tahun kebelakang",
        key="dl_years",
    )

    selected_tfs = st.multiselect(
        "Timeframe yang diunduh",
        list(download_runner.DISPLAY_TIMEFRAMES),
        default=list(download_runner.DISPLAY_TIMEFRAMES),
        key="dl_timeframes",
    )

    if st.button(
        f"Unduh Histori ({selected_years} Tahun)" if not running else "Proses unduh sedang berjalan…",
        type="primary",
        disabled=running,
    ):
        try:
            cfg = download_runner.DownloadConfig(
                instrument=selected_instrument,
                symbol=broker_symbol,
                timeframes=tuple(selected_tfs),
                years=int(selected_years),
            )
            download_runner.start_download_job(cfg)
            st.rerun()
        except (ValueError, RuntimeError) as error:
            st.error(str(error))

    try:
        preview_cmd = download_runner.build_cli_preview(
            download_runner.DownloadConfig(
                instrument=selected_instrument,
                symbol=broker_symbol or selected_instrument,
                timeframes=tuple(selected_tfs or download_runner.DISPLAY_TIMEFRAMES),
                years=int(selected_years),
            )
        )
        with st.expander("Perintah CLI (PowerShell Windows — jika dashboard berjalan di Docker Linux)", expanded=False):
            st.code(preview_cmd, language="powershell")
    except ValueError:
        pass

    st.subheader("Status proses unduh")
    if download_runner.is_download_running():
        @st.fragment(run_every=3)
        def _live_download_status() -> None:
            _render_download_status()
            if not download_runner.is_download_running():
                st.rerun()

        _live_download_status()
    else:
        _render_download_status()
        if st.button("Refresh jumlah bar & status", key="dl_refresh_btn"):
            st.rerun()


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

    st.divider()
    st.subheader("Notifikasi Signal Telegram")
    configured = telegram_notifier.is_telegram_configured()
    if configured:
        st.success("Konfigurasi Telegram (`TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID`) aktif dari `.env`.")
    else:
        st.info(
            "Tambahkan `TELEGRAM_BOT_TOKEN` dan `TELEGRAM_CHAT_ID` ke file `.env` "
            "(lalu `docker compose up -d app`) untuk mengaktifkan pengiriman ke Telegram."
        )

    artifacts = telegram_notifier.list_model_artifacts(instrument, timeframe)
    if not artifacts:
        st.caption(f"Belum ada file model `.joblib` untuk {instrument} ({timeframe}).")
        return

    c_mod, c_flat, c_force = st.columns([2.5, 1.0, 1.0])
    chosen_model = c_mod.selectbox(
        "Model untuk signal terbaru",
        artifacts,
        format_func=lambda p: p.name,
        key=f"tg_model_{instrument}_{timeframe}",
    )
    send_flat = c_flat.checkbox("Kirim juga jika FLAT", value=False, key="tg_send_flat")
    force_send = c_force.checkbox("Abaikan anti-duplikat", value=False, key="tg_force_send")

    b1, b2, b3 = st.columns(3)
    if b1.button("Preview Signal Terbaru", use_container_width=True):
        try:
            sig = telegram_notifier.evaluate_latest_signal(
                instrument=instrument,
                timeframe=timeframe,
                model_path=chosen_model,
            )
            st.session_state["tg_last_preview"] = sig
        except Exception as error:
            st.error(f"Gagal mengevaluasi signal: {error}")

    if b2.button("Kirim Signal ke Telegram", type="primary", disabled=not configured, use_container_width=True):
        try:
            res = telegram_notifier.send_latest_signal(
                instrument=instrument,
                timeframe=timeframe,
                model_path=chosen_model,
                send_flat=send_flat,
                force=force_send,
            )
            st.session_state["tg_last_preview"] = res.get("signal")
            if res.get("sent"):
                st.success(f"{res['reason']} (message_id: {res.get('telegram_message_id')})")
            else:
                st.warning(res.get("reason", "Signal tidak dikirim."))
        except Exception as error:
            st.error(f"Gagal mengirim ke Telegram: {error}")

    if b3.button("Test Koneksi Telegram", disabled=not configured, use_container_width=True):
        try:
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            res = telegram_notifier.send_telegram_message(
                f"✅ <b>MAQTIS Telegram Terhubung</b>\n🕒 {now}\nNotifikasi signal siap digunakan."
            )
            st.success(f"Pesan test terkirim! (message_id: {(res.get('result') or {}).get('message_id')})")
        except Exception as error:
            st.error(f"Test Telegram gagal: {error}")

    preview = st.session_state.get("tg_last_preview")
    if preview and preview.get("instrument") == instrument and preview.get("timeframe") == timeframe:
        p_cols = st.columns(4)
        p_cols[0].metric("Arah Signal", preview.get("direction", "—"))
        p_cols[1].metric("Ref Entry", f"{preview.get('entry_price', 0):,.5f}" if instrument not in ("XAUUSD",) else f"{preview.get('entry_price', 0):,.2f}")
        p_cols[2].metric("Stop Loss", "—" if preview.get("stop_loss") is None else f"{preview['stop_loss']:,.2f}" if instrument == "XAUUSD" else f"{preview['stop_loss']:,.5f}")
        p_cols[3].metric("Take Profit", "—" if preview.get("take_profit") is None else f"{preview['take_profit']:,.2f}" if instrument == "XAUUSD" else f"{preview['take_profit']:,.5f}")
        st.caption(f"Candle terakhir: {preview.get('candle_time')} · Model: `{preview.get('model_file')}`")


def metric_value(metrics: dict, key: str, default=0):
    value = metrics.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def show_backtests(instrument: str, timeframe: str) -> None:
    st.header(f"Backtest · {instrument} ({timeframe})")
    st.warning("Backtest bersifat riset, menggunakan asumsi historis, dan bukan rekomendasi trading.")

    show_all_tf = st.checkbox(f"Tampilkan semua timeframe untuk {instrument}", value=False)
    try:
        records = repository.get_backtest_reports(
            instrument,
            None if show_all_tf else timeframe,
        )
    except Exception as error:
        show_db_error(error)
        return

    if not records:
        st.info(
            f"Belum ada laporan backtest tersimpan di database untuk {instrument}"
            + ("" if show_all_tf else f" / {timeframe}")
            + ". Jalankan training + backtest melalui menu Panduan training."
        )
        return

    st.subheader("Riwayat laporan backtest")

    valid_ids = [rec["report_id"] for rec in records]
    selected_id = st.session_state.get("selected_backtest_report_id")
    if selected_id not in valid_ids:
        selected_id = valid_ids[0]
        st.session_state["selected_backtest_report_id"] = selected_id

    col_widths = [0.6, 2.0, 0.9, 0.6, 0.8, 0.7, 0.7, 0.9, 0.9, 0.8, 1.0, 1.6, 0.9]
    headers = [
        "TF", "Model", "Algoritma", "MTF", "RR", "Thr", "Trade",
        "Win %", "PF", "DD %", "Net P/L", "Dibuat (UTC)", "Aksi",
    ]
    header_cols = st.columns(col_widths)
    for col, title in zip(header_cols, headers):
        col.markdown(f"**{title}**")

    for rec in records:
        m = rec.get("model_metrics") or {}
        a = rec.get("assumptions") or {}
        tp_m = float(a.get("target_atr_multiple", 2.0) or 2.0)
        sl_m = float(a.get("stop_atr_multiple", 1.0) or 1.0)
        rid = rec["report_id"]
        is_selected = (rid == selected_id)
        row_cols = st.columns(col_widths, vertical_alignment="center")
        row_cols[0].write(str(rec.get("timeframe") or "—"))
        row_cols[1].write(str(rec.get("model_version") or "—"))
        row_cols[2].write(str(rec.get("model_type") or "logistic"))
        row_cols[3].write("Ya" if rec.get("use_multitf") else "Tidak")
        row_cols[4].write(f"{tp_m:g}:{sl_m:g}")
        row_cols[5].write(f"{float(rec.get('confidence_threshold') or 0):.2f}")
        row_cols[6].write(f"{int(m.get('trade_count', 0))}")
        row_cols[7].write(f"{metric_value(m, 'win_rate'):.2f}")
        row_cols[8].write(f"{metric_value(m, 'profit_factor'):.3f}")
        row_cols[9].write(f"{metric_value(m, 'max_drawdown_pct'):.2f}")
        row_cols[10].write(f"{metric_value(m, 'net_pnl'):,.2f}")
        row_cols[11].caption(format_utc(rec.get("created_at")))
        if row_cols[12].button(
            "Dipilih" if is_selected else "Detail",
            key=f"bt_detail_{rid}",
            type="primary" if is_selected else "secondary",
            use_container_width=True,
        ):
            st.session_state["selected_backtest_report_id"] = rid
            st.rerun()

    selected = next((rec for rec in records if rec["report_id"] == selected_id), records[0])
    st.divider()
    st.caption(
        f"{selected.get('instrument')} / {selected.get('timeframe')} · "
        f"model `{selected.get('model_version') or '—'}` ({selected.get('model_type')}) · "
        f"periode test {format_utc(selected.get('test_start'))} – {format_utc(selected.get('test_end'))} · "
        f"file `{selected.get('report_path')}`"
    )

    assumption = selected.get("assumptions") or {}
    if assumption:
        with st.expander("Asumsi simulasi", expanded=False):
            st.json(assumption)

    # Load trade-level details on demand from physical JSON file in artifacts/
    report_path = selected.get("report_path")
    full_report = None
    report_load_error = None
    if report_path:
        try:
            full_report = repository.load_backtest_report(report_path)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            report_load_error = error

    def _holding_bar_stats(metrics: dict, section_key: str) -> tuple[float, float, float]:
        if "avg_holding_bars_win" in metrics and "avg_holding_bars_loss" in metrics:
            return (
                metric_value(metrics, "avg_holding_bars"),
                metric_value(metrics, "avg_holding_bars_win"),
                metric_value(metrics, "avg_holding_bars_loss"),
            )
        if full_report:
            trades_list = (full_report.get(section_key) or {}).get("trades") or []
            if trades_list:
                tf_df = pd.DataFrame(trades_list)
                if "holding_bars" in tf_df.columns and "net_pnl" in tf_df.columns:
                    bars = tf_df["holding_bars"].astype(float)
                    pnl = tf_df["net_pnl"].astype(float)
                    win_b = bars[pnl > 0]
                    loss_b = bars[pnl < 0]
                    return (
                        float(bars.mean()) if len(bars) else 0.0,
                        float(win_b.mean()) if len(win_b) else 0.0,
                        float(loss_b.mean()) if len(loss_b) else 0.0,
                    )
        return (0.0, 0.0, 0.0)

    st.subheader("Perbandingan strategi")
    report_strategy_mode = str(
        assumption.get("strategy_mode")
        or (full_report.get("strategy_mode") if full_report else None)
        or "trend"
    ).strip().lower()
    if report_strategy_mode == "ranging":
        adx_cap = assumption.get("ranging_adx_max") or (full_report.get("ranging_adx_max") if full_report else 25.0)
        st.caption(
            f"Mode strategi: **Sideway / Ranging (Hybrid · ADX ≤ {float(adx_cap):.1f})** · "
            "Sinyal ML hanya aktif saat pasar sideway dan dibandingkan terhadap Rule baseline mean-reversion."
        )
    model_metrics = selected.get("model_metrics") or {}
    rule_metrics = selected.get("rule_metrics") or {}
    baseline_label = "Rule baseline (Mean-Rev)" if report_strategy_mode == "ranging" else "Rule baseline"
    strategy_rows = [
        ("Model", model_metrics, "model_backtest"),
        (baseline_label, rule_metrics, "rule_baseline_backtest"),
    ]
    strategy_trades_map = {
        name: ((full_report.get(section_key) or {}).get("trades") or [])
        if full_report
        else []
        for name, _, section_key in strategy_rows
    }
    available_strategies = [name for name, trades_list in strategy_trades_map.items() if trades_list]
    strategy_state_key = f"selected_backtest_strategy_{selected_id}"
    selected_strategy = st.session_state.get(strategy_state_key)
    if selected_strategy not in available_strategies:
        selected_strategy = available_strategies[0] if available_strategies else None
        st.session_state[strategy_state_key] = selected_strategy

    strat_widths = [1.3, 1.0, 0.9, 0.9, 0.9, 1.6, 0.9, 0.9, 0.9, 1.0]
    strat_headers = [
        "Strategi", "Net P/L", "Profit factor", "Win rate", "Max DD",
        "Avg Hold (W / L / All)", "Transaksi", "Expectancy", "Biaya", "Aksi",
    ]
    strat_header_cols = st.columns(strat_widths)
    for col, title in zip(strat_header_cols, strat_headers):
        col.markdown(f"**{title}**")

    for name, metrics, section_key in strategy_rows:
        avg_all, avg_win, avg_loss = _holding_bar_stats(metrics, section_key)
        has_trades = bool(strategy_trades_map.get(name))
        is_strat_selected = (name == selected_strategy) and has_trades
        row_cols = st.columns(strat_widths, vertical_alignment="center")
        row_cols[0].markdown(f"**{name}**")
        row_cols[1].write(f"{metric_value(metrics, 'net_pnl'):,.2f}")
        row_cols[2].write(f"{metric_value(metrics, 'profit_factor'):.3f}")
        row_cols[3].write(f"{metric_value(metrics, 'win_rate'):.1f}%")
        row_cols[4].write(f"{metric_value(metrics, 'max_drawdown_pct'):.2f}%")
        row_cols[5].write(f"{avg_win:.1f} / {avg_loss:.1f} / {avg_all:.1f} bar")
        row_cols[6].write(f"{int(metrics.get('trade_count', 0)):,}")
        row_cols[7].write(f"{metric_value(metrics, 'expectancy'):.2f}")
        row_cols[8].write(f"{metric_value(metrics, 'total_cost'):,.2f}")
        if row_cols[9].button(
            "Dipilih" if is_strat_selected else "Detail",
            key=f"bt_strat_detail_{selected_id}_{section_key}",
            type="primary" if is_strat_selected else "secondary",
            disabled=not has_trades,
            use_container_width=True,
        ):
            st.session_state[strategy_state_key] = name
            st.rerun()

    if report_load_error is not None:
        st.warning(f"File detail transaksi tidak tersedia ({report_load_error}). Ringkasan metrik di atas tetap ditampilkan dari database.")
        return

    if full_report and selected_strategy:
        trades_list = strategy_trades_map.get(selected_strategy) or []
        trades = pd.DataFrame(trades_list)
        if not trades.empty:
            trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
            trades = trades.sort_values("entry_time")
            initial_equity = metric_value(assumption, "initial_equity", 10000)
            trades["equity"] = initial_equity + trades["net_pnl"].cumsum()
            st.divider()
            st.subheader(f"Kurva ekuitas simulasi · {selected_strategy}")
            st.line_chart(trades.set_index("entry_time")["equity"])

            dd_summary = summarize_drawdowns(trades, initial_equity=initial_equity)
            st.markdown("**Resume Drawdown**")
            dd_cols = st.columns(5)
            dd_cols[0].metric("Max DD", f"{dd_summary['max_drawdown_pct']:.2f}%")
            dd_cols[1].metric("Episode drawdown", f"{dd_summary['episode_count']:,} kali")
            dd_cols[2].metric(
                "DD ≥ 1% / ≥ 2%",
                f"{dd_summary['dd_ge_1_pct_count']:,} / {dd_summary['dd_ge_2_pct_count']:,} kali",
            )
            dd_cols[3].metric("Max rugi beruntun", f"{dd_summary['max_consecutive_losses']:,} trx")
            max_dd_dur = dd_summary["max_dd_duration_trades"]
            dur_suffix = "" if dd_summary["max_dd_recovered"] else " (belum pulih)"
            dd_cols[4].metric("Durasi Max DD", f"{max_dd_dur:,} trx{dur_suffix}")

            max_ep = dd_summary.get("max_dd_episode")
            if max_ep:
                recovery_label = (
                    format_utc(max_ep["recovery_time"], include_suffix=False)
                    if max_ep.get("recovered")
                    else "Belum pulih"
                )
                st.caption(
                    f"Drawdown ≥ 50% dari Max DD terjadi **{dd_summary['near_max_dd_count']:,} kali** "
                    f"(DD ≥ 5%: {dd_summary['dd_ge_5_pct_count']:,} kali · "
                    f"Max profit beruntun: {dd_summary['max_consecutive_wins']:,} trx). "
                    f"Max DD terdalam: mulai {format_utc(max_ep['start_time'], include_suffix=False)} UTC → "
                    f"lembah {format_utc(max_ep['trough_time'], include_suffix=False)} UTC → "
                    f"pulih {recovery_label}."
                )
                top_episodes = sorted(
                    dd_summary["episodes"],
                    key=lambda ep: ep["max_dd_pct"],
                    reverse=True,
                )[:10]
                with st.expander(f"Daftar episode drawdown terbesar ({len(top_episodes)} dari {dd_summary['episode_count']})", expanded=False):
                    ep_rows = [
                        {
                            "Mulai (UTC)": format_utc(ep["start_time"], include_suffix=False),
                            "Lembah (UTC)": format_utc(ep["trough_time"], include_suffix=False),
                            "Pulih (UTC)": (
                                format_utc(ep["recovery_time"], include_suffix=False)
                                if ep["recovered"]
                                else "Belum pulih"
                            ),
                            "Max DD (%)": round(float(ep["max_dd_pct"]), 2),
                            "Durasi (trx)": int(ep["duration_trades"]),
                            "Status": "Pulih" if ep["recovered"] else "Aktif",
                        }
                        for ep in top_episodes
                    ]
                    st.dataframe(pd.DataFrame(ep_rows), width="stretch", hide_index=True)

            st.subheader(f"Transaksi · {selected_strategy}")
            report_instrument = str(selected.get("instrument") or instrument)
            point_size = metric_value(assumption, "point_size", 0.0) or None
            resume = summarize_trades_by_direction(
                trades,
                instrument=report_instrument,
                point_size=point_size,
            )
            buy_stats = resume["BUY"]
            sell_stats = resume["SELL"]

            st.markdown("**Resume Jumlah Transaksi**")
            cnt_col_buy, cnt_col_sell = st.columns(2)
            with cnt_col_buy.container(border=True):
                st.markdown("**BUY**")
                b_c1, b_c2, b_c3 = st.columns(3)
                b_c1.metric("TP", f"{buy_stats['tp_count']:,}")
                b_c2.metric("SL", f"{buy_stats['sl_count']:,}")
                b_c3.metric("Total", f"{buy_stats['total_count']:,}")
                if buy_stats["time_count"] > 0:
                    st.caption(f"Exit TIME: {buy_stats['time_count']:,}")
            with cnt_col_sell.container(border=True):
                st.markdown("**SELL**")
                s_c1, s_c2, s_c3 = st.columns(3)
                s_c1.metric("TP", f"{sell_stats['tp_count']:,}")
                s_c2.metric("SL", f"{sell_stats['sl_count']:,}")
                s_c3.metric("Total", f"{sell_stats['total_count']:,}")
                if sell_stats["time_count"] > 0:
                    st.caption(f"Exit TIME: {sell_stats['time_count']:,}")

            st.markdown("**Resume PIPS**")
            pip_col_buy, pip_col_sell = st.columns(2)
            with pip_col_buy.container(border=True):
                st.markdown("**BUY**")
                bp1, bp2 = st.columns(2)
                bp1.metric("TP (PIPS)", f"{buy_stats['tp_pips']:+,.1f}")
                bp2.metric("SL (PIPS)", f"{buy_stats['sl_pips']:+,.1f}")
            with pip_col_sell.container(border=True):
                st.markdown("**SELL**")
                sp1, sp2 = st.columns(2)
                sp1.metric("TP (PIPS)", f"{sell_stats['tp_pips']:+,.1f}")
                sp2.metric("SL (PIPS)", f"{sell_stats['sl_pips']:+,.1f}")
            st.caption(
                f"Konversi PIPS ({report_instrument}): 1 pip = {resume['pip_size']:g} pergerakan harga."
            )

            display = trades.copy()
            display["entry_time"] = display["entry_time"].map(lambda v: format_utc(v, include_suffix=False))
            rename_cols = {"entry_time": "entry_time (UTC)"}
            if "exit_time" in display:
                display["exit_time"] = display["exit_time"].map(lambda v: format_utc(v, include_suffix=False))
                rename_cols["exit_time"] = "exit_time (UTC)"
            display = display.rename(columns=rename_cols)

            report_tf = str(selected.get("timeframe") or timeframe)
            report_model = str(selected.get("model_version") or "model")
            safe_strategy = selected_strategy.lower().replace(" ", "_")
            excel_bytes = build_trades_excel(
                display,
                resume,
                instrument=report_instrument,
                timeframe=report_tf,
                model_version=report_model,
                strategy_name=selected_strategy,
            )
            excel_filename = f"transaksi_{report_instrument}_{report_tf}_{safe_strategy}.xlsx"
            st.download_button(
                label="📥 Export Excel (.xlsx)",
                data=excel_bytes,
                file_name=excel_filename,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"export_excel_{selected_id}_{safe_strategy}",
            )
            st.markdown(
                "<style>"
                "[data-testid='stElementToolbar'] button[aria-label*='CSV'],"
                "[data-testid='stElementToolbar'] button[title*='CSV'] { display: none !important; }"
                "</style>",
                unsafe_allow_html=True,
            )
            st.dataframe(display, width="stretch", hide_index=True)


def _render_auto_trade_panel(instrument: str, timeframe: str, kill_active: bool | None) -> None:
    st.subheader("Auto-Open Position MT5 (Demo)")
    st.caption(
        "Default OFF. Jika switch ON, aplikasi memantau signal model secara berkala dan "
        "mengirim order ke akun MT5 Demo menggunakan `mt5.order_send` setelah lolos validasi "
        "Demo-only, Kill Switch, Idempotency, Risk Gate, Lot, SL/TP, dan Spread."
    )

    switch = AutoTradeSwitch()
    switch_state = switch.read()
    is_enabled = bool(switch_state.get("enabled", False))
    saved_cfg = AutoTradeConfig.from_dict(switch_state.get("config"))
    runner_alive = auto_trade_runner.is_runner_active()

    # Kill switch quick controls
    ks_cols = st.columns([2, 1, 1])
    if kill_active:
        ks_cols[0].error("KILL SWITCH AKTIF — Semua auto-trade diblokir.")
        if ks_cols[2].button("Lepas Kill Switch", key="at_release_ks", use_container_width=True):
            PersistentKillSwitch().release("dashboard_operator")
            st.rerun()
    else:
        ks_cols[0].success("Kill switch tidak aktif (aman untuk Demo).")
        if ks_cols[1].button(
            "Aktifkan Kill Switch (Darurat)",
            key="at_activate_ks",
            type="secondary",
            use_container_width=True,
        ):
            PersistentKillSwitch().activate("Diaktifkan dari dashboard")
            auto_trade_runner.stop_auto_trade_runner(updated_by="kill_switch")
            st.rerun()

    artifacts = telegram_notifier.list_model_artifacts(instrument, timeframe)
    if not artifacts:
        artifacts = telegram_notifier.list_model_artifacts(instrument)
    artifact_paths = [str(p) for p in artifacts]
    default_model_idx = 0
    if saved_cfg.model_path in artifact_paths:
        default_model_idx = artifact_paths.index(saved_cfg.model_path)

    default_broker_symbol = saved_cfg.broker_symbol if saved_cfg.instrument == instrument else instrument

    c1, c2, c3 = st.columns(3)
    broker_symbol = c1.text_input(
        "Simbol broker MT5",
        value=default_broker_symbol,
        disabled=is_enabled,
        key="at_broker_symbol",
    )
    selected_model = c2.selectbox(
        "Model signal (.joblib)",
        options=artifact_paths or [""],
        index=default_model_idx if artifact_paths else 0,
        format_func=lambda p: p.split("\\")[-1].split("/")[-1] if p else "Belum ada model",
        disabled=is_enabled or not artifact_paths,
        key="at_model_path",
    )
    lot_mode = c3.selectbox(
        "Mode ukuran lot",
        options=["fixed", "risk_pct"],
        index=0 if saved_cfg.lot_mode == "fixed" else 1,
        format_func=lambda m: "Fixed Lot" if m == "fixed" else "Risk % dari Equity",
        disabled=is_enabled,
        key="at_lot_mode",
    )

    c4, c5, c6, c7 = st.columns(4)
    if lot_mode == "fixed":
        fixed_lot = c4.number_input(
            "Fixed lot",
            min_value=0.01,
            max_value=10.0,
            value=float(saved_cfg.fixed_lot),
            step=0.01,
            format="%.2f",
            disabled=is_enabled,
            key="at_fixed_lot",
        )
        risk_fraction = float(saved_cfg.risk_fraction)
    else:
        risk_pct = c4.number_input(
            "Risk per trade (%)",
            min_value=0.1,
            max_value=2.0,
            value=round(float(saved_cfg.risk_fraction) * 100.0, 2),
            step=0.1,
            format="%.2f",
            disabled=is_enabled,
            key="at_risk_pct",
        )
        risk_fraction = risk_pct / 100.0
        fixed_lot = float(saved_cfg.fixed_lot)

    max_positions = int(
        c5.number_input(
            "Maks. posisi terbuka",
            min_value=1,
            max_value=10,
            value=int(saved_cfg.max_positions),
            step=1,
            disabled=is_enabled,
            key="at_max_positions",
        )
    )
    max_spread_points = float(
        c6.number_input(
            "Maks. spread (points)",
            min_value=1.0,
            max_value=500.0,
            value=float(saved_cfg.max_spread_points),
            step=5.0,
            disabled=is_enabled,
            key="at_max_spread",
        )
    )
    poll_interval = int(
        c7.number_input(
            "Interval cek (detik)",
            min_value=5,
            max_value=300,
            value=int(saved_cfg.poll_interval_seconds),
            step=5,
            disabled=is_enabled,
            key="at_poll_interval",
        )
    )

    opt1, opt2 = st.columns(2)
    opt1.checkbox(
        "Wajib akun Demo MT5 (demo_only — terkunci aktif)",
        value=True,
        disabled=True,
        key="at_demo_only",
    )
    dry_run = opt2.checkbox(
        "Mode Dry-Run (validasi penuh tanpa kirim order ke MT5)",
        value=bool(saved_cfg.dry_run),
        disabled=is_enabled,
        key="at_dry_run",
    )

    current_cfg = AutoTradeConfig(
        instrument=instrument,
        broker_symbol=broker_symbol.strip() or instrument,
        timeframe=timeframe,
        model_path=selected_model,
        lot_mode=lot_mode,
        fixed_lot=float(fixed_lot),
        risk_fraction=float(risk_fraction),
        max_positions=max_positions,
        max_spread_points=max_spread_points,
        poll_interval_seconds=poll_interval,
        demo_only=True,
        dry_run=dry_run,
    )

    # Master ON/OFF Toggle Switch (Default OFF)
    sw_col, btn_col = st.columns([2, 1])
    toggled_on = sw_col.toggle(
        "Auto-Open Position MT5 (Demo) — ON / OFF",
        value=is_enabled,
        disabled=bool(kill_active),
        key="at_master_switch",
        help="Default OFF. Nyalakan untuk memulai pemantauan signal dan eksekusi otomatis ke MT5 Demo.",
    )

    if toggled_on != is_enabled:
        if toggled_on:
            try:
                auto_trade_runner.start_auto_trade_runner(current_cfg)
                st.success("Auto-Trade MT5 (Demo) diaktifkan.")
                st.rerun()
            except Exception as error:
                st.error(f"Gagal mengaktifkan Auto-Trade: {error}")
        else:
            auto_trade_runner.stop_auto_trade_runner(updated_by="dashboard_toggle")
            st.info("Auto-Trade MT5 (Demo) dimatikan (OFF).")
            st.rerun()

    if btn_col.button(
        "Evaluasi & Eksekusi Sekali",
        disabled=not is_enabled or bool(kill_active),
        use_container_width=True,
        key="at_manual_once",
    ):
        try:
            outcome = auto_trade_runner.run_single_cycle(current_cfg)
            res = outcome["result"]
            if res.get("executed"):
                st.success(res.get("reason", "Order berhasil dieksekusi."))
            else:
                st.warning(res.get("reason", f"Tidak dieksekusi ({res.get('status')})."))
        except Exception as error:
            st.error(f"Gagal menjalankan siklus auto-trade: {error}")

    if is_enabled:
        mode_label = "DRY-RUN (Simulasi)" if current_cfg.dry_run else "DEMO MT5 (order_send aktif)"
        st.warning(
            f"Auto-Trade sedang **ON** · Mode: **{mode_label}** · "
            f"Worker: **{'RUNNING' if runner_alive else 'STANDBY'}** · "
            f"Diperbarui: {format_utc(switch_state.get('updated_at'))}"
        )
    else:
        st.info("Auto-Trade sedang **OFF** (default). Tidak ada order yang dikirim ke MT5.")

    runner_status = auto_trade_runner.read_runner_status()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Status Worker", runner_status.get("state", "IDLE"))
    m2.metric("Jumlah Siklus", int(runner_status.get("cycles", 0)))
    last_sig = runner_status.get("last_signal") or {}
    m3.metric("Signal Terakhir", last_sig.get("direction", "—"))
    last_res = runner_status.get("last_result") or {}
    m4.metric("Hasil Terakhir", last_res.get("status", "—"))

    if runner_status.get("last_error"):
        st.error(f"Error terakhir worker: {runner_status['last_error']}")

    recent_events = runner_status.get("recent_events") or []
    if recent_events:
        with st.expander("Riwayat evaluasi & eksekusi auto-trade terbaru", expanded=is_enabled):
            st.dataframe(pd.DataFrame(recent_events), width="stretch", hide_index=True)

    idem_entries = IdempotencyStore().list_recent(limit=20)
    if idem_entries:
        with st.expander("Riwayat order idempotency (mencegah order ganda)", expanded=False):
            st.dataframe(pd.DataFrame(idem_entries), width="stretch", hide_index=True)


def show_risk_demo(instrument: str, timeframe: str = "M15") -> None:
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

    _render_auto_trade_panel(instrument, timeframe, kill_active)
    st.divider()

    st.info(
        f"Mode: {settings.execution_mode} · "
        f"Live execution (.env): {'ON' if settings.live_execution_enabled else 'OFF'} · "
        f"Auto-Trade Demo: {'ON' if AutoTradeSwitch().is_enabled() else 'OFF'}."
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


def _render_training_status() -> None:
    status = training_runner.read_training_status()
    if not status:
        st.caption("Belum ada job training yang dijalankan dari dashboard.")
        return

    job_status = status.get("status", "unknown")
    cfg = status.get("config") or {}
    lookback = float(cfg.get("max_lookback_years") or 0.0)
    lookback_tag = (
        f" · {int(lookback) if lookback.is_integer() else lookback:g} thn"
        if lookback > 0
        else ""
    )
    label = f"{cfg.get('instrument', '?')} ({cfg.get('timeframe', '?')}{lookback_tag}) · {cfg.get('model_version', '?')}"

    if job_status == "running":
        st.info(f"Training sedang berjalan untuk **{label}** — tahap saat ini: **{status.get('current_stage') or '…'}**")
    elif job_status == "completed":
        st.success(f"Training selesai untuk **{label}** (selesai: {format_utc(status.get('finished_at'))}).")
    elif job_status == "failed":
        st.error(f"Training gagal untuk **{label}**: {status.get('error') or 'Lihat log untuk detail.'}")
    else:
        st.warning(f"Status terakhir untuk **{label}**: {job_status}. {status.get('error') or ''}")

    stage_icons = {"pending": "⏳", "running": "🔄", "done": "✅", "failed": "❌"}
    stages = status.get("stages") or []
    if stages:
        cols = st.columns(len(stages))
        for col, stage in zip(cols, stages):
            icon = stage_icons.get(stage.get("status"), "•")
            col.metric(stage.get("label", stage.get("key", "")), f"{icon} {str(stage.get('status', '')).upper()}")

    log_text = training_runner.read_training_log()
    if log_text:
        with st.expander("Log proses training", expanded=(job_status in ("running", "failed"))):
            st.code(log_text, language="text")


def show_training_guide(
    instrument_codes: list[str],
    default_instrument: str,
    default_timeframe: str,
) -> None:
    st.header("Training data & model")
    st.info(
        "Jalankan pipeline fitur, training model baseline, dan backtest langsung dari sini. "
        "Proses hanya untuk riset/simulasi — tidak ada fungsi submit, modify, close, atau cancel order."
    )

    running = training_runner.is_job_running()

    tab_auto, tab_manual = st.tabs([
        "Auto-Optimize",
        "Training Manual",
    ])

    with tab_auto:
        st.markdown(
            "Menguji kandidat **LightGBM & XGBoost**, pilihan **Rasio Risk-Reward (TP:SL)** (`1.5:1`, `2:1`, `3:1`, `4:1`, `5:1`), "
            "dan threshold (`0.45–0.60`) menggunakan **3-fold expanding walk-forward** pada 80% data awal, "
            "lalu membandingkan pemenangnya (**Challenger**) melawan **Champion** terbaik di database pada 20% Test Set."
        )
        with st.container(border=True):
            a1, a2, a3, a4 = st.columns(4)
            auto_inst = a1.selectbox(
                "Instrumen",
                instrument_codes,
                index=(instrument_codes.index(default_instrument) if default_instrument in instrument_codes else 0),
                key="auto_inst",
            )
            tf_options = list(training_runner.VALID_TIMEFRAMES)
            auto_tf = a2.selectbox(
                "Timeframe",
                tf_options,
                index=(tf_options.index(default_timeframe) if default_timeframe in tf_options else tf_options.index("H4")),
                key="auto_tf",
            )
            auto_horizon = a3.number_input(
                "Time horizon (candle)",
                min_value=1,
                max_value=500,
                value=24,
                step=1,
                key="auto_horizon",
                help="Disarankan 24–32 candle saat menguji rasio RR tinggi seperti 3:1 atau 4:1.",
            )
            auto_multitf = a4.checkbox("Fitur multi-TF (D1/H4/H1)", value=True, key="auto_multitf")
            ar1, ar2, ar3 = st.columns([1.4, 1.2, 0.9])
            auto_strategy_label = ar1.selectbox(
                "Mode strategi",
                ["Trend / Breakout", "Sideway / Ranging (Hybrid)"],
                index=0,
                key="auto_strategy_mode",
                help="Sideway / Ranging (Hybrid): aktifkan regime filter ADX + fitur mean-reversion (BB %B, Z-Score, Stochastic, Range Pos).",
            )
            auto_lookback_years = ar2.selectbox(
                "Rentang data training",
                list(training_runner.VALID_LOOKBACK_YEARS),
                index=1,
                format_func=lambda y: f"{y} tahun kebelakang" if y > 0 else "Semua histori (tanpa batas)",
                key="auto_lookback_years",
                help="Pilih rentang histori dari candle terbaru (3, 5, 7, atau 10 tahun kebelakang) untuk melatih model.",
            )
            auto_adx_max = 25.0
            if auto_strategy_label.startswith("Sideway"):
                auto_adx_max = ar3.number_input(
                    "Max ADX (ranging)",
                    min_value=5.0,
                    max_value=60.0,
                    value=25.0,
                    step=1.0,
                    key="auto_adx_max",
                    help="Batas maksimal ADX untuk regime Sideway / Ranging (default ADX ≤ 25).",
                )
            is_auto_ranging = auto_strategy_label.startswith("Sideway")
            is_auto_fx = bool(training_runner._backtest_engine.is_fx_pair(auto_inst))
            if is_auto_ranging:
                auto_rr_default = ["1:1", "1.2:1", "1.5:1", "2:1"]
            elif is_auto_fx:
                auto_rr_default = ["1.2:1", "1.5:1", "2:1", "2.5:1", "3:1"]
            else:
                auto_rr_default = ["1.5:1", "2:1", "3:1", "4:1"]
            auto_rr = st.multiselect(
                "Rasio Risk-Reward (TP:SL ATR) yang diuji",
                list(training_runner.VALID_RR_RATIOS),
                default=auto_rr_default,
                key=f"auto_rr_{'ranging' if is_auto_ranging else ('fx_trend' if is_auto_fx else 'trend')}",
                help="Untuk pair FX (mis. GBPUSD), default menguji rasio 1.2:1–3:1; untuk Sideway/Ranging disarankan 1:1–2:1.",
            )
            as1, as2, as3 = st.columns([1.4, 1.0, 1.0])
            auto_session_mode = as1.selectbox(
                "Filter sesi jam (UTC)",
                ["Otomatis (Trend: 07-19 · Ranging: 19-07 UTC)", "Aktif (kustom)", "Nonaktif (24 jam)"],
                index=0,
                key="auto_session_mode",
                help="Untuk M15 & M30: mode Trend otomatis 07:00–19:00 UTC (London–NY), mode Ranging otomatis 19:00–07:00 UTC (Asia/off-peak).",
            )
            auto_sess_start: int | None = None
            auto_sess_end: int | None = None
            if auto_session_mode.startswith("Aktif"):
                default_custom_start = 19 if is_auto_ranging else 7
                default_custom_end = 7 if is_auto_ranging else 19
                auto_sess_start = int(
                    as2.number_input(
                        "Jam mulai (UTC)",
                        min_value=0,
                        max_value=23,
                        value=default_custom_start,
                        step=1,
                        key=f"auto_sess_start_{'ranging' if is_auto_ranging else 'trend'}",
                    )
                )
                auto_sess_end = int(
                    as3.number_input(
                        "Jam selesai (UTC)",
                        min_value=0,
                        max_value=23,
                        value=default_custom_end,
                        step=1,
                        key=f"auto_sess_end_{'ranging' if is_auto_ranging else 'trend'}",
                    )
                )
            auto_refresh_feat = st.checkbox(
                "Hitung ulang fitur sebelum optimasi (disarankan jika ganti timeframe)",
                value=True,
                key="auto_refresh_feat",
            )
            auto_submit = st.button(
                "Mulai Auto-Optimize" if not running else "Proses sedang berjalan…",
                type="primary",
                disabled=running,
                key="auto_optimize_submit",
            )

        if auto_submit:
            try:
                if auto_session_mode.startswith("Nonaktif"):
                    eff_use_sess, eff_start, eff_end = False, None, None
                elif auto_session_mode.startswith("Aktif"):
                    eff_use_sess, eff_start, eff_end = True, int(auto_sess_start), int(auto_sess_end)
                else:
                    eff_use_sess, eff_start, eff_end = None, None, None
                auto_strategy_mode = "ranging" if auto_strategy_label.startswith("Sideway") else "trend"
                training_runner.start_auto_optimize_job(
                    instrument=auto_inst,
                    timeframe=auto_tf,
                    time_horizon=int(auto_horizon),
                    rr_ratios=auto_rr,
                    use_multitf=auto_multitf,
                    refresh_features=auto_refresh_feat,
                    strategy_mode=auto_strategy_mode,
                    ranging_adx_max=float(auto_adx_max),
                    session_start_hour=eff_start,
                    session_end_hour=eff_end,
                    use_session_filter=eff_use_sess,
                    max_lookback_years=float(auto_lookback_years),
                )
                st.rerun()
            except (ValueError, RuntimeError) as error:
                st.error(str(error))

        opt_summary = training_runner.read_auto_optimize_summary(default_instrument, default_timeframe)
        if opt_summary:
            promo = opt_summary.get("promotion") or {}
            decision = promo.get("decision", "UNKNOWN")
            if decision == "PROMOTED":
                st.success(f"**{decision}** ({opt_summary.get('model_version')}): {promo.get('reason', '')}")
            else:
                st.warning(f"**{decision}** ({opt_summary.get('model_version')}): {promo.get('reason', '')}")

            cands = opt_summary.get("candidates") or []
            if cands:
                opt_lb = opt_summary.get("max_lookback_years")
                opt_lb_text = (
                    f" · {int(opt_lb) if float(opt_lb).is_integer() else opt_lb} thn"
                    if opt_lb and float(opt_lb) > 0
                    else ""
                )
                st.caption(
                    f"Hasil Walk-Forward terbaru untuk {opt_summary.get('instrument')} / "
                    f"{opt_summary.get('timeframe')}{opt_lb_text} ({format_utc(opt_summary.get('evaluated_at'))})"
                )
                st.dataframe(pd.DataFrame(cands), width="stretch", hide_index=True)

    with tab_manual:
        with st.container(border=True):
            st.subheader("Jalankan training")
            c1, c2, c3, c4 = st.columns(4)
            selected_instrument = c1.selectbox(
                "Instrumen",
                instrument_codes,
                index=(instrument_codes.index(default_instrument) if default_instrument in instrument_codes else 0),
                key="manual_inst",
            )
            tf_options = list(training_runner.VALID_TIMEFRAMES)
            selected_timeframe = c2.selectbox(
                "Timeframe",
                tf_options,
                index=(tf_options.index(default_timeframe) if default_timeframe in tf_options else tf_options.index("M15")),
                key="manual_tf",
            )
            model_type = c3.selectbox(
                "Algoritma model",
                list(training_runner.VALID_MODEL_TYPES),
                index=0,
                key="manual_model_type",
            )
            model_version = c4.text_input(
                "Versi model (opsional)",
                value="",
                placeholder="Otomatis: xauusd-1-m15-lgbm-1-2612111554",
                key="manual_model_version",
                help="Kosongkan untuk penamaan otomatis: instrumen-trend(1/0)-tf-algo-periode(1/2/3)-YYMMDDHHMM.",
            )

            m1, m2, m3, m4 = st.columns(4)
            feature_set_version = m1.text_input("Versi fitur", value="v1-basic-multitf", key="manual_feature_set_version")
            time_horizon = m2.number_input(
                "Time horizon (candle)", min_value=1, max_value=500, value=24, step=1, key="manual_time_horizon"
            )
            target_atr_multiple = m3.number_input(
                "Target TP (× ATR)", min_value=0.5, max_value=10.0, value=2.0, step=0.5, key="manual_target_atr"
            )
            stop_atr_multiple = m4.number_input(
                "Stop SL (× ATR)", min_value=0.5, max_value=5.0, value=1.0, step=0.5, key="manual_stop_atr"
            )

            r1, r2, r3, r4 = st.columns([1.2, 1.2, 0.9, 1.0])
            confidence_threshold = r1.number_input(
                "Confidence threshold (0 = auto)",
                min_value=0.0,
                max_value=0.95,
                value=0.0,
                step=0.05,
                key="manual_confidence_threshold",
                help="0.00 = otomatis memilih threshold terbaik di validation set; atau isi manual mis. 0.55.",
            )
            manual_strategy_label = r2.selectbox(
                "Mode strategi",
                ["Trend / Breakout", "Sideway / Ranging (Hybrid)"],
                index=0,
                key="manual_strategy_mode",
            )
            use_multitf = r3.checkbox("Fitur multi-TF", value=True, key="manual_use_multitf")
            manual_adx_max = 25.0
            if manual_strategy_label.startswith("Sideway"):
                manual_adx_max = r4.number_input(
                    "Max ADX (ranging)",
                    min_value=5.0,
                    max_value=60.0,
                    value=25.0,
                    step=1.0,
                    key="manual_adx_max",
                )

            ms0, ms1, ms2, ms3 = st.columns([1.1, 1.4, 0.8, 0.8])
            manual_lookback_years = ms0.selectbox(
                "Rentang data training",
                list(training_runner.VALID_LOOKBACK_YEARS),
                index=1,
                format_func=lambda y: f"{y} tahun kebelakang" if y > 0 else "Semua histori (tanpa batas)",
                key="manual_lookback_years",
                help="Pilih rentang histori dari candle terbaru (3, 5, 7, atau 10 tahun kebelakang) untuk melatih model.",
            )
            manual_session_mode = ms1.selectbox(
                "Filter sesi jam (UTC)",
                ["Otomatis (Trend: 07-19 · Ranging: 19-07 UTC)", "Aktif (kustom)", "Nonaktif (24 jam)"],
                index=0,
                key="manual_session_mode",
                help="Untuk M15 & M30: mode Trend otomatis 07:00–19:00 UTC (London–NY), mode Ranging otomatis 19:00–07:00 UTC (Asia/off-peak).",
            )
            manual_sess_start: int | None = None
            manual_sess_end: int | None = None
            if manual_session_mode.startswith("Aktif"):
                manual_sess_start = int(
                    ms2.number_input(
                        "Jam mulai (UTC)",
                        min_value=0,
                        max_value=23,
                        value=7,
                        step=1,
                        key="manual_sess_start",
                    )
                )
                manual_sess_end = int(
                    ms3.number_input(
                        "Jam selesai (UTC)",
                        min_value=0,
                        max_value=23,
                        value=19,
                        step=1,
                        key="manual_sess_end",
                    )
                )

            s1, s2, s3 = st.columns(3)
            run_features = s1.checkbox("1. Hitung & simpan fitur", value=True, key="manual_run_features")
            run_training = s2.checkbox("2. Latih & simpan model", value=True, key="manual_run_training")
            run_backtest = s3.checkbox("3. Jalankan backtest", value=True, key="manual_run_backtest")

            submitted = st.button(
                "Mulai Training" if not running else "Training sedang berjalan…",
                type="primary",
                disabled=running,
                key="manual_training_submit",
            )

        if submitted:
            try:
                if manual_session_mode.startswith("Nonaktif"):
                    m_use_sess, m_start, m_end, m_sess_mode = False, None, None, "24h"
                elif manual_session_mode.startswith("Aktif"):
                    m_use_sess, m_start, m_end, m_sess_mode = True, int(manual_sess_start), int(manual_sess_end), "custom"
                else:
                    m_use_sess, m_start, m_end, m_sess_mode = None, None, None, "auto"
                manual_strategy_mode = "ranging" if manual_strategy_label.startswith("Sideway") else "trend"
                eff_model_version = model_version.strip() or training_runner.build_model_version(
                    instrument=selected_instrument,
                    strategy_mode=manual_strategy_mode,
                    timeframe=selected_timeframe,
                    model_type=model_type,
                    session_mode=m_sess_mode,
                )
                config = training_runner.TrainingConfig(
                    instrument=selected_instrument,
                    timeframe=selected_timeframe,
                    feature_set_version=feature_set_version,
                    model_version=eff_model_version,
                    model_type=model_type,
                    strategy_mode=manual_strategy_mode,
                    ranging_adx_max=float(manual_adx_max),
                    use_multitf=use_multitf,
                    confidence_threshold=float(confidence_threshold),
                    target_atr_multiple=float(target_atr_multiple),
                    stop_atr_multiple=float(stop_atr_multiple),
                    time_horizon=int(time_horizon),
                    session_start_hour=m_start,
                    session_end_hour=m_end,
                    use_session_filter=m_use_sess,
                    max_lookback_years=float(manual_lookback_years),
                    run_features=run_features,
                    run_training=run_training,
                    run_backtest=run_backtest,
                )
                training_runner.start_training_job(config)
                st.rerun()
            except (ValueError, RuntimeError) as error:
                st.error(str(error))

    st.subheader("Status proses training")
    if training_runner.is_job_running():
        @st.fragment(run_every=3)
        def _live_training_status() -> None:
            _render_training_status()
            if not training_runner.is_job_running():
                st.rerun()

        _live_training_status()
    else:
        _render_training_status()
        if st.button("Refresh status"):
            st.rerun()

    st.divider()
    st.subheader("Panduan CLI (PowerShell / Docker)")
    st.markdown("#### 1. Siapkan lingkungan")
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
            "Ringkasan", "Instrumen & Unduh", "Data pasar", "Model", "Backtest",
            "Risk & demo", "Audit", "Training",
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
    elif page == "Instrumen & Unduh":
        show_instruments_and_download(instrument)
    elif page == "Data pasar":
        show_market_data(instrument, timeframe)
    elif page == "Model":
        show_models(instrument, timeframe)
    elif page == "Backtest":
        show_backtests(instrument, timeframe)
    elif page == "Risk & demo":
        show_risk_demo(instrument, timeframe)
    elif page == "Training":
        show_training_guide(instrument_codes, instrument, timeframe)
    else:
        show_audit()

    st.divider()
    st.caption(
        "Auto-Trade MT5 (Demo) default OFF dan hanya aktif jika switch ON pada halaman Risk & demo."
    )


if __name__ == "__main__":
    main()
