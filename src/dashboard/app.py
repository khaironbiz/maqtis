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
from src.dashboard import training_runner
from src.execution.guard import PersistentKillSwitch
from src.features.pipeline import compute_quality_report
from src.notifications import telegram as telegram_notifier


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

    model_metrics = selected.get("model_metrics") or {}
    rule_metrics = selected.get("rule_metrics") or {}
    strategy_cards = [
        ("Model", model_metrics, "model_backtest"),
        ("Rule baseline", rule_metrics, "rule_baseline_backtest"),
    ]
    columns = st.columns(len(strategy_cards))
    for column, (name, metrics, section_key) in zip(columns, strategy_cards):
        avg_all, avg_win, avg_loss = _holding_bar_stats(metrics, section_key)
        column.subheader(name)
        column.metric("Net P/L", f"{metric_value(metrics, 'net_pnl'):,.2f}")
        column.metric("Profit factor", f"{metric_value(metrics, 'profit_factor'):.3f}")
        column.metric("Win rate", f"{metric_value(metrics, 'win_rate'):.1f}%")
        column.metric("Max drawdown", f"{metric_value(metrics, 'max_drawdown_pct'):.2f}%")
        column.metric(
            "Rata-rata holding bar (Profit / Loss)",
            f"{avg_win:.1f} / {avg_loss:.1f} bar",
            delta=f"Semua: {avg_all:.1f} bar",
            delta_color="off",
        )
        column.caption(
            f"Transaksi: {metrics.get('trade_count', 0)} · "
            f"Expectancy: {metric_value(metrics, 'expectancy'):.2f} · "
            f"Biaya: {metric_value(metrics, 'total_cost'):.2f}"
        )

    if report_load_error is not None:
        st.warning(f"File detail transaksi tidak tersedia ({report_load_error}). Ringkasan metrik di atas tetap ditampilkan dari database.")
        return

    if full_report:
        strategies = [
            ("Model", full_report.get("model_backtest", {})),
            ("Rule baseline", full_report.get("rule_baseline_backtest", {})),
        ]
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
                initial_equity = metric_value(assumption, "initial_equity", 10000)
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


def _render_training_status() -> None:
    status = training_runner.read_training_status()
    if not status:
        st.caption("Belum ada job training yang dijalankan dari dashboard.")
        return

    job_status = status.get("status", "unknown")
    cfg = status.get("config") or {}
    label = f"{cfg.get('instrument', '?')} ({cfg.get('timeframe', '?')}) · {cfg.get('model_version', '?')}"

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
        "Auto-Optimize (Walk-Forward & Champion–Challenger)",
        "Training Manual",
    ])

    with tab_auto:
        st.markdown(
            "Menguji kandidat **LightGBM & XGBoost**, pilihan **Rasio Risk-Reward (TP:SL)** (`1.5:1`, `2:1`, `3:1`, `4:1`, `5:1`), "
            "dan threshold (`0.45–0.60`) menggunakan **3-fold expanding walk-forward** pada 80% data awal, "
            "lalu membandingkan pemenangnya (**Challenger**) melawan **Champion** terbaik di database pada 20% Test Set."
        )
        with st.form("auto_optimize_form"):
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
            auto_rr = st.multiselect(
                "Rasio Risk-Reward (TP:SL ATR) yang diuji",
                list(training_runner.VALID_RR_RATIOS),
                default=["1.5:1", "2:1", "3:1", "4:1"],
                key="auto_rr",
            )
            auto_refresh_feat = st.checkbox(
                "Hitung ulang fitur sebelum optimasi (disarankan jika ganti timeframe)",
                value=True,
                key="auto_refresh_feat",
            )
            auto_submit = st.form_submit_button(
                "Mulai Auto-Optimize" if not running else "Proses sedang berjalan…",
                type="primary",
                disabled=running,
            )

        if auto_submit:
            try:
                training_runner.start_auto_optimize_job(
                    instrument=auto_inst,
                    timeframe=auto_tf,
                    time_horizon=int(auto_horizon),
                    rr_ratios=auto_rr,
                    use_multitf=auto_multitf,
                    refresh_features=auto_refresh_feat,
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
                st.caption(
                    f"Hasil Walk-Forward terbaru untuk {opt_summary.get('instrument')} / "
                    f"{opt_summary.get('timeframe')} ({format_utc(opt_summary.get('evaluated_at'))})"
                )
                st.dataframe(pd.DataFrame(cands), width="stretch", hide_index=True)

    with tab_manual:
        with st.form("training_runner_form"):
            st.subheader("Jalankan training")
            c1, c2, c3, c4 = st.columns(4)
            selected_instrument = c1.selectbox(
                "Instrumen",
                instrument_codes,
                index=(instrument_codes.index(default_instrument) if default_instrument in instrument_codes else 0),
            )
            tf_options = list(training_runner.VALID_TIMEFRAMES)
            selected_timeframe = c2.selectbox(
                "Timeframe",
                tf_options,
                index=(tf_options.index(default_timeframe) if default_timeframe in tf_options else tf_options.index("M15")),
            )
            model_type = c3.selectbox(
                "Algoritma model",
                list(training_runner.VALID_MODEL_TYPES),
                index=0,
            )
            model_version = c4.text_input("Versi model", value="phase3-lgbm-v1")

            m1, m2, m3, m4 = st.columns(4)
            feature_set_version = m1.text_input("Versi fitur", value="v1-basic-multitf")
            time_horizon = m2.number_input("Time horizon (candle)", min_value=1, max_value=500, value=24, step=1)
            target_atr_multiple = m3.number_input(
                "Target TP (× ATR)", min_value=0.5, max_value=10.0, value=2.0, step=0.5
            )
            stop_atr_multiple = m4.number_input(
                "Stop SL (× ATR)", min_value=0.5, max_value=5.0, value=1.0, step=0.5
            )

            r1, r2 = st.columns(2)
            confidence_threshold = r1.number_input(
                "Confidence threshold (0 = auto)",
                min_value=0.0,
                max_value=0.95,
                value=0.0,
                step=0.05,
                help="0.00 = otomatis memilih threshold terbaik di validation set; atau isi manual mis. 0.55.",
            )
            use_multitf = r2.checkbox("Fitur multi-TF (D1/H4/H1)", value=True)

            s1, s2, s3 = st.columns(3)
            run_features = s1.checkbox("1. Hitung & simpan fitur", value=True)
            run_training = s2.checkbox("2. Latih & simpan model", value=True)
            run_backtest = s3.checkbox("3. Jalankan backtest", value=True)

            submitted = st.form_submit_button(
                "Mulai Training" if not running else "Training sedang berjalan…",
                type="primary",
                disabled=running,
            )

        if submitted:
            try:
                config = training_runner.TrainingConfig(
                    instrument=selected_instrument,
                    timeframe=selected_timeframe,
                    feature_set_version=feature_set_version,
                    model_version=model_version,
                    model_type=model_type,
                    use_multitf=use_multitf,
                    confidence_threshold=float(confidence_threshold),
                    target_atr_multiple=float(target_atr_multiple),
                    stop_atr_multiple=float(stop_atr_multiple),
                    time_horizon=int(time_horizon),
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
        show_backtests(instrument, timeframe)
    elif page == "Risk & demo":
        show_risk_demo(instrument)
    elif page == "Panduan training":
        show_training_guide(instrument_codes, instrument, timeframe)
    else:
        show_audit()

    st.divider()
    st.caption("Riset/simulasi saja. Tidak ada fungsi submit, modify, close, atau cancel order.")


if __name__ == "__main__":
    main()
