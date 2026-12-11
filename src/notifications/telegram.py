import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

import joblib
import pandas as pd

from src.backtest.engine import default_session_hours, is_in_session
from src.config import settings
from src.db import load_feature_frames
from src.features.indicators import add_basic_features
from src.features.pipeline import TIMEFRAME_SECONDS, build_multitimeframe_features
from src.models.training import apply_confidence_threshold, predict_probabilities


DEFAULT_SENT_STATE_PATH = Path("artifacts/telegram-last-sent.json")


def is_telegram_configured(
    bot_token: str | None = None,
    chat_id: str | None = None,
) -> bool:
    token = (bot_token if bot_token is not None else settings.telegram_bot_token) or ""
    cid = (chat_id if chat_id is not None else settings.telegram_chat_id) or ""
    return bool(token.strip() and cid.strip())


def send_telegram_message(
    text: str,
    *,
    bot_token: str | None = None,
    chat_id: str | None = None,
    parse_mode: str = "HTML",
    timeout: float = 10.0,
) -> dict:
    token = ((bot_token if bot_token is not None else settings.telegram_bot_token) or "").strip()
    cid = ((chat_id if chat_id is not None else settings.telegram_chat_id) or "").strip()
    if not token or not cid:
        raise ValueError(
            "TELEGRAM_BOT_TOKEN dan TELEGRAM_CHAT_ID belum diisi di file .env."
        )

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({
        "chat_id": cid,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }).encode("utf-8")

    req = urllib_request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Telegram API HTTP {exc.code}: {detail}") from exc
    except urllib_error.URLError as exc:
        raise RuntimeError(f"Gagal menghubungi Telegram API: {exc.reason}") from exc

    if not body.get("ok"):
        raise RuntimeError(f"Telegram API menolak pesan: {body}")
    return body


def list_model_artifacts(
    instrument: str | None = None,
    timeframe: str | None = None,
    directory: str | Path = "artifacts",
) -> list[Path]:
    root = Path(directory)
    if not root.is_dir():
        return []
    pattern = "*.joblib"
    if instrument and timeframe:
        pattern = f"{instrument.upper()}_{timeframe.upper()}_*.joblib"
    elif instrument:
        pattern = f"{instrument.upper()}_*.joblib"
    return sorted(
        (p for p in root.glob(pattern) if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def evaluate_latest_signal(
    *,
    instrument: str,
    timeframe: str,
    model_path: str | Path,
    feature_set_version: str = "v1-basic-multitf",
) -> dict:
    df = load_feature_frames(instrument, timeframe, feature_set_version)
    if df.empty:
        raise ValueError(f"Tidak ada data candle/fitur untuk {instrument} ({timeframe}).")
    if "atr_14" not in df.columns or "atr_pct" not in df.columns:
        df = add_basic_features(df)

    payload = joblib.load(model_path)
    model = payload["model"]
    features = payload["feature_columns"]
    missing = [col for col in features if col not in df.columns]
    if missing:
        needed_tfs: list[str] = []
        for col in missing:
            prefix = col.split("_", 1)[0].upper()
            if prefix in TIMEFRAME_SECONDS and prefix != timeframe.upper() and prefix not in needed_tfs:
                needed_tfs.append(prefix)

        if needed_tfs:
            aligned, _ = build_multitimeframe_features(
                instrument,
                timeframe,
                [timeframe, *needed_tfs],
            )
            if not aligned.empty:
                df = aligned
        else:
            df = add_basic_features(df)

        missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(
            f"Kolom fitur tidak ditemukan di database ({len(missing)} kolom, mis. {missing[0]}). "
            "Jalankan tahap hitung & simpan fitur terlebih dahulu."
        )

    valid = df.dropna(subset=features, how="all").sort_values("candle_time")
    if valid.empty:
        raise ValueError("Tidak ada baris fitur yang lengkap untuk diprediksi.")

    latest = valid.iloc[[-1]].copy()
    probs = predict_probabilities(model, latest, features)
    threshold = float(payload.get("confidence_threshold", 0.0) or 0.0)
    if threshold > 0:
        direction = str(apply_confidence_threshold(probs, threshold).iloc[0])
    else:
        direction = str(model.predict(latest[features])[0])

    row = latest.iloc[0]
    candle_ts = pd.Timestamp(row["candle_time"])
    if candle_ts.tzinfo is None:
        candle_ts = candle_ts.tz_localize("UTC")
    else:
        candle_ts = candle_ts.tz_convert("UTC")

    if "session_start_hour" in payload or "session_end_hour" in payload:
        session_start = payload.get("session_start_hour")
        session_end = payload.get("session_end_hour")
    else:
        session_start, session_end = default_session_hours(timeframe)

    session_filtered = False
    if direction in ("BUY", "SELL") and not is_in_session(candle_ts, session_start, session_end):
        direction = "FLAT"
        session_filtered = True

    entry = float(row["close"])
    atr = float(row["atr_14"]) if pd.notna(row.get("atr_14")) else 0.0
    target_m = float(payload.get("target_atr_multiple", 2.0) or 2.0)
    stop_m = float(payload.get("stop_atr_multiple", 1.0) or 1.0)

    stop_loss = None
    take_profit = None
    if atr > 0:
        if direction == "BUY":
            stop_loss = entry - stop_m * atr
            take_profit = entry + target_m * atr
        elif direction == "SELL":
            stop_loss = entry + stop_m * atr
            take_profit = entry - target_m * atr

    prob_dict = {
        str(col): float(probs[col].iloc[0])
        for col in probs.columns
    }

    return {
        "instrument": instrument.upper(),
        "timeframe": timeframe.upper(),
        "model_file": Path(model_path).name,
        "model_type": str(payload.get("model_type", "logistic")),
        "confidence_threshold": threshold,
        "target_atr_multiple": target_m,
        "stop_atr_multiple": stop_m,
        "session_start_hour": session_start,
        "session_end_hour": session_end,
        "session_filtered": session_filtered,
        "candle_time": candle_ts.isoformat(),
        "direction": direction,
        "entry_price": entry,
        "atr_14": atr,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "probabilities": prob_dict,
    }


def _price_fmt(instrument: str, value: float | None) -> str:
    if value is None:
        return "—"
    code = instrument.upper()
    if code == "XAUUSD" or code.endswith("JPY"):
        return f"{value:,.2f}" if code == "XAUUSD" else f"{value:,.3f}"
    if len(code) == 6 and code.isalpha():
        return f"{value:.5f}"
    return f"{value:,.2f}"


def format_signal_message(signal: dict) -> str:
    direction = str(signal.get("direction", "FLAT")).upper()
    icon = {"BUY": "🟢", "SELL": "🔴", "FLAT": "⚪"}.get(direction, "⚪")
    inst = str(signal.get("instrument", "?"))
    tf = str(signal.get("timeframe", "?"))
    probs = signal.get("probabilities") or {}
    p_buy = probs.get("BUY", 0.0) * 100
    p_sell = probs.get("SELL", 0.0) * 100
    p_flat = probs.get("FLAT", 0.0) * 100
    tp_m = float(signal.get("target_atr_multiple", 2.0))
    sl_m = float(signal.get("stop_atr_multiple", 1.0))

    lines = [
        f"{icon} <b>MAQTIS Signal: {direction} · {inst} ({tf})</b>",
        f"🕒 Candle (UTC): <code>{signal.get('candle_time')}</code>",
        f"💰 Ref Entry: <code>{_price_fmt(inst, signal.get('entry_price'))}</code>",
    ]
    if direction in ("BUY", "SELL"):
        lines.append(
            f"🛑 Stop Loss ({sl_m:g}× ATR): <code>{_price_fmt(inst, signal.get('stop_loss'))}</code>"
        )
        lines.append(
            f"🎯 Take Profit ({tp_m:g}× ATR): <code>{_price_fmt(inst, signal.get('take_profit'))}</code>"
        )
    lines.extend([
        f"📊 Probabilitas: BUY <b>{p_buy:.1f}%</b> | SELL <b>{p_sell:.1f}%</b> | FLAT <b>{p_flat:.1f}%</b>",
        f"🤖 Model: <code>{signal.get('model_file')}</code> ({signal.get('model_type')}, thr {float(signal.get('confidence_threshold', 0)):.2f})",
        "<i>Catatan: Riset/notifikasi saja — bukan eksekusi order otomatis.</i>",
    ])
    return "\n".join(lines)


def _read_sent_state(state_path: Path) -> dict:
    if not state_path.exists():
        return {}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_sent_state(state_path: Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def send_latest_signal(
    *,
    instrument: str,
    timeframe: str,
    model_path: str | Path,
    feature_set_version: str = "v1-basic-multitf",
    send_flat: bool = False,
    force: bool = False,
    bot_token: str | None = None,
    chat_id: str | None = None,
    state_path: Path = DEFAULT_SENT_STATE_PATH,
) -> dict:
    signal = evaluate_latest_signal(
        instrument=instrument,
        timeframe=timeframe,
        model_path=model_path,
        feature_set_version=feature_set_version,
    )
    direction = signal["direction"]
    if direction == "FLAT" and not send_flat:
        return {
            "sent": False,
            "reason": "Sinyal terbaru adalah FLAT (aktifkan opsi kirim FLAT jika tetap ingin mengirim).",
            "signal": signal,
        }

    key = f"{signal['instrument']}_{signal['timeframe']}_{signal['model_file']}"
    state = _read_sent_state(state_path)
    if not force and state.get(key) == signal["candle_time"]:
        return {
            "sent": False,
            "reason": f"Sinyal untuk candle {signal['candle_time']} sudah pernah dikirim sebelumnya.",
            "signal": signal,
        }

    message = format_signal_message(signal)
    api_response = send_telegram_message(message, bot_token=bot_token, chat_id=chat_id)
    state[key] = signal["candle_time"]
    _write_sent_state(state_path, state)
    return {
        "sent": True,
        "reason": "Berhasil dikirim ke Telegram.",
        "signal": signal,
        "telegram_message_id": (api_response.get("result") or {}).get("message_id"),
    }


def main():
    parser = argparse.ArgumentParser(description="MAQTIS Telegram Signal Notifier")
    parser.add_argument("--test", action="store_true", help="Kirim pesan uji koneksi ke Telegram")
    parser.add_argument("--instrument", default="XAUUSD")
    parser.add_argument("--timeframe", default="D1")
    parser.add_argument("--model", help="Path ke file model .joblib (default: terbaru untuk instrumen/TF)")
    parser.add_argument("--feature-set-version", default="v1-basic-multitf")
    parser.add_argument("--send-flat", action="store_true", help="Kirim juga jika sinyal FLAT")
    parser.add_argument("--force", action="store_true", help="Abaikan pengecekan duplikat candle")
    args = parser.parse_args()

    if args.test:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        res = send_telegram_message(
            f"✅ <b>MAQTIS Telegram Terhubung</b>\n🕒 {now}\nNotifikasi signal siap digunakan."
        )
        print(json.dumps({"ok": True, "message_id": (res.get("result") or {}).get("message_id")}, indent=2))
        return

    model_path = args.model
    if not model_path:
        models = list_model_artifacts(args.instrument, args.timeframe)
        if not models:
            raise SystemExit(f"Tidak ada file model .joblib untuk {args.instrument} ({args.timeframe}).")
        model_path = str(models[0])

    result = send_latest_signal(
        instrument=args.instrument,
        timeframe=args.timeframe,
        model_path=model_path,
        feature_set_version=args.feature_set_version,
        send_flat=args.send_flat,
        force=args.force,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
