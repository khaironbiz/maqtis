import json
import pytest

from src.notifications import telegram


def test_format_signal_message_includes_levels_for_buy():
    sig = {
        "instrument": "XAUUSD",
        "timeframe": "D1",
        "model_file": "XAUUSD_D1_auto-lightgbm.joblib",
        "model_type": "lightgbm",
        "confidence_threshold": 0.45,
        "target_atr_multiple": 2.0,
        "stop_atr_multiple": 1.0,
        "candle_time": "2026-12-10T00:00:00+00:00",
        "direction": "BUY",
        "entry_price": 3780.50,
        "atr_14": 25.0,
        "stop_loss": 3755.50,
        "take_profit": 3830.50,
        "probabilities": {"BUY": 0.62, "SELL": 0.18, "FLAT": 0.20},
    }
    msg = telegram.format_signal_message(sig)
    assert "BUY" in msg
    assert "XAUUSD (D1)" in msg
    assert "3,780.50" in msg
    assert "3,755.50" in msg
    assert "3,830.50" in msg
    assert "62.0%" in msg


def test_send_telegram_message_validates_credentials_and_posts(monkeypatch):
    with pytest.raises(ValueError):
        telegram.send_telegram_message("hello", bot_token="", chat_id="")

    captured = {}

    class DummyResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"ok": True, "result": {"message_id": 123}}).encode("utf-8")

    def fake_urlopen(req, timeout=10.0):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return DummyResp()

    monkeypatch.setattr(telegram.urllib_request, "urlopen", fake_urlopen)
    res = telegram.send_telegram_message("test msg", bot_token="TOKEN123", chat_id="99999")
    assert res["ok"] is True
    assert "TOKEN123" in captured["url"]
    assert captured["body"]["chat_id"] == "99999"
    assert captured["body"]["text"] == "test msg"


def test_send_latest_signal_respects_flat_and_duplicate_guard(tmp_path, monkeypatch):
    fake_signal = {
        "instrument": "XAUUSD",
        "timeframe": "D1",
        "model_file": "m.joblib",
        "model_type": "lightgbm",
        "confidence_threshold": 0.5,
        "target_atr_multiple": 2.0,
        "stop_atr_multiple": 1.0,
        "candle_time": "2026-12-10T00:00:00+00:00",
        "direction": "BUY",
        "entry_price": 3780.0,
        "atr_14": 20.0,
        "stop_loss": 3760.0,
        "take_profit": 3820.0,
        "probabilities": {"BUY": 0.6, "SELL": 0.2, "FLAT": 0.2},
    }
    monkeypatch.setattr(telegram, "evaluate_latest_signal", lambda **kw: fake_signal)
    sent_calls = []
    monkeypatch.setattr(
        telegram,
        "send_telegram_message",
        lambda msg, **kw: (sent_calls.append(msg), {"ok": True, "result": {"message_id": 7}})[1],
    )

    state_file = tmp_path / "sent.json"
    first = telegram.send_latest_signal(
        instrument="XAUUSD",
        timeframe="D1",
        model_path="artifacts/m.joblib",
        state_path=state_file,
    )
    assert first["sent"] is True
    assert len(sent_calls) == 1

    # Second call for same candle should be skipped by duplicate guard
    second = telegram.send_latest_signal(
        instrument="XAUUSD",
        timeframe="D1",
        model_path="artifacts/m.joblib",
        state_path=state_file,
    )
    assert second["sent"] is False
    assert len(sent_calls) == 1
