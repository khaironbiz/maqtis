from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import threading
from typing import Any

from src.execution.auto_trader import (
    AutoTradeConfig,
    AutoTradeSwitch,
    IdempotencyStore,
    execute_signal_on_mt5,
)
from src.execution.guard import PersistentKillSwitch
from src.notifications import telegram as telegram_notifier

DEFAULT_RUNNER_STATUS_PATH = Path("artifacts/auto-trade-runner-status.json")

_RUNNER_LOCK = threading.Lock()
_RUNNER_THREAD: threading.Thread | None = None
_STOP_EVENT = threading.Event()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_runner_status(path: str | Path = DEFAULT_RUNNER_STATUS_PATH) -> dict[str, Any]:
    target = Path(path)
    default_status = {
        "state": "IDLE",
        "started_at": None,
        "last_checked_at": None,
        "cycles": 0,
        "last_signal": None,
        "last_result": None,
        "last_error": None,
        "recent_events": [],
    }
    if not target.exists():
        return default_status
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return default_status
        return {**default_status, **data}
    except (OSError, ValueError, json.JSONDecodeError):
        return default_status


def _write_runner_status(status: dict[str, Any], path: str | Path = DEFAULT_RUNNER_STATUS_PATH) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")


def is_runner_active() -> bool:
    with _RUNNER_LOCK:
        return _RUNNER_THREAD is not None and _RUNNER_THREAD.is_alive()


def run_single_cycle(
    config: AutoTradeConfig,
    *,
    switch: AutoTradeSwitch | None = None,
    kill_switch: PersistentKillSwitch | None = None,
    idempotency_store: IdempotencyStore | None = None,
    status_path: str | Path = DEFAULT_RUNNER_STATUS_PATH,
    mt5_client: Any = None,
    persist_db: bool = True,
) -> dict[str, Any]:
    sw = switch or AutoTradeSwitch()
    ks = kill_switch or PersistentKillSwitch()
    idem = idempotency_store or IdempotencyStore()

    if not config.model_path or not Path(config.model_path).is_file():
        raise ValueError(f"File model tidak ditemukan: {config.model_path!r}")

    if not hasattr(telegram_notifier, "build_multitimeframe_features"):
        importlib.reload(telegram_notifier)

    signal = telegram_notifier.evaluate_latest_signal(
        instrument=config.instrument,
        timeframe=config.timeframe,
        model_path=config.model_path,
        feature_set_version=config.feature_set_version,
    )
    result = execute_signal_on_mt5(
        signal=signal,
        config=config,
        switch=sw,
        kill_switch=ks,
        idempotency_store=idem,
        mt5_client=mt5_client,
        persist_db=persist_db,
    )

    status = read_runner_status(status_path)
    status["last_checked_at"] = _utc_now()
    status["cycles"] = int(status.get("cycles", 0)) + 1
    status["last_signal"] = signal
    status["last_result"] = result
    status["last_error"] = None
    events = list(status.get("recent_events") or [])
    events.insert(0, {
        "time": status["last_checked_at"],
        "instrument": config.instrument,
        "timeframe": config.timeframe,
        "direction": signal.get("direction"),
        "status": result.get("status"),
        "reason": result.get("reason"),
        "ticket": result.get("ticket"),
    })
    status["recent_events"] = events[:30]
    _write_runner_status(status, status_path)
    return {"signal": signal, "result": result}


def _poll_loop(
    config: AutoTradeConfig,
    switch_path: Path,
    kill_switch_path: Path,
    idempotency_path: Path,
    status_path: Path,
) -> None:
    sw = AutoTradeSwitch(switch_path)
    ks = PersistentKillSwitch(kill_switch_path)
    idem = IdempotencyStore(idempotency_path)
    interval = max(5, int(config.poll_interval_seconds))

    status = read_runner_status(status_path)
    status["state"] = "RUNNING"
    status["started_at"] = _utc_now()
    status["last_error"] = None
    _write_runner_status(status, status_path)

    try:
        while not _STOP_EVENT.is_set():
            if not sw.is_enabled():
                break
            if ks.is_active():
                cur = read_runner_status(status_path)
                cur["state"] = "STOPPED_KILL_SWITCH"
                cur["last_checked_at"] = _utc_now()
                cur["last_error"] = "Dihentikan otomatis karena Kill Switch aktif."
                _write_runner_status(cur, status_path)
                sw.set_enabled(False, config=config, updated_by="kill_switch_auto_stop")
                return

            try:
                run_single_cycle(
                    config,
                    switch=sw,
                    kill_switch=ks,
                    idempotency_store=idem,
                    status_path=status_path,
                )
            except Exception as exc:
                cur = read_runner_status(status_path)
                cur["last_checked_at"] = _utc_now()
                cur["last_error"] = f"{type(exc).__name__}: {exc}"
                events = list(cur.get("recent_events") or [])
                events.insert(0, {
                    "time": cur["last_checked_at"],
                    "instrument": config.instrument,
                    "timeframe": config.timeframe,
                    "direction": "ERROR",
                    "status": "ERROR",
                    "reason": cur["last_error"],
                    "ticket": None,
                })
                cur["recent_events"] = events[:30]
                _write_runner_status(cur, status_path)

            if _STOP_EVENT.wait(timeout=interval):
                break
    finally:
        cur = read_runner_status(status_path)
        if cur.get("state") == "RUNNING":
            cur["state"] = "STOPPED"
            _write_runner_status(cur, status_path)


def start_auto_trade_runner(
    config: AutoTradeConfig,
    *,
    switch_path: str | Path = AutoTradeSwitch().path,
    kill_switch_path: str | Path = PersistentKillSwitch().path,
    idempotency_path: str | Path = IdempotencyStore().path,
    status_path: str | Path = DEFAULT_RUNNER_STATUS_PATH,
) -> dict[str, Any]:
    global _RUNNER_THREAD
    if not config.model_path or not Path(config.model_path).is_file():
        raise ValueError("Pilih file model (.joblib) yang valid sebelum mengaktifkan auto-trade.")

    ks = PersistentKillSwitch(kill_switch_path)
    if ks.is_active():
        raise RuntimeError("Tidak dapat mengaktifkan auto-trade: Kill Switch sedang aktif.")

    sw = AutoTradeSwitch(switch_path)
    state = sw.set_enabled(True, config=config, updated_by="dashboard")

    with _RUNNER_LOCK:
        if _RUNNER_THREAD is not None and _RUNNER_THREAD.is_alive():
            return state
        _STOP_EVENT.clear()
        _RUNNER_THREAD = threading.Thread(
            target=_poll_loop,
            args=(
                config,
                Path(switch_path),
                Path(kill_switch_path),
                Path(idempotency_path),
                Path(status_path),
            ),
            name="maqtis-auto-trade-runner",
            daemon=True,
        )
        _RUNNER_THREAD.start()
    return state


def stop_auto_trade_runner(
    *,
    switch_path: str | Path = AutoTradeSwitch().path,
    status_path: str | Path = DEFAULT_RUNNER_STATUS_PATH,
    updated_by: str = "dashboard",
) -> dict[str, Any]:
    sw = AutoTradeSwitch(switch_path)
    state = sw.set_enabled(False, updated_by=updated_by)
    _STOP_EVENT.set()
    cur = read_runner_status(status_path)
    cur["state"] = "STOPPED"
    _write_runner_status(cur, status_path)
    return state
