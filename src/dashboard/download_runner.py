from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import threading


DISPLAY_TIMEFRAMES = ("D1", "H4", "H1", "M30", "M15")
VALID_DOWNLOAD_YEARS = (5, 10, 15, 20)
DEFAULT_CHUNK_DAYS = {
    "D1": 365,
    "H4": 180,
    "H1": 60,
    "M30": 30,
    "M15": 14,
}
INSTRUMENT_PATTERN = re.compile(r"^[A-Z0-9._-]{2,32}$")
SYMBOL_PATTERN = re.compile(r"^[A-Za-z0-9._#/+-]{1,64}$")

DEFAULT_STATE_PATH = Path("artifacts/download-job-status.json")
DEFAULT_LOG_PATH = Path("artifacts/download-job.log")

_DOWNLOAD_LOCK = threading.Lock()
_ACTIVE_DOWNLOAD_THREAD: threading.Thread | None = None


@dataclass(frozen=True)
class DownloadConfig:
    instrument: str
    symbol: str
    timeframes: tuple[str, ...] = DISPLAY_TIMEFRAMES
    years: int = 5
    chunk_days: int | None = None


def validate_download_config(config: DownloadConfig) -> DownloadConfig:
    instrument = config.instrument.strip().upper()
    symbol = config.symbol.strip()
    years = int(config.years)

    if not INSTRUMENT_PATTERN.match(instrument):
        raise ValueError(f"Instrumen tidak valid: {config.instrument!r}")
    if not SYMBOL_PATTERN.match(symbol):
        raise ValueError(f"Simbol broker MT5 tidak valid: {config.symbol!r}")
    if years not in VALID_DOWNLOAD_YEARS:
        raise ValueError(
            f"Rentang tahun tidak didukung: {years}. Pilih salah satu dari {VALID_DOWNLOAD_YEARS}."
        )

    cleaned_tfs: list[str] = []
    for tf in config.timeframes:
        normalized = str(tf).strip().upper()
        if normalized not in DISPLAY_TIMEFRAMES:
            raise ValueError(f"Timeframe tidak didukung: {tf!r}")
        if normalized not in cleaned_tfs:
            cleaned_tfs.append(normalized)
    if not cleaned_tfs:
        raise ValueError("Pilih minimal satu timeframe untuk diunduh.")

    chunk_days = config.chunk_days
    if chunk_days is not None:
        chunk_days = int(chunk_days)
        if not (1 <= chunk_days <= 365):
            raise ValueError("Chunk days harus berada di antara 1 dan 365.")

    return DownloadConfig(
        instrument=instrument,
        symbol=symbol,
        timeframes=tuple(cleaned_tfs),
        years=years,
        chunk_days=chunk_days,
    )


def build_download_commands(
    config: DownloadConfig,
    python_executable: str | None = None,
) -> list[tuple[str, str, list[str]]]:
    clean = validate_download_config(config)
    python_bin = python_executable or sys.executable
    commands: list[tuple[str, str, list[str]]] = []
    for tf in clean.timeframes:
        chunk = clean.chunk_days if clean.chunk_days is not None else DEFAULT_CHUNK_DAYS.get(tf, 14)
        cmd = [
            python_bin,
            "-m",
            "src.data.history",
            "--symbol",
            clean.symbol,
            "--instrument",
            clean.instrument,
            "--timeframes",
            tf,
            "--years",
            str(clean.years),
            "--chunk-days",
            str(chunk),
        ]
        commands.append((
            tf,
            f"TF {tf} ({clean.years} thn)",
            cmd,
        ))
    return commands


def build_cli_preview(config: DownloadConfig) -> str:
    clean = validate_download_config(config)
    tfs = " ".join(clean.timeframes)
    return (
        f"python -m src.data.history --symbol {clean.symbol} "
        f"--instrument {clean.instrument} --timeframes {tfs} --years {clean.years}"
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_state(state_path: Path, payload: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(state_path)


def is_download_running() -> bool:
    return _ACTIVE_DOWNLOAD_THREAD is not None and _ACTIVE_DOWNLOAD_THREAD.is_alive()


def read_download_status(state_path: Path = DEFAULT_STATE_PATH) -> dict | None:
    if not state_path.exists():
        return None
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("status") == "running" and not is_download_running():
        payload["status"] = "interrupted"
        payload["error"] = "Proses unduh terhenti (container/dashboard dimuat ulang)."
    return payload


def read_download_log(log_path: Path = DEFAULT_LOG_PATH, max_chars: int = 8000) -> str:
    if not log_path.exists():
        return ""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if len(text) > max_chars:
        return "...(log dipotong)...\n" + text[-max_chars:]
    return text


def start_download_job(
    config: DownloadConfig,
    *,
    state_path: Path = DEFAULT_STATE_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    python_executable: str | None = None,
) -> dict:
    global _ACTIVE_DOWNLOAD_THREAD
    clean = validate_download_config(config)
    commands = build_download_commands(clean, python_executable=python_executable)

    with _DOWNLOAD_LOCK:
        if is_download_running():
            raise RuntimeError("Proses unduh histori lain sedang berjalan. Tunggu hingga selesai.")

        state = {
            "status": "running",
            "config": asdict(clean),
            "stages": [
                {"key": key, "label": label, "status": "pending"}
                for key, label, _ in commands
            ],
            "current_stage": commands[0][1],
            "started_at": _utc_now(),
            "finished_at": None,
            "error": None,
        }
        _write_state(state_path, state)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            f"[{state['started_at']}] Memulai unduh histori {clean.instrument} "
            f"(simbol {clean.symbol}) · {', '.join(clean.timeframes)} · {clean.years} tahun kebelakang\n",
            encoding="utf-8",
        )

        def _worker() -> None:
            for index, (key, label, cmd) in enumerate(commands):
                state["current_stage"] = label
                state["stages"][index]["status"] = "running"
                _write_state(state_path, state)

                with log_path.open("a", encoding="utf-8") as log_file:
                    log_file.write(f"\n=== [{_utc_now()}] {label} ===\n")
                    log_file.write(f"$ {' '.join(cmd)}\n")
                    log_file.flush()
                    proc = subprocess.run(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    )
                    if proc.stdout:
                        output = proc.stdout
                        if len(output) > 12000:
                            output = output[:6000] + "\n...(output dipotong)...\n" + output[-4000:]
                        log_file.write(output)
                        if not output.endswith("\n"):
                            log_file.write("\n")

                if proc.returncode != 0:
                    state["stages"][index]["status"] = "failed"
                    state["status"] = "failed"
                    state["finished_at"] = _utc_now()
                    state["error"] = f"Unduh {label} gagal (exit code {proc.returncode}). Lihat log di bawah."
                    _write_state(state_path, state)
                    return

                state["stages"][index]["status"] = "done"
                _write_state(state_path, state)

            state["current_stage"] = None
            state["status"] = "completed"
            state["finished_at"] = _utc_now()
            _write_state(state_path, state)

        thread = threading.Thread(target=_worker, name="maqtis-download-worker", daemon=True)
        _ACTIVE_DOWNLOAD_THREAD = thread
        thread.start()
        return state
