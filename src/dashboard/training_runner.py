from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import threading

import src.backtest.engine as _backtest_engine
from src.models.naming import build_model_version, resolve_session_mode

if not hasattr(_backtest_engine, "DEFAULT_RANGING_SESSION_HOURS") or not hasattr(_backtest_engine, "is_fx_pair"):
    _backtest_engine = importlib.reload(_backtest_engine)

DEFAULT_INTRADAY_SESSION_HOURS = _backtest_engine.DEFAULT_INTRADAY_SESSION_HOURS
DEFAULT_RANGING_SESSION_HOURS = _backtest_engine.DEFAULT_RANGING_SESSION_HOURS
SESSION_FILTERED_TIMEFRAMES = _backtest_engine.SESSION_FILTERED_TIMEFRAMES
default_session_hours = _backtest_engine.default_session_hours


VALID_TIMEFRAMES = ("M1", "M5", "M15", "M30", "H1", "H4", "D1")
VALID_MODEL_TYPES = ("lightgbm", "xgboost", "logistic")
VALID_STRATEGY_MODES = ("trend", "ranging")
VALID_RR_RATIOS = ("1:1", "1.2:1", "1.5:1", "2:1", "2.5:1", "3:1", "4:1", "5:1")
VALID_LOOKBACK_YEARS = (3, 5, 7, 10, 0)
DEFAULT_MULTI_TIMEFRAMES = ("D1", "H4", "H1", "M15")
INSTRUMENT_PATTERN = re.compile(r"^[A-Z0-9._-]{2,32}$")
VERSION_PATTERN = re.compile(r"^[a-zA-Z0-9._-]{1,32}$")

DEFAULT_STATE_PATH = Path("artifacts/training-job-status.json")
DEFAULT_LOG_PATH = Path("artifacts/training-job.log")

_JOB_LOCK = threading.Lock()
_ACTIVE_THREAD: threading.Thread | None = None


@dataclass(frozen=True)
class TrainingConfig:
    instrument: str
    timeframe: str = "M15"
    feature_set_version: str = "v1-basic-multitf"
    model_version: str = "phase3-v1"
    model_type: str = "lightgbm"
    strategy_mode: str = "trend"
    ranging_adx_max: float = 25.0
    use_multitf: bool = True
    confidence_threshold: float = 0.0
    target_atr_multiple: float = 2.0
    stop_atr_multiple: float = 1.0
    time_horizon: int = 16
    session_start_hour: int | None = None
    session_end_hour: int | None = None
    use_session_filter: bool | None = None
    max_lookback_years: float = 0.0
    run_features: bool = True
    run_training: bool = True
    run_backtest: bool = True


def validate_training_config(config: TrainingConfig) -> TrainingConfig:
    instrument = config.instrument.strip().upper()
    timeframe = config.timeframe.strip().upper()
    feature_set_version = config.feature_set_version.strip()
    model_version = config.model_version.strip()
    model_type = config.model_type.strip().lower()
    strategy_mode = config.strategy_mode.strip().lower()
    ranging_adx_max = float(config.ranging_adx_max)
    confidence_threshold = float(config.confidence_threshold)
    target_atr_multiple = float(config.target_atr_multiple)
    stop_atr_multiple = float(config.stop_atr_multiple)
    max_lookback_years = float(config.max_lookback_years or 0.0)

    if not INSTRUMENT_PATTERN.match(instrument):
        raise ValueError(f"Instrumen tidak valid: {config.instrument!r}")
    if timeframe not in VALID_TIMEFRAMES:
        raise ValueError(f"Timeframe tidak didukung: {config.timeframe!r}")
    if not VERSION_PATTERN.match(feature_set_version):
        raise ValueError(f"Versi fitur tidak valid: {config.feature_set_version!r}")
    if not VERSION_PATTERN.match(model_version):
        raise ValueError(f"Versi model tidak valid: {config.model_version!r}")
    if model_type not in VALID_MODEL_TYPES:
        raise ValueError(f"Algoritma model tidak didukung: {config.model_type!r}")
    if strategy_mode not in VALID_STRATEGY_MODES:
        raise ValueError(f"Mode strategi tidak didukung: {config.strategy_mode!r}")
    if not (5.0 <= ranging_adx_max <= 60.0):
        raise ValueError("Batas ADX ranging harus berada di antara 5 dan 60.")
    if not (0.0 <= confidence_threshold <= 0.99):
        raise ValueError("Confidence threshold harus berada di antara 0.00 dan 0.99.")
    if not (0.2 <= target_atr_multiple <= 20.0):
        raise ValueError("Target ATR (TP) harus berada di antara 0.2 dan 20.0.")
    if not (0.2 <= stop_atr_multiple <= 20.0):
        raise ValueError("Stop ATR (SL) harus berada di antara 0.2 dan 20.0.")
    if not (1 <= int(config.time_horizon) <= 500):
        raise ValueError("Time horizon harus berada di antara 1 dan 500.")
    if not (0.0 <= max_lookback_years <= 50.0):
        raise ValueError("Rentang data training (tahun kebelakang) harus berada di antara 0 dan 50.")
    if not (config.run_features or config.run_training or config.run_backtest):
        raise ValueError("Pilih minimal satu tahap (fitur, training, atau backtest).")

    if config.use_session_filter is False:
        sess_start, sess_end = None, None
        eff_use_session = False
    elif config.session_start_hour is not None and config.session_end_hour is not None:
        sess_start = int(config.session_start_hour)
        sess_end = int(config.session_end_hour)
        if not (0 <= sess_start <= 23 and 0 <= sess_end <= 23):
            raise ValueError("Jam sesi UTC harus berada di antara 0 dan 23.")
        if sess_start == sess_end:
            raise ValueError("Jam mulai dan jam selesai sesi UTC tidak boleh sama.")
        eff_use_session = True
    elif config.use_session_filter is True:
        sess_start, sess_end = (
            DEFAULT_RANGING_SESSION_HOURS if strategy_mode == "ranging" else DEFAULT_INTRADAY_SESSION_HOURS
        )
        eff_use_session = True
    else:
        sess_start, sess_end = default_session_hours(timeframe, strategy_mode, instrument=instrument)
        eff_use_session = sess_start is not None and sess_end is not None

    return TrainingConfig(
        instrument=instrument,
        timeframe=timeframe,
        feature_set_version=feature_set_version,
        model_version=model_version,
        model_type=model_type,
        strategy_mode=strategy_mode,
        ranging_adx_max=ranging_adx_max,
        use_multitf=bool(config.use_multitf),
        confidence_threshold=confidence_threshold,
        target_atr_multiple=target_atr_multiple,
        stop_atr_multiple=stop_atr_multiple,
        time_horizon=int(config.time_horizon),
        session_start_hour=sess_start,
        session_end_hour=sess_end,
        use_session_filter=eff_use_session,
        max_lookback_years=max_lookback_years,
        run_features=bool(config.run_features),
        run_training=bool(config.run_training),
        run_backtest=bool(config.run_backtest),
    )


def build_training_commands(
    config: TrainingConfig,
    python_executable: str | None = None,
) -> list[tuple[str, str, list[str]]]:
    clean = validate_training_config(config)
    python_bin = python_executable or sys.executable
    slug = clean.instrument.lower()
    model_artifact = f"artifacts/{clean.instrument}_{clean.timeframe}_{clean.model_version}.joblib"
    lookback_arg = (
        str(int(clean.max_lookback_years))
        if clean.max_lookback_years > 0 and clean.max_lookback_years.is_integer()
        else (f"{clean.max_lookback_years:g}" if clean.max_lookback_years > 0 else None)
    )

    commands: list[tuple[str, str, list[str]]] = []
    if clean.run_features:
        timeframes = list(DEFAULT_MULTI_TIMEFRAMES)
        if clean.timeframe not in timeframes:
            timeframes.append(clean.timeframe)
        commands.append((
            "features",
            "Hitung & simpan fitur (Fase 2)",
            [
                python_bin, "-m", "src.features.pipeline",
                "--instrument", clean.instrument,
                "--base-timeframe", clean.timeframe,
                "--timeframes", *timeframes,
                "--feature-set-version", clean.feature_set_version,
                "--store",
                "--report", f"artifacts/{slug}-phase2-quality.json",
            ],
        ))

    if clean.run_training:
        train_cmd = [
            python_bin, "-m", "src.models.phase3",
            "--instrument", clean.instrument,
            "--timeframe", clean.timeframe,
            "--feature-set-version", clean.feature_set_version,
            "--target-atr-multiple", f"{clean.target_atr_multiple:.2f}",
            "--stop-atr-multiple", f"{clean.stop_atr_multiple:.2f}",
            "--time-horizon", str(clean.time_horizon),
            "--model-version", clean.model_version,
            "--model-type", clean.model_type,
            "--strategy-mode", clean.strategy_mode,
            "--ranging-adx-max", f"{clean.ranging_adx_max:.1f}",
            "--confidence-threshold", f"{clean.confidence_threshold:.2f}",
            "--store",
            "--report", f"artifacts/{slug}-phase3-report.json",
        ]
        if clean.use_multitf:
            train_cmd.append("--use-multitf")
        if clean.session_start_hour is not None and clean.session_end_hour is not None:
            train_cmd.extend([
                "--session-start-hour", str(clean.session_start_hour),
                "--session-end-hour", str(clean.session_end_hour),
            ])
        elif default_session_hours(clean.timeframe, clean.strategy_mode, instrument=clean.instrument)[0] is not None:
            train_cmd.append("--no-session-filter")
        if lookback_arg is not None:
            train_cmd.extend(["--max-lookback-years", lookback_arg])
        commands.append((
            "training",
            f"Latih & simpan model ({clean.model_type})",
            train_cmd,
        ))

    if clean.run_backtest:
        bt_cmd = [
            python_bin, "-m", "src.backtest.phase4",
            "--instrument", clean.instrument,
            "--timeframe", clean.timeframe,
            "--feature-set-version", clean.feature_set_version,
            "--model", model_artifact,
            "--report", f"artifacts/phase4-report-{slug}-{clean.timeframe.lower()}-{clean.model_version}.json",
        ]
        if clean.confidence_threshold > 0:
            bt_cmd.extend(["--confidence-threshold", f"{clean.confidence_threshold:.2f}"])
        if clean.session_start_hour is not None and clean.session_end_hour is not None:
            bt_cmd.extend([
                "--session-start-hour", str(clean.session_start_hour),
                "--session-end-hour", str(clean.session_end_hour),
            ])
        elif default_session_hours(clean.timeframe, clean.strategy_mode, instrument=clean.instrument)[0] is not None:
            bt_cmd.append("--no-session-filter")
        if lookback_arg is not None:
            bt_cmd.extend(["--max-lookback-years", lookback_arg])
        commands.append((
            "backtest",
            "Evaluasi backtest (Fase 4)",
            bt_cmd,
        ))

    return commands


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_state(state_path: Path, payload: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(state_path)


def is_job_running() -> bool:
    return _ACTIVE_THREAD is not None and _ACTIVE_THREAD.is_alive()


def read_training_status(state_path: Path = DEFAULT_STATE_PATH) -> dict | None:
    if not state_path.exists():
        return None
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("status") == "running" and not is_job_running():
        payload["status"] = "interrupted"
        payload["error"] = "Proses terhenti (container/dashboard dimuat ulang)."
    return payload


def read_training_log(log_path: Path = DEFAULT_LOG_PATH, max_chars: int = 8000) -> str:
    if not log_path.exists():
        return ""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if len(text) > max_chars:
        return "...(log dipotong)...\n" + text[-max_chars:]
    return text


def start_training_job(
    config: TrainingConfig,
    *,
    state_path: Path = DEFAULT_STATE_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    python_executable: str | None = None,
) -> dict:
    global _ACTIVE_THREAD
    clean = validate_training_config(config)
    commands = build_training_commands(clean, python_executable=python_executable)

    with _JOB_LOCK:
        if is_job_running():
            raise RuntimeError("Job training lain sedang berjalan. Tunggu hingga selesai.")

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
            f"[{state['started_at']}] Memulai training untuk {clean.instrument} ({clean.timeframe}) · model {clean.model_version}\n",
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
                        # Avoid flooding log file with huge phase4 trade lists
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
                    state["error"] = f"Tahap '{label}' gagal (exit code {proc.returncode}). Lihat log di bawah."
                    _write_state(state_path, state)
                    return

                state["stages"][index]["status"] = "done"
                _write_state(state_path, state)

            state["current_stage"] = None
            state["status"] = "completed"
            state["finished_at"] = _utc_now()
            _write_state(state_path, state)

        thread = threading.Thread(target=_worker, name="maqtis-training-worker", daemon=True)
        _ACTIVE_THREAD = thread
        thread.start()
        return state


def auto_optimize_summary_path(instrument: str, timeframe: str) -> Path:
    return Path("artifacts") / f"auto-optimize-{instrument.strip().lower()}-{timeframe.strip().lower()}.json"


def read_auto_optimize_summary(instrument: str, timeframe: str) -> dict | None:
    path = auto_optimize_summary_path(instrument, timeframe)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def start_auto_optimize_job(
    *,
    instrument: str,
    timeframe: str = "H4",
    feature_set_version: str = "v1-basic-multitf",
    time_horizon: int = 24,
    rr_ratios: list[str] | tuple[str, ...] = ("1.5:1", "2:1", "3:1", "4:1"),
    use_multitf: bool = True,
    refresh_features: bool = True,
    strategy_mode: str = "trend",
    ranging_adx_max: float = 25.0,
    session_start_hour: int | None = None,
    session_end_hour: int | None = None,
    use_session_filter: bool | None = None,
    max_lookback_years: float = 0.0,
    state_path: Path = DEFAULT_STATE_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    python_executable: str | None = None,
) -> dict:
    global _ACTIVE_THREAD
    clean_ratios = [str(r).strip() for r in rr_ratios if str(r).strip() in VALID_RR_RATIOS]
    if not clean_ratios:
        raise ValueError("Pilih minimal satu rasio Risk-Reward (mis. 1:1, 1.5:1, 2:1, 3:1).")
    eff_session_mode = resolve_session_mode(
        use_session_filter=use_session_filter,
        session_start_hour=session_start_hour,
        session_end_hour=session_end_hour,
    )
    clean = validate_training_config(
        TrainingConfig(
            instrument=instrument,
            timeframe=timeframe,
            feature_set_version=feature_set_version,
            model_version="auto-optimize",
            model_type="lightgbm",
            strategy_mode=strategy_mode,
            ranging_adx_max=ranging_adx_max,
            use_multitf=use_multitf,
            time_horizon=time_horizon,
            session_start_hour=session_start_hour,
            session_end_hour=session_end_hour,
            use_session_filter=use_session_filter,
            max_lookback_years=max_lookback_years,
            run_features=refresh_features,
            run_training=True,
            run_backtest=False,
        )
    )
    python_bin = python_executable or sys.executable
    slug = clean.instrument.lower()
    summary_path = auto_optimize_summary_path(clean.instrument, clean.timeframe)

    commands: list[tuple[str, str, list[str]]] = []
    if refresh_features:
        timeframes = list(DEFAULT_MULTI_TIMEFRAMES)
        if clean.timeframe not in timeframes:
            timeframes.append(clean.timeframe)
        commands.append((
            "features",
            "Perbarui fitur multi-TF (Fase 2)",
            [
                python_bin, "-m", "src.features.pipeline",
                "--instrument", clean.instrument,
                "--base-timeframe", clean.timeframe,
                "--timeframes", *timeframes,
                "--feature-set-version", clean.feature_set_version,
                "--store",
                "--report", f"artifacts/{slug}-phase2-quality.json",
            ],
        ))

    opt_cmd = [
        python_bin, "-m", "src.models.auto_optimize",
        "--instrument", clean.instrument,
        "--timeframe", clean.timeframe,
        "--feature-set-version", clean.feature_set_version,
        "--time-horizon", str(clean.time_horizon),
        "--rr-ratios", *clean_ratios,
        "--strategy-mode", clean.strategy_mode,
        "--ranging-adx-max", f"{clean.ranging_adx_max:.1f}",
        "--session-mode", eff_session_mode,
        "--store",
        "--report", str(summary_path).replace("\\", "/"),
    ]
    if clean.use_multitf:
        opt_cmd.append("--use-multitf")
    if clean.session_start_hour is not None and clean.session_end_hour is not None:
        opt_cmd.extend([
            "--session-start-hour", str(clean.session_start_hour),
            "--session-end-hour", str(clean.session_end_hour),
        ])
    elif default_session_hours(clean.timeframe, clean.strategy_mode, instrument=clean.instrument)[0] is not None:
        opt_cmd.append("--no-session-filter")
    if clean.max_lookback_years > 0:
        lookback_arg = (
            str(int(clean.max_lookback_years))
            if clean.max_lookback_years.is_integer()
            else f"{clean.max_lookback_years:g}"
        )
        opt_cmd.extend(["--max-lookback-years", lookback_arg])
    commands.append((
        "auto_optimize",
        "Walk-Forward Auto-Tuning & Champion-Challenger",
        opt_cmd,
    ))

    with _JOB_LOCK:
        if is_job_running():
            raise RuntimeError("Job training/optimasi lain sedang berjalan. Tunggu hingga selesai.")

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
            f"[{state['started_at']}] Memulai Walk-Forward Auto-Optimize untuk {clean.instrument} ({clean.timeframe})\n",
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
                    state["error"] = f"Tahap '{label}' gagal (exit code {proc.returncode}). Lihat log di bawah."
                    _write_state(state_path, state)
                    return

                state["stages"][index]["status"] = "done"
                _write_state(state_path, state)

            state["current_stage"] = None
            state["status"] = "completed"
            state["finished_at"] = _utc_now()
            _write_state(state_path, state)

        thread = threading.Thread(target=_worker, name="maqtis-auto-optimize-worker", daemon=True)
        _ACTIVE_THREAD = thread
        thread.start()
        return state
