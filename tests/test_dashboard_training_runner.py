import pytest

from src.dashboard.training_runner import (
    TrainingConfig,
    build_training_commands,
    read_training_log,
    read_training_status,
    start_training_job,
    validate_training_config,
)


def test_validate_training_config_normalizes_and_rejects_invalid():
    clean = validate_training_config(
        TrainingConfig(instrument=" gbpusd ", timeframe="h1", model_version="phase3-v2")
    )
    assert clean.instrument == "GBPUSD"
    assert clean.timeframe == "H1"

    with pytest.raises(ValueError):
        validate_training_config(TrainingConfig(instrument="BAD;CMD"))

    with pytest.raises(ValueError):
        validate_training_config(TrainingConfig(instrument="XAUUSD", timeframe="W1"))

    with pytest.raises(ValueError):
        validate_training_config(
            TrainingConfig(
                instrument="XAUUSD",
                run_features=False,
                run_training=False,
                run_backtest=False,
            )
        )


def test_build_training_commands_builds_expected_stages():
    cmds = build_training_commands(
        TrainingConfig(
            instrument="GBPUSD",
            timeframe="H1",
            model_version="phase3-v2",
            time_horizon=24,
        ),
        python_executable="python",
    )
    assert [key for key, _, _ in cmds] == ["features", "training", "backtest"]
    assert cmds[0][2][:3] == ["python", "-m", "src.features.pipeline"]
    assert "--store" in cmds[0][2]
    assert cmds[1][2][:3] == ["python", "-m", "src.models.phase3"]
    assert "24" in cmds[1][2]
    assert cmds[2][2][:3] == ["python", "-m", "src.backtest.phase4"]
    assert "artifacts/GBPUSD_H1_phase3-v2.joblib" in cmds[2][2]


def test_start_training_job_runs_and_records_status(tmp_path, monkeypatch):
    from src.dashboard import training_runner

    class DummyProc:
        returncode = 0
        stdout = "stage ok\n"

    monkeypatch.setattr(training_runner.subprocess, "run", lambda *a, **k: DummyProc())

    state_path = tmp_path / "status.json"
    log_path = tmp_path / "training.log"
    start_training_job(
        TrainingConfig(
            instrument="XAUUSD",
            timeframe="M15",
            run_features=True,
            run_training=False,
            run_backtest=False,
        ),
        state_path=state_path,
        log_path=log_path,
        python_executable="python",
    )
    assert training_runner._ACTIVE_THREAD is not None
    training_runner._ACTIVE_THREAD.join(timeout=5)

    status = read_training_status(state_path)
    assert status is not None
    assert status["status"] == "completed"
    assert status["stages"][0]["status"] == "done"
    assert "stage ok" in read_training_log(log_path)


def test_session_filter_defaults_for_m15_m30_and_cli_flags():
    m15_clean = validate_training_config(TrainingConfig(instrument="XAUUSD", timeframe="M15"))
    m30_clean = validate_training_config(TrainingConfig(instrument="XAUUSD", timeframe="M30"))
    h4_clean = validate_training_config(TrainingConfig(instrument="XAUUSD", timeframe="H4"))

    assert (m15_clean.session_start_hour, m15_clean.session_end_hour) == (7, 19)
    assert (m30_clean.session_start_hour, m30_clean.session_end_hour) == (7, 19)
    assert (h4_clean.session_start_hour, h4_clean.session_end_hour) == (None, None)

    cmds_m15 = build_training_commands(TrainingConfig(instrument="XAUUSD", timeframe="M15"), python_executable="python")
    assert "--session-start-hour" in cmds_m15[1][2]
    assert "--session-end-hour" in cmds_m15[1][2]
    assert "--session-start-hour" in cmds_m15[2][2]

    cmds_disabled = build_training_commands(
        TrainingConfig(instrument="XAUUSD", timeframe="M30", use_session_filter=False),
        python_executable="python",
    )
    assert "--no-session-filter" in cmds_disabled[1][2]
    assert "--no-session-filter" in cmds_disabled[2][2]

