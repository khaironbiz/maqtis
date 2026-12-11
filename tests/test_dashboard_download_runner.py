import pytest

from src.dashboard.download_runner import (
    DISPLAY_TIMEFRAMES,
    VALID_DOWNLOAD_YEARS,
    DownloadConfig,
    build_cli_preview,
    build_download_commands,
    read_download_log,
    read_download_status,
    start_download_job,
    validate_download_config,
)


def test_validate_download_config_normalizes_and_validates():
    for years in VALID_DOWNLOAD_YEARS:
        clean = validate_download_config(
            DownloadConfig(
                instrument=" xauusd ",
                symbol=" XAUUSD.a ",
                timeframes=("d1", "h4", "d1"),
                years=years,
            )
        )
        assert clean.instrument == "XAUUSD"
        assert clean.symbol == "XAUUSD.a"
        assert clean.timeframes == ("D1", "H4")
        assert clean.years == years

    with pytest.raises(ValueError):
        validate_download_config(DownloadConfig(instrument="XAUUSD", symbol="XAUUSD", years=7))

    with pytest.raises(ValueError):
        validate_download_config(DownloadConfig(instrument="BAD;CMD", symbol="XAUUSD", years=5))

    with pytest.raises(ValueError):
        validate_download_config(DownloadConfig(instrument="XAUUSD", symbol="BAD SYMBOL", years=5))

    with pytest.raises(ValueError):
        validate_download_config(DownloadConfig(instrument="XAUUSD", symbol="XAUUSD", timeframes=(), years=5))

    with pytest.raises(ValueError):
        validate_download_config(DownloadConfig(instrument="XAUUSD", symbol="XAUUSD", timeframes=("W1",), years=5))


def test_build_download_commands_creates_stage_per_timeframe():
    cmds = build_download_commands(
        DownloadConfig(
            instrument="EURUSD",
            symbol="EURUSDm",
            timeframes=DISPLAY_TIMEFRAMES,
            years=15,
        ),
        python_executable="python",
    )
    assert [key for key, _, _ in cmds] == list(DISPLAY_TIMEFRAMES)
    for tf, label, cmd in cmds:
        assert "15 thn" in label
        assert cmd[:3] == ["python", "-m", "src.data.history"]
        assert "--symbol" in cmd and "EURUSDm" in cmd
        assert "--instrument" in cmd and "EURUSD" in cmd
        assert "--timeframes" in cmd and tf in cmd
        assert "--years" in cmd and "15" in cmd

    preview = build_cli_preview(
        DownloadConfig(instrument="XAUUSD", symbol="XAUUSD", timeframes=("D1", "M15"), years=20)
    )
    assert "--timeframes D1 M15" in preview
    assert "--years 20" in preview


def test_start_download_job_runs_and_records_status(tmp_path, monkeypatch):
    from src.dashboard import download_runner

    class DummyProc:
        returncode = 0
        stdout = "stored 1234 completed candles\n"

    monkeypatch.setattr(download_runner.subprocess, "run", lambda *a, **k: DummyProc())

    state_path = tmp_path / "dl-status.json"
    log_path = tmp_path / "dl.log"
    start_download_job(
        DownloadConfig(
            instrument="XAUUSD",
            symbol="XAUUSD",
            timeframes=("D1", "H4"),
            years=10,
        ),
        state_path=state_path,
        log_path=log_path,
        python_executable="python",
    )
    assert download_runner._ACTIVE_DOWNLOAD_THREAD is not None
    download_runner._ACTIVE_DOWNLOAD_THREAD.join(timeout=5)

    status = read_download_status(state_path)
    assert status is not None
    assert status["status"] == "completed"
    assert [stage["status"] for stage in status["stages"]] == ["done", "done"]
    assert "stored 1234 completed candles" in read_download_log(log_path)
