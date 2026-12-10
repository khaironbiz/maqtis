from src.execution.guard import ExecutionGuard, PersistentKillSwitch
from src.execution.preflight import PreflightEvidence, run_preflight


def test_default_data_only_is_safe():
    guard = ExecutionGuard()
    result = guard.evaluate()
    assert result["allowed"]
    assert result["mode"] == "SAFE_NON_LIVE"
    assert not result["live_order_submission_enabled"]


def test_live_switch_cannot_override_data_only():
    guard = ExecutionGuard(
        execution_mode="DATA_ONLY",
        live_execution_enabled=True,
    )
    result = guard.evaluate()
    assert not result["allowed"]
    assert "live switch must be false" in result["rejection_reasons"][0]


def test_guarded_live_requires_every_preflight_check():
    guard = ExecutionGuard(
        execution_mode="GUARDED_LIVE",
        live_execution_enabled=True,
        kill_switch=True,
    )
    result = guard.evaluate()
    assert not result["allowed"]
    assert "kill_switch_clear" in result["rejection_reasons"]
    assert not result["live_order_submission_enabled"]


def test_preflight_rejects_missing_evidence():
    result = run_preflight(PreflightEvidence(
        phase3_validation_passed=False,
        phase4_report_present=False,
        phase5_tests_passed=False,
        phase6_demo_reconciled=False,
        quote_age_seconds=None,
        spread_within_limit=False,
        account_demo=False,
        account_live=False,
        kill_switch_clear=False,
        operator_approval=None,
        formal_signoff=None,
    ))
    assert not result["approved"]
    assert len(result["failed_checks"]) >= 8


def test_kill_switch_persists_and_releases(tmp_path):
    switch = PersistentKillSwitch(tmp_path / "kill-switch.json")
    assert not switch.is_active()
    switch.activate("incident")
    assert switch.is_active()
    switch.release("operator")
    assert not switch.is_active()
