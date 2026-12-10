from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass
class PreflightEvidence:
    phase3_validation_passed: bool
    phase4_report_present: bool
    phase5_tests_passed: bool
    phase6_demo_reconciled: bool
    quote_age_seconds: float | None
    spread_within_limit: bool
    account_demo: bool
    account_live: bool
    kill_switch_clear: bool
    operator_approval: str | None
    formal_signoff: str | None


def run_preflight(evidence: PreflightEvidence) -> dict:
    checks = {
        "phase3_validation": evidence.phase3_validation_passed,
        "phase4_backtest_report": evidence.phase4_report_present,
        "phase5_risk_tests": evidence.phase5_tests_passed,
        "phase6_demo_reconciliation": evidence.phase6_demo_reconciled,
        "quote_fresh": evidence.quote_age_seconds is not None
        and evidence.quote_age_seconds <= 5.0,
        "spread_within_limit": evidence.spread_within_limit,
        "account_live_or_demo_declared": evidence.account_demo or evidence.account_live,
        "kill_switch_clear": evidence.kill_switch_clear,
        "operator_approval": bool(evidence.operator_approval),
        "formal_signoff": bool(evidence.formal_signoff),
        "live_account_and_demo_mutually_exclusive": not (
            evidence.account_demo and evidence.account_live
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "approved": not failed,
        "checks": checks,
        "failed_checks": failed,
        "live_order_submission_enabled": False,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
