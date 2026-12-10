import argparse
import json
from pathlib import Path

from src.config import settings
from src.execution.guard import ExecutionGuard, PersistentKillSwitch
from src.execution.preflight import PreflightEvidence, run_preflight


def main():
    parser = argparse.ArgumentParser(description="MAQTIS Phase 7 guarded automation gate")
    parser.add_argument("--operator-approval", default=settings.live_operator_approval)
    parser.add_argument("--formal-signoff")
    parser.add_argument("--phase3-validation", action="store_true")
    parser.add_argument("--phase4-report")
    parser.add_argument("--phase5-tests", action="store_true")
    parser.add_argument("--phase6-demo-reconciled", action="store_true")
    parser.add_argument("--quote-age-seconds", type=float)
    parser.add_argument("--spread-within-limit", action="store_true")
    parser.add_argument("--account-demo", action="store_true")
    parser.add_argument("--account-live", action="store_true")
    parser.add_argument("--activate-kill-switch")
    parser.add_argument("--release-kill-switch")
    parser.add_argument("--report")
    args = parser.parse_args()

    kill_switch = PersistentKillSwitch()
    if args.activate_kill_switch:
        kill_action = kill_switch.activate(args.activate_kill_switch)
    elif args.release_kill_switch:
        kill_action = kill_switch.release(args.release_kill_switch)
    else:
        kill_action = None

    preflight = run_preflight(PreflightEvidence(
        phase3_validation_passed=args.phase3_validation,
        phase4_report_present=bool(args.phase4_report and Path(args.phase4_report).exists()),
        phase5_tests_passed=args.phase5_tests,
        phase6_demo_reconciled=args.phase6_demo_reconciled,
        quote_age_seconds=args.quote_age_seconds,
        spread_within_limit=args.spread_within_limit,
        account_demo=args.account_demo,
        account_live=args.account_live,
        kill_switch_clear=not kill_switch.is_active(),
        operator_approval=args.operator_approval,
        formal_signoff=args.formal_signoff,
    ))

    guard = ExecutionGuard(
        execution_mode=settings.execution_mode,
        live_execution_enabled=settings.live_execution_enabled,
        operator_approval=args.operator_approval,
        kill_switch=kill_switch.is_active(),
        reconcileable=args.phase6_demo_reconciled,
        quote_age_seconds=args.quote_age_seconds,
        formal_signoff_present=bool(args.formal_signoff),
        broker_live_account=args.account_live,
    )
    guard_report = guard.evaluate()

    report = {
        "preflight": preflight,
        "guard": guard_report,
        "kill_switch": {
            "active": kill_switch.is_active(),
            "action": kill_action,
        },
        "live_order_submission_enabled": False,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
