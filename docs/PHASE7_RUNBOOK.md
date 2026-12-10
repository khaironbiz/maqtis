# MAQTIS Phase 7 Runbook

## Startup

1. Keep `EXECUTION_MODE=DATA_ONLY`.
2. Keep `LIVE_EXECUTION_ENABLED=false`.
3. Run data collection and Phase 6 reconciliation.
4. Run the Phase 7 preflight CLI.
5. Require documented formal sign-off and explicit operator approval.

## Normal shutdown

1. Activate the kill switch.
2. Stop the scheduler and collector.
3. Reconcile open positions and pending orders.
4. Preserve account snapshots and system events.

## Incident response

1. Activate the kill switch immediately.
2. Disconnect or stop the MT5 integration process.
3. Reconcile all broker positions and orders.
4. Review system events and risk events.
5. Investigate fills, rejects, requotes, disconnects, and unknown order states.
6. Release the kill switch only by named operator action after evidence review.

## Live mode rollback

Even if `GUARDED_LIVE` is configured, MAQTIS must not implement live order submission until formal code review and demo validation are complete. Set:

```dotenv
EXECUTION_MODE=DATA_ONLY
LIVE_EXECUTION_ENABLED=false
LIVE_OPERATOR_APPROVAL=
```

Restart the process and activate the kill switch.
