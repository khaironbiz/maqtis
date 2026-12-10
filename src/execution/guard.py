from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json


@dataclass
class ExecutionGuard:
    execution_mode: str = "DATA_ONLY"
    live_execution_enabled: bool = False
    operator_approval: str | None = None
    kill_switch: bool = False
    reconcileable: bool = False
    quote_age_seconds: float | None = None
    formal_signoff_present: bool = False
    broker_live_account: bool = False

    def evaluate(self) -> dict:
        checks = {
            "execution_mode": self.execution_mode in ("DATA_ONLY", "PAPER", "GUARDED_LIVE"),
            "live_switch": self.live_execution_enabled,
            "kill_switch_clear": not self.kill_switch,
            "operator_approval": bool(self.operator_approval),
            "reconciliation": self.reconcileable,
            "quote_fresh": self.quote_age_seconds is not None and self.quote_age_seconds <= 5.0,
            "formal_signoff": self.formal_signoff_present,
            "broker_live_account": self.broker_live_account,
        }

        if self.execution_mode in ("DATA_ONLY", "PAPER"):
            allowed = not self.live_execution_enabled
            mode = "SAFE_NON_LIVE"
            reasons = [] if allowed else ["live switch must be false in DATA_ONLY/PAPER mode"]
        else:
            reasons = [name for name, passed in checks.items() if not passed]
            allowed = not reasons
            mode = "GUARDED_LIVE_PENDING_IMPLEMENTATION" if allowed else "BLOCKED"

        return {
            "allowed": allowed,
            "mode": mode,
            "checks": checks,
            "rejection_reasons": reasons,
            "live_order_submission_enabled": False,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }


class PersistentKillSwitch:
    def __init__(self, path: str | Path = "artifacts/kill-switch.json"):
        self.path = Path(path)

    def is_active(self) -> bool:
        if not self.path.exists():
            return False
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        return bool(payload.get("active", False))

    def activate(self, reason: str) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active": True,
            "reason": reason,
            "activated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def release(self, operator: str) -> dict:
        payload = {
            "active": False,
            "released_by": operator,
            "released_at": datetime.now(timezone.utc).isoformat(),
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
