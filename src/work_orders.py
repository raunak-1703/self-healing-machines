"""In-memory human-reviewable draft orders with an explicit lifecycle."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from uuid import UUID, uuid4

from src.data_validation import positive_integer
from src.triage_agent import SEVERITIES


ACTIVE_STATUSES = ("PENDING_REVIEW", "ACKNOWLEDGED")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class WorkOrderPolicy:
    create_watch_tasks: bool = False
    create_insufficient_data_tasks: bool = True

    def __post_init__(self):
        if type(self.create_watch_tasks) is not bool or type(self.create_insufficient_data_tasks) is not bool:
            raise ValueError("Work-order policy options must be boolean")


class WorkOrderManager:
    """One active draft per engine; escalation keeps its ID and creation evidence.

    IDs use a snapshot-persisted ledger UUID and monotonic counter. Clock injection supports
    reproducible replay. This is single-process memory, not durable storage.
    """

    def __init__(self, policy=None, clock=None):
        self.policy = policy or WorkOrderPolicy()
        self.clock = clock or utc_now
        self.orders = {}
        self.next_id = 1
        self.ledger_id = uuid4().hex

    def _timestamp(self):
        value = self.clock()
        try:
            dt = datetime.fromisoformat(value)
        except (TypeError, ValueError) as error:
            raise ValueError("Work-order clock must return an ISO UTC timestamp") from error
        if dt.tzinfo is None or dt.utcoffset().total_seconds() != 0:
            raise ValueError("Work-order clock must return a UTC timestamp")
        return value

    def _active(self, engine):
        return next((order for order in self.orders.values()
                     if order["engine_id"] == engine and order["status"] in ACTIVE_STATUSES), None)

    def handle(self, decision):
        """Create a draft, escalate an active draft, or return its current state.

        No automatic closure or downgrade occurs when observations improve.
        Reprocessing identical evidence does not add audit entries.
        """
        engine = positive_integer(decision.get("engine_id"), "engine_id")
        cycle = positive_integer(decision.get("cycle"), "cycle")
        severity = decision.get("severity")
        if severity not in SEVERITIES:
            raise ValueError("Unknown maintenance severity")
        if decision.get("decision_status") not in ("SUFFICIENT_DATA", "INSUFFICIENT_DATA"):
            raise ValueError("Unknown decision status")
        if not isinstance(decision.get("evidence"), dict) or not decision.get("rule_ids"):
            raise ValueError("Explained triage evidence is required")
        # Work-order storage is independent of UI and only accepts complete decisions.
        evidence = decision["evidence"]
        kind = None
        if severity in ("HIGH", "CRITICAL"):
            kind = "MAINTENANCE_REVIEW"
        elif (decision["decision_status"] == "INSUFFICIENT_DATA"
              and self.policy.create_insufficient_data_tasks):
            kind = "TELEMETRY_INSPECTION"
        elif severity == "WATCH" and self.policy.create_watch_tasks:
            kind = "MONITORING"
        existing = self._active(engine)
        if existing:
            updated = deepcopy(existing)
            old_rank = SEVERITIES.index(updated["severity"])
            new_rank = SEVERITIES.index(severity)
            kind_rank = {"MONITORING": 0, "TELEMETRY_INSPECTION": 1, "MAINTENANCE_REVIEW": 2}
            upgrade_kind = kind is not None and kind_rank[kind] > kind_rank[updated["kind"]]
            if new_rank > old_rank or upgrade_kind:
                stamp = self._timestamp()
                updated.update(
                    severity=severity if new_rank > old_rank else updated["severity"],
                    kind=kind if upgrade_kind else updated["kind"],
                    recommended_action=decision["recommended_action"],
                    explanation=decision["reasons"].copy(), rule_ids=decision["rule_ids"].copy(),
                    latest_evidence=deepcopy(evidence), updated_at=stamp,
                )
                updated["audit_trail"].append({"event": "ESCALATED", "timestamp": stamp,
                    "cycle": cycle, "from_severity": existing["severity"],
                    "to_severity": updated["severity"], "kind": updated["kind"],
                    "rule_ids": decision["rule_ids"].copy()})
                # New escalation of an acknowledged draft requires another review.
                updated["status"] = "PENDING_REVIEW"
                self.orders[updated["work_order_id"]] = updated
                return {"event": "ESCALATED", "order": deepcopy(updated)}
            return {"event": "UNCHANGED", "order": deepcopy(existing)}
        if kind is None:
            return {"event": "NONE", "order": None}
        stamp = self._timestamp()
        order_id = f"WO-{self.ledger_id}-{self.next_id:06d}"
        order = {
            "work_order_id": order_id, "engine_id": engine, "triggering_cycle": cycle,
            "severity": severity, "kind": kind, "created_at": stamp, "updated_at": stamp,
            "recommended_action": decision["recommended_action"],
            "explanation": decision["reasons"].copy(), "rule_ids": decision["rule_ids"].copy(),
            "predicted_rul_at_creation": evidence.get("predicted_rul"),
            "anomaly_score_at_creation": evidence.get("anomaly_score"),
            "anomaly_flag_at_creation": evidence.get("anomaly_flag"),
            "data_quality_summary": deepcopy(evidence.get("data_quality_summary")),
            "model_versions": {"rul": evidence.get("rul_model_version"),
                               "anomaly": evidence.get("anomaly_model_version")},
            "creation_evidence": deepcopy(evidence), "latest_evidence": deepcopy(evidence),
            "status": "PENDING_REVIEW", "human_approval_required": True,
            "audit_trail": [{"event": "CREATED", "timestamp": stamp, "cycle": cycle,
                             "severity": severity, "kind": kind}],
        }
        self.orders[order_id] = order
        self.next_id += 1
        return {"event": "CREATED", "order": deepcopy(order)}

    def _change_status(self, order_id, status, note):
        if not isinstance(note, str) or not note.strip():
            raise ValueError("An acknowledgement/closure note is required")
        if order_id not in self.orders:
            raise ValueError("Unknown work-order ID")
        order = deepcopy(self.orders[order_id])
        if order["status"] == "CLOSED":
            raise ValueError("Work order is already closed")
        if order["status"] == status:
            return deepcopy(order)
        stamp = self._timestamp()
        order["status"] = status
        order["updated_at"] = stamp
        order["audit_trail"].append({"event": status, "timestamp": stamp, "note": note})
        self.orders[order_id] = order
        return deepcopy(order)

    def acknowledge(self, order_id, note):
        return self._change_status(order_id, "ACKNOWLEDGED", note)

    def close(self, order_id, note):
        return self._change_status(order_id, "CLOSED", note)

    def export_state(self):
        return {"version": 1, "policy": asdict(self.policy), "next_id": self.next_id,
                "ledger_id": self.ledger_id, "orders": deepcopy(self.orders)}

    def import_state(self, snapshot):
        if (not isinstance(snapshot, dict) or snapshot.get("version") != 1
                or snapshot.get("policy") != asdict(self.policy)
                or not isinstance(snapshot.get("orders"), dict)):
            raise ValueError("Work-order snapshot or policy does not match")
        next_id = positive_integer(snapshot.get("next_id"), "next_id")
        ledger = snapshot.get("ledger_id")
        try:
            if not isinstance(ledger, str) or UUID(ledger).hex != ledger:
                raise ValueError("Invalid ledger UUID")
        except (ValueError, AttributeError) as error:
            raise ValueError("Invalid work-order ledger UUID") from error
        restored = deepcopy(snapshot["orders"])
        active_engines, ids = set(), set()
        for key, order in restored.items():
            if not isinstance(order, dict) or order.get("work_order_id") != key:
                raise ValueError("Invalid work-order record")
            prefix = f"WO-{ledger}-"
            if (not isinstance(key, str) or not key.startswith(prefix)
                    or not key[len(prefix):].isdigit() or int(key[len(prefix):]) < 1):
                raise ValueError("Invalid work-order ID")
            number = int(key[len(prefix):])
            if key != f"WO-{ledger}-{number:06d}" or number >= next_id or number in ids:
                raise ValueError("Inconsistent work-order counter")
            ids.add(number)
            engine = positive_integer(order.get("engine_id"), "engine_id")
            positive_integer(order.get("triggering_cycle"), "triggering_cycle")
            if (order.get("severity") not in SEVERITIES
                    or order.get("kind") not in ("MAINTENANCE_REVIEW", "TELEMETRY_INSPECTION", "MONITORING")
                    or order.get("status") not in (*ACTIVE_STATUSES, "CLOSED")
                    or order.get("human_approval_required") is not True
                    or not isinstance(order.get("audit_trail"), list) or not order["audit_trail"]):
                raise ValueError("Invalid work-order lifecycle state")
            for field in ("created_at", "updated_at"):
                try:
                    stamp = datetime.fromisoformat(order[field])
                    if stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
                        raise ValueError("Timestamp must be UTC")
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError("Invalid work-order timestamp") from error
            for field in ("recommended_action", "explanation", "rule_ids", "creation_evidence",
                          "latest_evidence", "data_quality_summary", "model_versions"):
                if field not in order:
                    raise ValueError(f"Missing work-order field: {field}")
            if order["status"] in ACTIVE_STATUSES:
                if engine in active_engines:
                    raise ValueError("More than one active order for an engine")
                active_engines.add(engine)
        self.orders, self.next_id, self.ledger_id = restored, next_id, ledger
