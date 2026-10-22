from copy import deepcopy
import json

import pytest

from src.triage_agent import TriageAgent
from src.work_orders import WorkOrderManager, WorkOrderPolicy


def decision(evidence, rul=20, **kwargs):
    return TriageAgent().evaluate(evidence(rul=rul, **kwargs))


def test_default_normal_watch_no_order_and_high_schema(evidence, fixed_clock):
    manager = WorkOrderManager(clock=fixed_clock)
    for rul in (100, 50):
        assert manager.handle(decision(evidence, rul))["event"] == "NONE"
    result = manager.handle(decision(evidence))
    order = result["order"]
    assert result["event"] == "CREATED"
    assert order["status"] == "PENDING_REVIEW" and order["human_approval_required"]
    assert order["severity"] == "HIGH" and order["kind"] == "MAINTENANCE_REVIEW"
    assert order["created_at"] == fixed_clock()
    assert order["predicted_rul_at_creation"] == 20
    assert order["anomaly_flag_at_creation"] is False
    assert order["model_versions"] == {"rul": "toy-rul-v1", "anomaly": "toy-anomaly-v1"}
    assert order["rule_ids"] == ["RUL_HIGH"]
    json.dumps(order, allow_nan=False)
    # Returned records must not expose the manager's mutable data.
    order["severity"] = "NORMAL"
    assert next(iter(manager.orders.values()))["severity"] == "HIGH"


def test_dedup_escalation_acknowledgement_and_explicit_close(evidence, fixed_clock):
    manager = WorkOrderManager(clock=fixed_clock)
    first = manager.handle(decision(evidence))["order"]
    order_id = first["work_order_id"]
    assert manager.handle(decision(evidence))["event"] == "UNCHANGED"
    assert manager.handle(decision(evidence, cycle=2))["event"] == "UNCHANGED"
    manager.acknowledge(order_id, "Planner reviewed draft")
    result = manager.handle(decision(evidence, rul=15, cycle=3))
    assert result["event"] == "ESCALATED"
    assert result["order"]["work_order_id"] == order_id
    assert result["order"]["severity"] == "CRITICAL"
    assert result["order"]["status"] == "PENDING_REVIEW"
    assert result["order"]["predicted_rul_at_creation"] == 20
    assert result["order"]["latest_evidence"]["predicted_rul"] == 15
    assert manager.handle(decision(evidence, rul=100, cycle=4))["order"]["severity"] == "CRITICAL"
    assert len(manager.orders) == 1
    closed = manager.close(order_id, "Human review completed")
    assert closed["status"] == "CLOSED"
    next_order = manager.handle(decision(evidence, cycle=5))["order"]
    assert next_order["work_order_id"] != order_id
    assert [e["event"] for e in closed["audit_trail"]] == ["CREATED", "ACKNOWLEDGED", "ESCALATED", "CLOSED"]
    with pytest.raises(ValueError):
        manager.close(order_id, "Again")
    with pytest.raises(ValueError):
        manager.acknowledge(next_order["work_order_id"], "")


def test_quality_tasks_and_promotion_to_maintenance(evidence, fixed_clock):
    manager = WorkOrderManager(clock=fixed_clock)
    first = manager.handle(decision(evidence, unavailable=1.))["order"]
    assert first["severity"] == "HIGH"  # Low RUL retained despite quality concern.
    quality_manager = WorkOrderManager(clock=fixed_clock)
    quality_order = quality_manager.handle(decision(evidence, rul=None))["order"]
    assert quality_order["kind"] == "TELEMETRY_INSPECTION"
    result = quality_manager.handle(decision(evidence, cycle=2))
    assert result["event"] == "ESCALATED"
    assert result["order"]["kind"] == "MAINTENANCE_REVIEW"
    assert result["order"]["work_order_id"] == quality_order["work_order_id"]
    disabled = WorkOrderManager(WorkOrderPolicy(create_insufficient_data_tasks=False))
    assert disabled.handle(decision(evidence, rul=None))["event"] == "NONE"
    optional = WorkOrderManager(WorkOrderPolicy(create_watch_tasks=True), fixed_clock)
    assert optional.handle(decision(evidence, rul=50))["order"]["kind"] == "MONITORING"


def test_engine_isolation_unique_ledgers_and_snapshot(evidence, fixed_clock):
    manager = WorkOrderManager(clock=fixed_clock)
    first = manager.handle(decision(evidence))["order"]
    second = manager.handle(decision(evidence, engine=2))["order"]
    assert first["work_order_id"] != second["work_order_id"]
    independent = WorkOrderManager(clock=fixed_clock)
    assert independent.handle(decision(evidence))["order"]["work_order_id"] != first["work_order_id"]
    snapshot = json.loads(json.dumps(manager.export_state()))
    restored = WorkOrderManager(clock=fixed_clock)
    restored.import_state(snapshot)
    assert restored.export_state() == snapshot
    assert restored.handle(decision(evidence, rul=10, cycle=2)) == manager.handle(decision(evidence, rul=10, cycle=2))


@pytest.mark.parametrize("corruption", ["counter", "version", "active_duplicate", "timestamp", "ledger"])
def test_snapshot_validation_atomic(evidence, fixed_clock, corruption):
    manager = WorkOrderManager(clock=fixed_clock)
    manager.handle(decision(evidence))
    before = manager.export_state()
    bad = deepcopy(before)
    order_id = next(iter(bad["orders"]))
    if corruption == "counter":
        bad["next_id"] = 1
    elif corruption == "version":
        bad["version"] = 99
    elif corruption == "timestamp":
        bad["orders"][order_id]["created_at"] = "not UTC"
    elif corruption == "ledger":
        bad["ledger_id"] = "invalid"
    else:
        copy_id = f"WO-{bad['ledger_id']}-000002"
        bad["orders"][copy_id] = {**deepcopy(bad["orders"][order_id]), "work_order_id": copy_id}
        bad["next_id"] = 3
    with pytest.raises(ValueError):
        manager.import_state(bad)
    assert manager.export_state() == before


def test_invalid_clock_does_not_consume_id(evidence):
    manager = WorkOrderManager(clock=lambda: "2026-10-22T12:00:00")
    before = manager.export_state()
    with pytest.raises(ValueError):
        manager.handle(decision(evidence))
    assert manager.export_state() == before
