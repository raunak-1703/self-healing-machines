from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.maintenance_system import MaintenanceSystem
from src.triage_agent import TriagePolicy


@pytest.mark.parametrize("stage", ["rul", "anomaly", "triage", "order_after_write"])
def test_transaction_rolls_back_all_state_and_retry_creates_one_order(
        model_factory, observation, fixed_clock, monkeypatch, stage):
    paths = model_factory(rul=20)
    system = MaintenanceSystem(*paths, clock=fixed_clock)
    system.process(observation(engine=2))
    before = system.export_state()
    target, method = {
        "rul": (system.fleet.rul_model, "predict"),
        "anomaly": (system.fleet.anomaly.model, "score_samples"),
        "triage": (system.triage, "evaluate"),
        "order_after_write": (system.work_orders, "handle"),
    }[stage]
    original = getattr(target, method)

    def fail(*args, **kwargs):
        if stage in ("triage", "order_after_write"):
            original(*args, **kwargs)  # Deliberately fail after state mutation.
        raise RuntimeError("injected pipeline failure")

    monkeypatch.setattr(target, method, fail)
    with pytest.raises(RuntimeError):
        system.process(observation())
    assert system.export_state() == before
    monkeypatch.setattr(target, method, original)
    result = system.process(observation())
    assert result["work_order"]["event"] == "CREATED"
    assert len(system.work_orders.orders) == 2  # One for each independent engine.
    snapshot = system.export_state()
    with pytest.raises(ValueError):
        system.process(observation())  # Successful observation replay is rejected.
    assert system.export_state() == snapshot


def test_snapshot_replay_dedup_escalation_and_reset(model_factory, observation, fixed_clock, monkeypatch):
    paths = model_factory(rul=20)
    first = MaintenanceSystem(*paths, clock=fixed_clock)
    first.process(observation())
    first.process(observation(engine=2))
    snapshot = json.loads(json.dumps(first.export_state(), allow_nan=False))
    restored = MaintenanceSystem(*paths, clock=fixed_clock)
    restored.import_state(snapshot)
    assert restored.process(observation(cycle=2)) == first.process(observation(cycle=2))
    for system in (first, restored):
        monkeypatch.setattr(system.fleet.rul_model, "predict", lambda X: np.array([10.]))
    a = first.process(observation(cycle=3))
    b = restored.process(observation(cycle=3))
    assert a == b
    assert a["work_order"]["event"] == "ESCALATED"
    assert a["work_order"]["order"]["severity"] == "CRITICAL"
    before_orders = restored.work_orders.export_state()
    restored.reset(1)
    assert 1 not in restored.triage.state and 2 in restored.triage.state
    assert restored.work_orders.export_state() == before_orders
    # Restarted telemetry still deduplicates the existing draft.
    assert restored.process(observation())["work_order"]["event"] == "UNCHANGED"


@pytest.mark.parametrize("part", ["model", "policy", "order", "alignment", "stream"])
def test_import_rejects_incompatible_or_partial_state_atomically(model_paths, observation, fixed_clock, part):
    system = MaintenanceSystem(*model_paths, clock=fixed_clock)
    system.process(observation())
    before = system.export_state()
    bad = deepcopy(before)
    if part == "model":
        bad["fleet"]["models"]["rul"] = "different"
    elif part == "policy":
        bad["triage"]["policy"]["critical_rul"] = 12
    elif part == "order":
        bad["work_orders"]["next_id"] = 0
    elif part == "alignment":
        bad["triage"]["engines"]["1"]["cycle"] = 2
    else:
        bad["fleet"]["stream"]["engines"]["1"]["history"] = []
    with pytest.raises(ValueError):
        system.import_state(bad)
    assert system.export_state() == before


def test_insufficient_data_task_without_fake_normal(model_paths, observation, fixed_clock):
    system = MaintenanceSystem(*model_paths, clock=fixed_clock)
    row = dict.fromkeys(observation(), None)
    row.update(engine_id=1, cycle=1)
    result = system.process(row)
    assert result["triage"]["severity"] == "WATCH"
    assert result["triage"]["decision_status"] == "INSUFFICIENT_DATA"
    assert result["work_order"]["order"]["kind"] == "TELEMETRY_INSPECTION"
    json.dumps(system.export_state(), allow_nan=False)


def test_custom_policy_compatibility(model_paths, observation):
    system = MaintenanceSystem(*model_paths, triage_policy=TriagePolicy(critical_rul=10))
    system.process(observation())
    other = MaintenanceSystem(*model_paths)
    with pytest.raises(ValueError):
        other.import_state(system.export_state())


def test_demo_missing_data_fails_with_actionable_message(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/demo_maintenance_flow.py"
    result = subprocess.run([sys.executable, str(script), "--data", str(tmp_path / "absent.txt")],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 2
    assert "Missing local input(s)" in result.stderr
    assert "--rul-model" in result.stderr and "No models are trained" in result.stderr


def test_demo_refuses_to_overwrite_protected_inputs(tmp_path, model_paths):
    script = Path(__file__).resolve().parents[1] / "scripts/demo_maintenance_flow.py"
    data = tmp_path / "data.txt"
    data.write_text("not read: output validation must run first")
    original = model_paths[0].read_bytes()
    result = subprocess.run([sys.executable, str(script), "--data", str(data),
        "--rul-model", str(model_paths[0]), "--anomaly-model", str(model_paths[1]),
        "--output", str(model_paths[0])], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2
    assert "must not overwrite" in result.stderr
    assert model_paths[0].read_bytes() == original
