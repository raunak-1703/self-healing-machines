from copy import deepcopy
import json

import pandas as pd
import pytest

from src.dashboard_controller import DashboardController
from src.maintenance_system import MaintenanceSystem


@pytest.fixture
def replay(observation):
    # Engine IDs remain source IDs. Engine 3 completes before Engine 5.
    return pd.DataFrame([observation(5, 3), observation(3, 1), observation(5, 1),
                         observation(3, 2), observation(5, 2)])


@pytest.fixture
def controller(model_factory, replay, fixed_clock):
    paths = model_factory(rul=20)
    return DashboardController(replay, "FD001_TRAIN", [5, 3],
        lambda: MaintenanceSystem(*paths, clock=fixed_clock))


def test_unprocessed_tick_order_completion_and_no_duplicates(controller):
    assert controller.engines == [3, 5]
    assert controller.engine_summary().severity.tolist() == ["UNPROCESSED", "UNPROCESSED"]
    assert controller.metrics()["NORMAL"] == 0
    assert controller.metrics()["processed"] == 0
    assert controller.next_tick() == 2
    assert [(h["inference"]["engine_id"], h["inference"]["cycle"]) for h in controller.history] == [(3, 1), (5, 1)]
    assert controller.next_tick() == 2
    assert controller.engine_summary().replay_status.tolist() == ["COMPLETED", "ACTIVE"]
    assert controller.next_tick() == 1
    assert controller.completed and controller.next_tick() == 0
    assert controller.processed_count == 5 and controller.tick == 3
    assert controller.metrics()["HIGH"] == 2 and controller.metrics()["active_orders"] == 2
    assert len(controller.history) == 5
    assert controller.advance(2) == 0


def test_failure_rolls_back_entire_tick_then_retry(controller, monkeypatch):
    original = controller.system.process
    before = controller.export_state()

    def fail_second(row):
        result = original(row)
        if row["engine_id"] == 5:
            raise RuntimeError("second engine failed after mutation")
        return result

    monkeypatch.setattr(controller.system, "process", fail_second)
    with pytest.raises(RuntimeError):
        controller.next_tick()
    assert controller.export_state() == before
    assert "no engine was skipped" in controller.last_error
    monkeypatch.setattr(controller.system, "process", original)
    assert controller.next_tick() == 2
    assert len(controller.orders()) == 2
    assert controller.cursors == {3: 1, 5: 1}


def test_chunk_failure_keeps_prior_committed_tick(controller, monkeypatch):
    original = controller.system.process

    def fail_cycle_two(row):
        if row["engine_id"] == 5 and row["cycle"] == 2:
            raise RuntimeError("temporarily unavailable")
        return original(row)

    monkeypatch.setattr(controller.system, "process", fail_cycle_two)
    with pytest.raises(RuntimeError):
        controller.advance(3)
    assert controller.cursors == {3: 1, 5: 1} and controller.tick == 1
    monkeypatch.setattr(controller.system, "process", original)
    assert controller.advance(3) == 3
    assert controller.completed


def test_chunks_target_progress_and_bounds(controller):
    progress = []
    assert controller.advance(3, target_cycle=1, on_progress=lambda done, total: progress.append((done, total))) == 2
    assert progress == [(1, 3)]
    assert controller.next_tick(target_cycle=1) == 0
    assert controller.cursors == {3: 1, 5: 1}
    for ticks in (0, -1, 1.5, True, 51):
        with pytest.raises(ValueError):
            controller.advance(ticks)
    assert controller.cursors == {3: 1, 5: 1}


def test_work_order_api_actions_and_summary_independent_of_latest_event(controller):
    controller.next_tick()
    order = controller.orders()[0]
    with pytest.raises(ValueError):
        controller.acknowledge(order["work_order_id"], "")
    controller.acknowledge(order["work_order_id"], "Reviewed evidence")
    summary = controller.engine_summary().set_index("engine_id")
    assert summary.loc[3, "active_order_status"] == "ACKNOWLEDGED"
    controller.next_tick()
    assert controller.engine_summary().set_index("engine_id").loc[3, "last_order_event"] == "UNCHANGED"
    controller.close(order["work_order_id"], "Review complete")
    assert controller.engine_summary().set_index("engine_id").loc[3, "active_order_status"] == "NONE"
    assert controller.orders()[0]["status"] == "CLOSED"
    assert controller.metrics()["HIGH"] == 2  # Closure does not change model severity.


def test_reset_source_switch_and_session_isolation(controller, replay):
    controller.next_tick()
    controller.reset()
    assert controller.history == [] and controller.latest == {}
    assert controller.orders() == [] and controller.processed_count == 0
    controller.configure(replay, "FD001_TEST", [5])
    assert controller.dataset_id == "FD001_TEST" and controller.engines == [5]
    assert controller.processed_count == 0 and controller.orders() == []
    other = DashboardController(replay, "FD001_TEST", [5], controller._system_factory)
    controller.next_tick()
    assert other.processed_count == 0 and other.orders() == []
    assert controller.orders()[0]["work_order_id"] != other.system.work_orders.ledger_id


def test_snapshot_portable_restore_and_exact_continuation(controller, replay):
    controller.next_tick()
    controller.acknowledge(controller.orders()[0]["work_order_id"], "Reviewed")
    snapshot = json.loads(json.dumps(controller.export_state(), allow_nan=False))
    other = DashboardController(replay, "FD001_TRAIN", [3, 5], controller._system_factory)
    other.import_state(snapshot)
    assert other.engine_summary().equals(controller.engine_summary())
    assert other.orders() == controller.orders()
    assert other.advance(3) == controller.advance(3) == 3
    assert other.export_state() == controller.export_state()


@pytest.mark.parametrize("kind", ["source", "selection", "fingerprint", "cursor", "history", "backend", "severity", "fields", "nonfinite", "order_id"])
def test_malformed_snapshot_import_is_atomic(controller, kind):
    controller.next_tick()
    before = controller.export_state()
    bad = deepcopy(before)
    if kind == "source":
        bad["dataset_id"] = "FD001_TEST"
    elif kind == "selection":
        bad["engines"] = [5]
    elif kind == "fingerprint":
        bad["fingerprint"] = "different"
    elif kind == "cursor":
        bad["cursors"]["3"] = 2
    elif kind == "history":
        bad["history"][0]["observation"]["sensor_2"] = 999
    elif kind == "severity":
        bad["history"][0]["triage"]["severity"] = "CRITICAL"
    elif kind == "fields":
        del bad["history"][0]["inference"]["predicted_rul"]
        del bad["history"][0]["triage"]["evidence"]["predicted_rul"]
    elif kind == "nonfinite":
        bad["history"][0]["inference"]["anomaly_score"] = float("nan")
    elif kind == "order_id":
        bad["history"][0]["work_order_id"] = "unknown"
    else:
        bad["backend"]["fleet"]["models"]["rul"] = "different"
    with pytest.raises(ValueError):
        controller.import_state(bad)
    assert controller.export_state() == before


def test_failed_configuration_preserves_run(controller, replay, monkeypatch):
    controller.next_tick()
    before = controller.export_state()
    with pytest.raises(ValueError):
        controller.configure(replay, "FD001_TEST", [999])
    assert controller.export_state() == before

    def broken_factory():
        raise RuntimeError("model file absent")

    monkeypatch.setattr(controller, "_system_factory", broken_factory)
    with pytest.raises(RuntimeError):
        controller.reset()
    assert controller.export_state() == before
