import pandas as pd
import pytest

from src.dashboard_controller import DashboardController
from src.dashboard_inputs import ManualAnalysis, csv_template, parse_csv, parse_manual, predictions_csv, upload_id
from src.maintenance_system import MaintenanceSystem


def test_csv_header_order_validation_and_template(observation):
    frame = pd.DataFrame([observation(5, 2), observation(3, 1), observation(5, 1)])
    payload = frame[list(reversed(frame.columns))].to_csv(index=False).encode()
    result = parse_csv(payload)
    assert result[["engine_id", "cycle"]].values.tolist() == [[3, 1], [5, 1], [5, 2]]
    assert len(csv_template().strip().split(",")) == 26
    assert upload_id(payload) == upload_id(payload)
    assert upload_id(payload) != upload_id(payload + b"\n")


@pytest.mark.parametrize("kind", ["label", "missing", "duplicate_header", "gap", "duplicate_reading", "empty", "encoding"])
def test_bad_csv_rejected(observation, kind):
    frame = pd.DataFrame([observation(), observation(cycle=2)])
    if kind == "label":
        frame["RUL"] = [10, 9]
    elif kind == "missing":
        frame = frame.drop(columns="sensor_21")
    elif kind == "gap":
        frame.loc[1, "cycle"] = 3
    elif kind == "duplicate_reading":
        frame.loc[1, "cycle"] = 1
    payload = frame.to_csv(index=False).encode()
    if kind == "duplicate_header":
        payload = payload.replace(b"sensor_21", b"sensor_20")
    elif kind == "empty":
        payload = b""
    elif kind == "encoding":
        payload = b"\xff\xfe\x80"
    with pytest.raises(ValueError):
        parse_csv(payload)


def test_manual_validation_missing_values_and_expected_number(model_factory, observation, fixed_clock):
    paths = model_factory(rul=20)
    manual = ManualAnalysis(lambda: MaintenanceSystem(*paths, clock=fixed_clock))
    values = {k: str(v) for k, v in observation(3).items()}
    first = manual.submit(values)
    assert first["order_event"] == "CREATED"
    assert manual.next_cycle(3) == 2
    with pytest.raises(ValueError, match="reading 2 next"):
        manual.submit(values)
    assert len(manual.history) == 1 and len(manual.orders()) == 1
    values["cycle"] = "2"
    values["sensor_2"] = ""
    second = manual.submit(values)
    assert second["observation"]["sensor_2"] is None
    assert "sensor_2" in second["inference"]["data_quality_summary"]["required_invalid_readings"]
    assert len(manual.orders()) == 1
    assert "estimated_cycles_remaining" in predictions_csv(manual)
    manual.reset()
    assert manual.engines == [] and manual.history == [] and manual.orders() == []


@pytest.mark.parametrize("field,value", [("cycle", "1.5"), ("engine_id", "0"), ("sensor_3", "broken")])
def test_manual_invalid_fields_do_not_become_measurements(observation, field, value):
    values = {**observation(), field: value}
    with pytest.raises(ValueError):
        parse_manual(values)


def test_sources_with_same_engine_ids_have_separate_histories(model_paths, observation):
    factory = lambda: MaintenanceSystem(*model_paths)
    frame = pd.DataFrame([observation(3)])
    demo = DashboardController(frame, "FD001_TRAIN", [3], factory)
    payload = frame.to_csv(index=False).encode()
    upload = DashboardController(parse_csv(payload), upload_id(payload), [3], factory)
    manual = ManualAnalysis(factory)
    manual.submit(observation(3))
    assert demo.processed_count == upload.processed_count == 0
    demo.next_tick(); upload.next_tick()
    assert demo.system is not upload.system and upload.system is not manual.system


def test_guided_progression_consumes_every_reading_and_stops_on_real_backend_changes(model_paths, observation, monkeypatch):
    frame = pd.DataFrame([observation(3, cycle) for cycle in range(1, 7)])
    controller = DashboardController(frame, "FD001_TRAIN", [3], lambda: MaintenanceSystem(*model_paths))
    def predict(inputs):
        cycle = int(inputs["cycle"].iloc[0])
        return [100 if cycle == 1 else 50 if cycle == 2 else 25 if cycle == 3 else 12]
    monkeypatch.setattr(controller.system.fleet.rul_model, "predict", predict)
    # Keep anomaly evidence neutral in this deterministic threshold test.
    monkeypatch.setattr(controller.system.fleet.anomaly.model, "score_samples", lambda X: [-.4])
    controller.next_tick()
    watch = controller.continue_to_change()
    assert watch["event"]["triage"]["severity"] == "WATCH" and controller.tick == 2
    high = controller.continue_to_change()
    assert high["event"]["order_event"] == "CREATED" and controller.tick == 3
    order_id = controller.orders()[0]["work_order_id"]
    urgent = controller.continue_to_change()
    assert urgent["event"]["order_event"] == "ESCALATED" and controller.tick == 4
    assert controller.orders()[0]["work_order_id"] == order_id
    assert controller.continue_to_change()["completed"]
    assert [r["inference"]["cycle"] for r in controller.history] == [1, 2, 3, 4, 5, 6]


def test_guided_bounded_pause_and_failed_reading_retry(model_paths, observation, monkeypatch):
    frame = pd.DataFrame([observation(3, cycle) for cycle in range(1, 7)])
    controller = DashboardController(frame, "FD001_TRAIN", [3], lambda: MaintenanceSystem(*model_paths))
    monkeypatch.setattr(controller.system.fleet.anomaly.model, "score_samples", lambda X: [-.4])
    outcome = controller.continue_to_change(max_readings=2)
    assert outcome["bounded_pause"] and controller.processed_count == 2
    process = controller.system.process
    monkeypatch.setattr(controller.system, "process", lambda row: (_ for _ in ()).throw(RuntimeError("failed")))
    with pytest.raises(RuntimeError):
        controller.continue_to_change(max_readings=2)
    assert controller.processed_count == 2
    monkeypatch.setattr(controller.system, "process", process)
    controller.continue_to_change(max_readings=2)
    assert [r["inference"]["cycle"] for r in controller.history] == [1, 2, 3, 4]


def test_manual_failure_after_backend_mutation_rolls_back_and_retries(model_factory, observation, monkeypatch):
    paths = model_factory(rul=20)
    manual = ManualAnalysis(lambda: MaintenanceSystem(*paths))
    original = manual.system.process
    before = manual.system.export_state()

    def fail(row):
        original(row)
        raise RuntimeError("wrapper failed after creating an order")

    monkeypatch.setattr(manual.system, "process", fail)
    with pytest.raises(RuntimeError):
        manual.submit(observation(3))
    assert manual.system.export_state() == before and manual.history == []
    monkeypatch.setattr(manual.system, "process", original)
    assert manual.submit(observation(3))["order_event"] == "CREATED"
    assert len(manual.orders()) == 1
