import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import batch_features
from src.fleet_inference import FleetPredictor


def test_one_update_order_quality_and_versions(model_paths, observation, monkeypatch):
    fleet = FleetPredictor(*model_paths)
    update = fleet.stream.update
    calls, model_frames = [], []

    def tracked_update(row):
        calls.append(row)
        return update(row)

    real_predict = fleet.rul_model.predict

    def tracked_predict(frame):
        model_frames.append(frame.copy())
        return real_predict(frame)

    monkeypatch.setattr(fleet.stream, "update", tracked_update)
    monkeypatch.setattr(fleet.rul_model, "predict", tracked_predict)
    result = fleet.predict(observation(cycle=30))  # Start mid-life; history still warms up.
    assert len(calls) == 1
    assert model_frames[0].columns.tolist() == fleet.rul_features
    assert result["warmup_status"] == "WARMUP"
    assert result["data_quality_summary"]["window_observations"] == 1
    assert result["rul_model_version"] == "toy-rul-v1"
    assert result["anomaly_model_version"] == "toy-anomaly-v1"
    assert fleet.anomaly.stream.state == {}
    json.dumps(result, allow_nan=False)


def test_interleaved_batch_parity_and_readiness(model_paths, observation):
    fleet = FleetPredictor(*model_paths)
    rows = [observation(engine, cycle, 10 * engine + cycle)
            for cycle in range(1, 5) for engine in (1, 2)]
    frame = pd.DataFrame(rows)
    features = batch_features(frame, fleet.stream.sensors, 3, 2)
    expected_rul = fleet.rul_model.predict(features[fleet.rul_features])
    expected_scores = -fleet.anomaly.model.score_samples(features[fleet.anomaly.feature_columns])
    result = [fleet.predict(row) for row in rows]
    np.testing.assert_allclose([r["predicted_rul"] for r in result], expected_rul)
    np.testing.assert_allclose([r["anomaly_score"] for r in result], expected_scores, atol=1e-12)
    assert result[-1]["warmup_status"] == "READY"
    assert result[-1]["data_quality_summary"]["rolling_ready"] is True
    assert set(fleet.stream.state) == {1, 2}


@pytest.mark.parametrize("value", [None, np.nan, np.inf, "broken", True])
def test_missing_sensor_and_rejected_settings_are_reported(model_paths, observation, value):
    fleet = FleetPredictor(*model_paths)
    fleet.predict(observation())
    for cycle in range(2, 7):
        row = observation(cycle=cycle, sensor=value)
        row["setting_1"] = value
        result = fleet.predict(row)
    quality = result["data_quality_summary"]
    assert "sensor_2" in quality["unavailable_required_readings"]
    assert "setting_1" in quality["invalid_readings"]
    assert quality["missing_rul_inputs"] > 0
    assert quality["rolling_ready"] is False
    assert np.isfinite(result["predicted_rul"])


@pytest.mark.parametrize("model", ["rul", "anomaly"])
@pytest.mark.parametrize("failure", ["raise", "nan"])
@pytest.mark.parametrize("prior", [False, True])
def test_failure_rolls_back_only_affected_engine(model_paths, observation, monkeypatch, model, failure, prior):
    fleet = FleetPredictor(*model_paths)
    fleet.predict(observation(engine=2))
    if prior:
        fleet.predict(observation())
    before = fleet.export_state()
    target = fleet.rul_model if model == "rul" else fleet.anomaly.model
    method = "predict" if model == "rul" else "score_samples"
    original = getattr(target, method)

    def broken(X):
        if failure == "raise":
            raise RuntimeError("test failure")
        return np.array([np.nan])

    monkeypatch.setattr(target, method, broken)
    row = observation(cycle=2 if prior else 1)
    with pytest.raises((ValueError, RuntimeError)):
        fleet.predict(row)
    assert fleet.export_state() == before
    monkeypatch.setattr(target, method, original)
    assert np.isfinite(fleet.predict(row)["predicted_rul"])


def test_chronology_reset_and_snapshot(model_paths, observation):
    fleet = FleetPredictor(*model_paths)
    fleet.predict(observation())
    before = fleet.export_state()
    for cycle in (1, 3):
        with pytest.raises(ValueError):
            fleet.predict(observation(cycle=cycle))
        assert fleet.export_state() == before
    restored = FleetPredictor(*model_paths)
    restored.import_state(json.loads(json.dumps(before)))
    assert restored.predict(observation(cycle=2)) == fleet.predict(observation(cycle=2))
    bad = restored.export_state()
    bad["models"]["rul"] = "different"
    before = restored.export_state()
    with pytest.raises(ValueError):
        restored.import_state(bad)
    assert restored.export_state() == before
    restored.reset(1)
    assert restored.stream.state == {}


def test_incompatible_model_configuration_and_feature_order(model_paths):
    rul = joblib.load(model_paths[0])
    rul["window"] = 4
    joblib.dump(rul, model_paths[0])
    with pytest.raises(ValueError, match="configurations differ"):
        FleetPredictor(*model_paths)
    rul["window"] = 3
    rul["feature_columns"].reverse()
    joblib.dump(rul, model_paths[0])
    with pytest.raises(ValueError, match="feature order"):
        FleetPredictor(*model_paths)
