"""Small fitted fixtures exercise inference without FD001 or saved binaries."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.anomaly_inference import AnomalyPredictor, SCORE_CONVENTION
from src.data_validation import SCHEMA
from src.feature_engineering import StreamingFeatures, batch_features


def make_row(engine=1, cycle=1, value=10.0):
    row = dict.fromkeys(SCHEMA, 1.0)
    row.update(engine_id=engine, cycle=cycle, sensor_2=value)
    return row


@pytest.fixture
def model_path(tmp_path):
    training = pd.DataFrame([
        make_row(engine, cycle, 10 + cycle / 10 + engine / 100)
        for engine in range(1, 5) for cycle in range(1, 9)
    ])
    features = batch_features(training, ["sensor_2"], window=3, fill_age=2)
    columns = ["sensor_2_rolling_std", "sensor_2_clean", "sensor_2_rolling_mean"]
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("detector", IsolationForest(n_estimators=12, max_samples=16, random_state=42)),
    ]).fit(features[columns])
    bundle = {
        "model": model, "feature_columns": columns,
        "selected_sensors": ["sensor_2"], "window": 3, "fill_age": 2,
        "threshold": .60, "score_convention": SCORE_CONVENTION,
        "model_version": "synthetic-v1", "healthy_reference": {"fraction": .20},
        "threshold_method": {"quantile": .99},
    }
    path = tmp_path / "anomaly.joblib"
    joblib.dump(bundle, path)
    return path


def test_loading_metadata_and_deterministic_predictions(model_path):
    first = AnomalyPredictor(model_path)
    second = AnomalyPredictor(model_path)
    assert first.feature_config == {"sensors": ["sensor_2"], "window": 3, "fill_age": 2}
    assert first.metadata["healthy_reference"] == {"fraction": .20}
    for cycle in range(1, 5):
        result = first.predict(make_row(cycle=cycle))
        assert result == second.predict(make_row(cycle=cycle))
        assert result["engine_id"] == 1 and result["cycle"] == cycle
        assert result["model_version"] == "synthetic-v1"
        assert result["score_convention"] == SCORE_CONVENTION
        assert isinstance(result["anomaly_flag"], bool)
        assert np.isfinite(result["anomaly_score"])


def test_saved_feature_order_and_score_sign(model_path, monkeypatch):
    predictor = AnomalyPredictor(model_path)
    observed = []

    def score(frame):
        observed.append(frame.copy())
        return np.array([-.7])

    monkeypatch.setattr(predictor.model, "score_samples", score)
    features = {**make_row(), **StreamingFeatures(["sensor_2"], 3, 2).update(make_row())}
    result = predictor.predict_features(dict(reversed(list(features.items()))),
                                        feature_config=predictor.feature_config)
    assert observed[0].columns.tolist() == predictor.feature_columns
    assert observed[0].iloc[0].tolist() == [0., 10., 10.]
    assert result["anomaly_score"] == .7
    assert predictor.stream.state == {}


@pytest.mark.parametrize("score,expected", [(.59, False), (.60, True), (.61, True)])
def test_threshold_boundary(model_path, monkeypatch, score, expected):
    predictor = AnomalyPredictor(model_path)
    monkeypatch.setattr(predictor.model, "score_samples", lambda X: np.array([-score]))
    assert predictor.predict(make_row())["anomaly_flag"] is expected


@pytest.mark.parametrize("unavailable", [None, pd.NA, np.nan, np.inf, "broken", True])
def test_missing_sensor_repair_expiry_and_imputation(model_path, unavailable):
    predictor = AnomalyPredictor(model_path)
    predictor.predict(make_row(cycle=1, value=10.))
    predictor.predict(make_row(cycle=2, value=11.))
    for cycle in range(3, 8):
        result = predictor.predict(make_row(cycle=cycle, value=unavailable))
        assert np.isfinite(result["anomaly_score"])
    assert result["missing_model_inputs"] == 3
    assert np.isnan(predictor.stream.state[1]["history"][-1]["values"]["sensor_2"])


def test_all_missing_first_observation(model_path):
    predictor = AnomalyPredictor(model_path)
    row = dict.fromkeys(SCHEMA, None)
    row.update(engine_id=1, cycle=1)
    result = predictor.predict(row)
    assert np.isfinite(result["anomaly_score"])
    assert result["missing_model_inputs"] == 3


def test_engines_are_independent_and_reset(model_path):
    predictor = AnomalyPredictor(model_path)
    standalone = AnomalyPredictor(model_path)
    for cycle in range(1, 5):
        assert predictor.predict(make_row(1, cycle, 10 + cycle)) == standalone.predict(make_row(1, cycle, 10 + cycle))
        predictor.predict(make_row(2, cycle, 100 + cycle))
    predictor.reset(1)
    assert set(predictor.stream.state) == {2}
    assert predictor.predict(make_row()) == AnomalyPredictor(model_path).predict(make_row())
    predictor.reset()
    assert predictor.stream.state == {}


@pytest.mark.parametrize("mutation", [
    {"engine_id": True}, {"engine_id": []}, {"cycle": 1.5},
    {"cycle": 0}, {"extra": 1},
])
def test_invalid_raw_inputs_preserve_state(model_path, mutation):
    predictor = AnomalyPredictor(model_path)
    predictor.predict(make_row())
    before = predictor.export_state()
    with pytest.raises(ValueError):
        predictor.predict({**make_row(cycle=2), **mutation})
    assert predictor.export_state() == before


def test_invalid_schema_gap_duplicate_and_mapping(model_path):
    predictor = AnomalyPredictor(model_path)
    predictor.predict(make_row())
    before = predictor.export_state()
    missing_key = make_row(cycle=2)
    del missing_key["sensor_3"]
    for row in (missing_key, make_row(cycle=1), make_row(cycle=3), None):
        with pytest.raises(ValueError):
            predictor.predict(row)
        assert predictor.export_state() == before


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("failure", ["raise", "nan"])
def test_failed_prediction_rolls_back_and_can_retry(model_path, monkeypatch, existing, failure):
    predictor = AnomalyPredictor(model_path)
    predictor.predict(make_row(2))  # Other engine must remain intact.
    if existing:
        predictor.predict(make_row())
    before = predictor.export_state()
    real_score = predictor.model.score_samples

    def broken_score(X):
        if failure == "raise":
            raise RuntimeError("simulated failure")
        return np.array([np.nan])

    monkeypatch.setattr(predictor.model, "score_samples", broken_score)
    row = make_row(cycle=2 if existing else 1)
    with pytest.raises((ValueError, RuntimeError)):
        predictor.predict(row)
    assert predictor.export_state() == before
    monkeypatch.setattr(predictor.model, "score_samples", real_score)
    assert np.isfinite(predictor.predict(row)["anomaly_score"])


def test_restore_json_state_and_reject_corruption_atomically(model_path):
    predictor = AnomalyPredictor(model_path)
    for cycle in range(1, 5):
        predictor.predict(make_row(cycle=cycle))
    snapshot = json.loads(json.dumps(predictor.export_state()))
    restored = AnomalyPredictor(model_path)
    restored.import_state(snapshot)
    assert restored.predict(make_row(cycle=5)) == predictor.predict(make_row(cycle=5))
    before = restored.export_state()
    for kind in ("version", "stream"):
        broken = json.loads(json.dumps(snapshot))
        if kind == "version":
            broken["model_version"] = "incompatible"
        else:
            broken["stream"]["engines"]["1"]["cycle"] = -1
        with pytest.raises(ValueError):
            restored.import_state(broken)
        assert restored.export_state() == before


def test_batch_stream_shared_parity_with_interleaving_and_missing_values(model_path):
    raw = pd.DataFrame([
        make_row(engine, cycle, np.nan if cycle >= 3 else 10 * engine + cycle)
        for cycle in range(1, 8) for engine in (1, 2)
    ])
    batch = batch_features(raw, ["sensor_2"], 3, 2)
    standalone = AnomalyPredictor(model_path)
    shared = AnomalyPredictor(model_path)
    # A superset producer is compatible with later RUL integration.
    stream = StreamingFeatures(["sensor_2", "sensor_3"], 3, 2)
    config = {"sensors": stream.sensors, "window": 3, "fill_age": 2}
    expected = -standalone.model.score_samples(batch[standalone.feature_columns])
    for i, row in enumerate(raw.to_dict("records")):
        result = standalone.predict(row)
        merged = {**row, **stream.update(row)}
        shared_result = shared.predict_features(merged, feature_config=config)
        assert shared_result == result
        assert result["anomaly_score"] == pytest.approx(expected[i], abs=1e-12)
    assert shared.stream.state == {}


@pytest.mark.parametrize("bad", ["feature_missing", "infinite", "string", "window", "fill_age", "sensors", "sensors_none"])
def test_shared_features_reject_invalid_values_or_configuration(model_path, bad):
    predictor = AnomalyPredictor(model_path)
    merged = {**make_row(), **StreamingFeatures(["sensor_2"], 3, 2).update(make_row())}
    config = predictor.feature_config
    if bad == "feature_missing":
        del merged[predictor.feature_columns[0]]
    elif bad in ("infinite", "string"):
        merged[predictor.feature_columns[0]] = np.inf if bad == "infinite" else "broken"
    elif bad == "sensors_none":
        config["sensors"] = None
    else:
        config[bad] = [] if bad == "sensors" else 99
    with pytest.raises(ValueError):
        predictor.predict_features(merged, feature_config=config)
    assert predictor.stream.state == {}


def test_future_observations_do_not_change_prior_scores(model_path):
    predictor = AnomalyPredictor(model_path)
    raw = pd.DataFrame([make_row(cycle=c, value=10 + c / 10) for c in range(1, 6)])
    changed = raw.copy()
    changed.loc[4, "sensor_2"] = 1e6
    first = batch_features(raw, ["sensor_2"], 3, 2)
    second = batch_features(changed, ["sensor_2"], 3, 2)
    scores = -predictor.model.score_samples(first[predictor.feature_columns])
    changed_scores = -predictor.model.score_samples(second[predictor.feature_columns])
    np.testing.assert_allclose(scores[:4], changed_scores[:4], rtol=0, atol=0)


@pytest.mark.parametrize("bad", ["missing_key", "score_direction", "threshold", "feature_order", "age_feature"])
def test_invalid_bundle_fails_clearly(model_path, bad):
    bundle = joblib.load(model_path)
    if bad == "missing_key":
        del bundle["threshold"]
    elif bad == "score_direction":
        bundle["score_convention"] = "opposite"
    elif bad == "threshold":
        bundle["threshold"] = np.nan
    elif bad == "feature_order":
        bundle["feature_columns"] = list(reversed(bundle["feature_columns"]))
    else:
        bundle["feature_columns"][0] = "cycle"
    joblib.dump(bundle, model_path)
    with pytest.raises(ValueError):
        AnomalyPredictor(model_path)
