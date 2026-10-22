"""Small synthetic bundles for Milestone 5; no ignored artifacts required."""

from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.anomaly_inference import SCORE_CONVENTION
from src.data_validation import SCHEMA
from src.feature_engineering import batch_features


def raw_observation(engine=1, cycle=1, sensor=10.0):
    return {**dict.fromkeys(SCHEMA, 1.0), "engine_id": engine, "cycle": cycle, "sensor_2": sensor}


def inference_evidence(engine=1, cycle=1, rul=100., flag=False, warmup=False,
                       unavailable=0., invalid=False, ready=True):
    return {
        "engine_id": engine, "cycle": cycle, "predicted_rul": rul,
        "anomaly_score": .7 if flag else .4, "anomaly_flag": flag,
        "anomaly_threshold": .6, "rul_model_version": "toy-rul-v1",
        "anomaly_model_version": "toy-anomaly-v1",
        "warmup_status": "WARMUP" if warmup else "READY",
        "data_quality_summary": {
            "unavailable_required_fraction": unavailable,
            "rolling_ready": ready,
            "required_invalid_readings": ["sensor_2"] if invalid else [],
            "unavailable_required_readings": ["sensor_2"] if unavailable else [],
        },
    }


@pytest.fixture
def observation():
    return raw_observation


@pytest.fixture
def evidence():
    return inference_evidence


@pytest.fixture
def fixed_clock():
    return lambda: "2026-10-22T12:00:00+00:00"


@pytest.fixture
def model_factory(tmp_path):
    counter = 0

    def make(rul=100.):
        nonlocal counter
        counter += 1
        frame = pd.DataFrame([raw_observation(engine, cycle, 10 + engine + cycle / 10)
                              for engine in (1, 2) for cycle in range(1, 9)])
        features = batch_features(frame, ["sensor_2"], 3, 2)
        rul_features = ["sensor_2_rolling_mean", "cycle", "setting_1", "sensor_2_clean", "sensor_2_age"]
        anomaly_features = ["sensor_2_rolling_std", "sensor_2_rolling_mean"]
        rul_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("regressor", DummyRegressor(strategy="constant", constant=rul)),
        ]).fit(features[rul_features], np.ones(len(features)))
        anomaly_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("detector", IsolationForest(n_estimators=8, max_samples=16, random_state=42)),
        ]).fit(features[anomaly_features])
        common = {"selected_sensors": ["sensor_2"], "window": 3, "fill_age": 2}
        rul_bundle = {**common, "model": rul_model, "feature_columns": rul_features,
                      "model_version": "toy-rul-v1"}
        anomaly_bundle = {**common, "model": anomaly_model, "feature_columns": anomaly_features,
                          "model_version": "toy-anomaly-v1", "threshold": .6,
                          "score_convention": SCORE_CONVENTION,
                          "healthy_reference": {"fraction": .3}, "threshold_method": {"quantile": .99}}
        paths = (tmp_path / f"rul-{counter}.joblib", tmp_path / f"anomaly-{counter}.joblib")
        for bundle, path in zip((rul_bundle, anomaly_bundle), paths):
            joblib.dump(deepcopy(bundle), path)
        return paths

    return make


@pytest.fixture
def model_paths(model_factory):
    return model_factory()
