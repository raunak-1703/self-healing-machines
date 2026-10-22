
import pytest
import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.data_validation import SCHEMA
from src.rul_inference import RULPredictor


@pytest.fixture
def model_path(tmp_path):
    """Create a temporary trained model for inference testing."""

    feature_columns = [
        "cycle",
        "sensor_2_clean",
        "sensor_2_rolling_mean",
    ]

    X = pd.DataFrame({
        "cycle": [1, 2, 3],
        "sensor_2_clean": [10.0, 11.0, 12.0],
        "sensor_2_rolling_mean": [10.0, 10.5, 11.0],
    })

    y = [100.0, 99.0, 98.0]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("regressor", DummyRegressor(strategy="mean")),
    ])

    model.fit(X, y)

    bundle = {
        "model": model,
        "feature_columns": feature_columns,
        "selected_sensors": ["sensor_2"],
        "window": 3,
        "fill_age": 2,
    }

    path = tmp_path / "test_rul_model.joblib"
    joblib.dump(bundle, path)

    return path


def make_row(engine_id, cycle, sensor_2):
    """Create a valid 26-column synthetic engine observation."""

    row = dict.fromkeys(SCHEMA, 1.0)
    row["engine_id"] = engine_id
    row["cycle"] = cycle
    row["sensor_2"] = sensor_2

    return row


def test_predict_single_engine_observation(model_path):
    predictor = RULPredictor(model_path)

    row = make_row(
        engine_id=1,
        cycle=1,
        sensor_2=642.5,
    )

    prediction = predictor.predict(row)

    assert isinstance(prediction, float)
    assert np.isfinite(prediction)
    assert prediction >= 0


def test_multiple_engines_remain_independent(model_path):
    predictor = RULPredictor(model_path)

    observations = [
        (1, 1, 642.0),
        (2, 1, 650.0),
        (1, 2, 643.0),
        (2, 2, 651.0),
        (1, 3, 644.0),
        (2, 3, 652.0),
    ]

    for engine_id, cycle, sensor_value in observations:
        prediction = predictor.predict(
            make_row(engine_id, cycle, sensor_value)
        )

        assert np.isfinite(prediction)

    # Confirm separate engine histories
    assert predictor.stream.state[1]["cycle"] == 3
    assert predictor.stream.state[2]["cycle"] == 3

    # Engine 1 cannot submit the same cycle again
    with pytest.raises(ValueError):
        predictor.predict(make_row(1, 3, 645.0))

    # Engine 2 should continue normally
    next_prediction = predictor.predict(
        make_row(2, 4, 653.0)
    )

    assert np.isfinite(next_prediction)


def test_missing_sensor_after_fill_expires(model_path):
    predictor = RULPredictor(model_path)

    # Genuine readings at cycles 1 and 2
    predictor.predict(make_row(7, 1, 642.0))
    predictor.predict(make_row(7, 2, 643.0))

    # Sensor becomes unavailable
    predictor.predict(make_row(7, 3, np.nan))
    predictor.predict(make_row(7, 4, np.nan))

    # Forward filling must expire at cycle 5
    prediction = predictor.predict(
        make_row(7, 5, np.nan)
    )

    assert np.isfinite(prediction)

    # Verify latest accepted cycle
    assert predictor.stream.state[7]["cycle"] == 5

    # Verify the last repaired sensor value is unavailable
    latest = predictor.stream.state[7]["history"][-1]

    assert np.isnan(latest["values"]["sensor_2"])

    print("Expired forward-fill prediction:", round(prediction, 2))

def test_feature_column_order_is_preserved(model_path):
    predictor = RULPredictor(model_path)

    prediction = predictor.predict(
        make_row(1, 1, 642.5)
    )

    # Confirm the model expects the saved feature order
    expected_columns = [
        "cycle",
        "sensor_2_clean",
        "sensor_2_rolling_mean",
    ]

    actual_columns = (
        predictor.model.feature_names_in_.tolist()
    )

    assert predictor.feature_columns == expected_columns
    assert actual_columns == expected_columns
    assert np.isfinite(prediction)    

def test_failed_prediction_does_not_advance_engine_state(
    model_path, monkeypatch
):
    predictor = RULPredictor(model_path)

    row = make_row(7, 1, 642.5)

    # Simulate a failure inside the ML model
    def broken_predict(X):
        raise RuntimeError("Simulated model failure")

    monkeypatch.setattr(
        predictor.model,
        "predict",
        broken_predict,
    )

    with pytest.raises(RuntimeError, match="Simulated model failure"):
        predictor.predict(row)

    # Failed prediction must not consume cycle 1
    assert 7 not in predictor.stream.state

def test_retry_after_failed_prediction(model_path, monkeypatch):
    predictor = RULPredictor(model_path)

    row = make_row(7, 1, 642.5)

    # Save the real prediction method
    original_predict = predictor.model.predict

    # Simulate an ML model failure
    def broken_predict(X):
        raise RuntimeError("Temporary model failure")

    monkeypatch.setattr(
        predictor.model,
        "predict",
        broken_predict,
    )

    # First attempt should fail
    with pytest.raises(RuntimeError, match="Temporary model failure"):
        predictor.predict(row)

    # Engine state must remain unchanged
    assert 7 not in predictor.stream.state

    # Restore normal ML prediction
    monkeypatch.setattr(
        predictor.model,
        "predict",
        original_predict,
    )

    # Retry the exact same observation
    prediction = predictor.predict(row)

    assert np.isfinite(prediction)
    assert predictor.stream.state[7]["cycle"] == 1    