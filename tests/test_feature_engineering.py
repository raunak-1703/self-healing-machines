import numpy as np
import pytest

from src.data_validation import SCHEMA
from src.feature_engineering import StreamingFeatures


def make_row(engine_id, cycle, sensor_2):
    row = dict.fromkeys(SCHEMA, 1.0)
    row["engine_id"] = engine_id
    row["cycle"] = cycle
    row["sensor_2"] = sensor_2
    return row


def test_rolling_statistics():
    stream = StreamingFeatures(
        sensors=["sensor_2"],
        window=3,
        fill_age=1,
    )

    readings = [1.0, 3.0, 5.0, 7.0]

    outputs = [
        stream.update(make_row(1, cycle, value))
        for cycle, value in enumerate(readings, start=1)
    ]

    # At cycle 3, the window contains [1, 3, 5]
    assert outputs[2]["sensor_2_rolling_mean"] == pytest.approx(3.0)

    assert outputs[2]["sensor_2_rolling_std"] == pytest.approx(
        np.std([1.0, 3.0, 5.0], ddof=0)
    )

    assert outputs[2]["sensor_2_rolling_count"] == 3
    assert outputs[2]["sensor_2_rolling_observed_count"] == 3
    assert outputs[2]["sensor_2_rolling_ready"] == 1

    # At cycle 4, the window moves to [3, 5, 7]
    assert outputs[3]["sensor_2_rolling_mean"] == pytest.approx(5.0)


def test_bounded_forward_fill():
    stream = StreamingFeatures(
        sensors=["sensor_2"],
        window=3,
        fill_age=2,
    )

    readings = [10.0, np.nan, np.nan, np.nan, 20.0]

    outputs = [
        stream.update(make_row(1, cycle, value))
        for cycle, value in enumerate(readings, start=1)
    ]

    cleaned = [out["sensor_2_clean"] for out in outputs]

    assert cleaned[:3] == [10.0, 10.0, 10.0]
    assert np.isnan(cleaned[3])
    assert cleaned[4] == 20.0

    assert outputs[1]["sensor_2_filled"] == 1
    assert outputs[2]["sensor_2_filled"] == 1
    assert outputs[3]["sensor_2_filled"] == 0

    assert outputs[2]["sensor_2_rolling_count"] == 3
    assert outputs[2]["sensor_2_rolling_observed_count"] == 1
    assert outputs[2]["sensor_2_rolling_ready"] == 1

def test_interleaved_engines_are_independent():
    stream = StreamingFeatures(
        sensors=["sensor_2"],
        window=3,
        fill_age=1,
    )

    stream.update(make_row(1, 1, 10.0))
    stream.update(make_row(2, 1, 100.0))

    stream.update(make_row(1, 2, 20.0))
    stream.update(make_row(2, 2, 200.0))

    engine_1 = stream.update(make_row(1, 3, 30.0))
    engine_2 = stream.update(make_row(2, 3, 300.0))

    assert engine_1["sensor_2_rolling_mean"] == pytest.approx(20.0)
    assert engine_2["sensor_2_rolling_mean"] == pytest.approx(200.0)

    assert engine_1["sensor_2_rolling_count"] == 3
    assert engine_2["sensor_2_rolling_count"] == 3


def test_future_readings_do_not_change_past_features():
    original = StreamingFeatures(
        sensors=["sensor_2"],
        window=3,
        fill_age=1,
    )

    modified = StreamingFeatures(
        sensors=["sensor_2"],
        window=3,
        fill_age=1,
    )

    # Identical observations for cycles 1, 2 and 3
    for cycle, value in enumerate([10.0, 20.0, 30.0], start=1):
        past_original = original.update(make_row(1, cycle, value))
        past_modified = modified.update(make_row(1, cycle, value))

    # Change only the FUTURE observation at cycle 4
    future_original = original.update(make_row(1, 4, 40.0))
    future_modified = modified.update(make_row(1, 4, 4000.0))

    # Past features must remain identical
    assert past_original == past_modified

    # Future features should reflect the changed reading
    assert future_original["sensor_2_rolling_mean"] != (
        future_modified["sensor_2_rolling_mean"]
    )