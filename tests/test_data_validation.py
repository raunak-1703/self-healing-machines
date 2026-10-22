import numpy as np
import pandas as pd
import pytest

from src.data_validation import (
    SCHEMA,
    validate_record,
    validate_frame,
)


def make_row(engine_id=1, cycle=1, sensor_2=100.0):
    row = dict.fromkeys(SCHEMA, 1.0)
    row["engine_id"] = engine_id
    row["cycle"] = cycle
    row["sensor_2"] = sensor_2
    return row


def test_valid_record():
    row = make_row()

    engine, cycle, values, reasons = validate_record(row)

    assert engine == 1
    assert cycle == 1
    assert values["sensor_2"] == 100.0
    assert reasons["sensor_2"] == "valid"


def test_missing_sensor():
    row = make_row(sensor_2=np.nan)

    _, _, values, reasons = validate_record(row)

    assert np.isnan(values["sensor_2"])
    assert reasons["sensor_2"] == "missing"


def test_duplicate_cycle_rejected():
    row = make_row(cycle=5)

    with pytest.raises(ValueError):
        validate_record(row, previous_cycle=5)


def test_cycle_gap_rejected():
    row = make_row(cycle=7)

    with pytest.raises(ValueError):
        validate_record(row, previous_cycle=5)


@pytest.mark.parametrize(
    "reading, expected_reason",
    [
        (None, "missing"),
        (pd.NA, "missing"),
        (np.nan, "missing"),
        (np.inf, "infinite"),
        (-np.inf, "infinite"),
        ("broken", "nonnumeric"),
        ("642.5", "nonnumeric"),
        (True, "nonnumeric"),
    ],
)
def test_sensor_quality_classification(reading, expected_reason):
    row = make_row(sensor_2=reading)

    _, _, values, reasons = validate_record(row)

    assert reasons["sensor_2"] == expected_reason
    assert np.isnan(values["sensor_2"])


def test_dataframe_quality_counts():
    data = pd.DataFrame([
        make_row(cycle=1, sensor_2=100.0),
        make_row(cycle=2, sensor_2=None),
        make_row(cycle=3, sensor_2=np.inf),
    ])

    quality = validate_frame(data)

    assert quality.loc["sensor_2", "missing"] == 1
    assert quality.loc["sensor_2", "infinite"] == 1
    assert quality.loc["sensor_2", "nonnumeric"] == 0


def test_dataframe_duplicate_index_rejected():
    data = pd.DataFrame([
        make_row(cycle=1),
        make_row(cycle=2),
    ])

    data.index = [0, 0]

    with pytest.raises(ValueError):
        validate_frame(data)