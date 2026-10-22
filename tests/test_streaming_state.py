import json
import copy

import pytest

from src.data_validation import SCHEMA
from src.feature_engineering import StreamingFeatures


def make_row(engine_id, cycle, sensor_2):
    row = dict.fromkeys(SCHEMA, 1.0)
    row["engine_id"] = engine_id
    row["cycle"] = cycle
    row["sensor_2"] = sensor_2
    return row


def test_state_export_is_json_serializable():
    stream = StreamingFeatures(
        sensors=["sensor_2"],
        window=3,
        fill_age=1,
    )

    stream.update(make_row(7, 1, 10.0))
    stream.update(make_row(7, 2, 20.0))

    snapshot = stream.export_state()

    encoded = json.dumps(snapshot)
    decoded = json.loads(encoded)

    assert isinstance(decoded, dict)


def test_restored_state_matches_uninterrupted_stream():
    original = StreamingFeatures(
        sensors=["sensor_2"],
        window=3,
        fill_age=1,
    )

    for cycle, value in enumerate([10.0, 20.0, 30.0], start=1):
        original.update(make_row(7, cycle, value))

    snapshot = json.loads(json.dumps(original.export_state()))

    restored = StreamingFeatures(
        sensors=["sensor_2"],
        window=3,
        fill_age=1,
    )

    restored.import_state(snapshot)

    original_next = original.update(make_row(7, 4, 40.0))
    restored_next = restored.update(make_row(7, 4, 40.0))

    assert original_next == restored_next


def test_incompatible_window_is_rejected():
    original = StreamingFeatures(
        sensors=["sensor_2"],
        window=3,
        fill_age=1,
    )

    original.update(make_row(7, 1, 10.0))
    snapshot = original.export_state()

    incompatible = StreamingFeatures(
        sensors=["sensor_2"],
        window=5,
        fill_age=1,
    )

    with pytest.raises(ValueError):
        incompatible.import_state(snapshot)


@pytest.mark.parametrize(
    "corruption",
    [
        "wrong_version",
        "wrong_sensors",
        "invalid_engine_id",
        "invalid_history",
    ],
)
def test_corrupted_state_is_rejected(corruption):
    stream = StreamingFeatures(
        sensors=["sensor_2"],
        window=3,
        fill_age=1,
    )

    stream.update(make_row(7, 1, 10.0))

    snapshot = copy.deepcopy(stream.export_state())

    if corruption == "wrong_version":
        snapshot["version"] = 999

    elif corruption == "wrong_sensors":
        snapshot["config"]["sensors"] = ["sensor_3"]

    elif corruption == "invalid_engine_id":
        snapshot["engines"]["7"]["cycle"] = -1

    elif corruption == "invalid_history":
        snapshot["engines"]["7"]["history"] = "corrupted"

    restored = StreamingFeatures(
        sensors=["sensor_2"],
        window=3,
        fill_age=1,
    )

    with pytest.raises(ValueError):
        restored.import_state(snapshot)