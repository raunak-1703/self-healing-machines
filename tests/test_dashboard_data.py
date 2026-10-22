import pandas as pd
import pytest

from src.dashboard_data import dataset_fingerprint, load_fd001, prepare_observations
from src.data_validation import SCHEMA


def test_loading_sorted_ids_and_fingerprint(tmp_path, observation):
    raw = pd.DataFrame([observation(5, 2), observation(3, 1), observation(5, 1)])
    path = tmp_path / "train_FD001.txt"
    raw[SCHEMA].to_csv(path, sep=" ", header=False, index=False)
    result = load_fd001(path)
    assert result[["engine_id", "cycle"]].values.tolist() == [[3, 1], [5, 1], [5, 2]]
    assert result.columns.tolist() == SCHEMA
    assert dataset_fingerprint(result) == dataset_fingerprint(prepare_observations(raw))
    changed = result.copy()
    changed.loc[0, "sensor_2"] = 200
    assert dataset_fingerprint(changed) != dataset_fingerprint(result)


@pytest.mark.parametrize("kind", ["empty", "width", "duplicate", "gap", "fraction", "bool", "extra", "columns"])
def test_malformed_frames_rejected(observation, kind):
    frame = pd.DataFrame([observation(), observation(cycle=2)])
    if kind == "empty":
        frame = frame.iloc[:0]
    elif kind == "width":
        frame = frame.drop(columns="sensor_21")
    elif kind == "duplicate":
        frame.loc[1, "cycle"] = 1
    elif kind == "gap":
        frame.loc[1, "cycle"] = 3
    elif kind == "fraction":
        frame["engine_id"] = [1.5, 1.5]
    elif kind == "bool":
        frame["engine_id"] = [True, True]
    elif kind == "extra":
        frame["RUL"] = 10
    else:
        frame.columns = [*frame.columns[:-1], "sensor_1"]
    with pytest.raises(ValueError):
        prepare_observations(frame)


@pytest.mark.parametrize("content", ["", "1 2 3\n", "1 2\n1 2 3\n"])
def test_bad_files_fail_actionably(tmp_path, content):
    path = tmp_path / "bad.txt"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_fd001(path)
    with pytest.raises(FileNotFoundError, match="FLEET_DATA_DIR"):
        load_fd001(tmp_path / "absent.txt")


def test_sensor_unavailability_is_retained_for_backend(observation):
    frame = pd.DataFrame([observation(sensor=None)])
    result = prepare_observations(frame)
    assert result.loc[0, "sensor_2"] is None
    assert frame.equals(pd.DataFrame([observation(sensor=None)]))
