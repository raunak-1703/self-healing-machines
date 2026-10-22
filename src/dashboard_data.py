"""FD001 historical replay inputs; no labels, fitting or Streamlit dependency."""

import hashlib
from pathlib import Path

import pandas as pd

from src.data_validation import SCHEMA, positive_integer, validate_frame


DATASETS = {
    "FD001_TRAIN": {"filename": "train_FD001.txt", "label": "FD001 training trajectories",
                    "description": "Historical run-to-failure journeys for a complete degradation demonstration. Some engines were used to fit the models; this replay is not an independent performance evaluation."},
    "FD001_TEST": {"filename": "test_FD001.txt", "label": "FD001 test trajectories",
                   "description": "Historical truncated journeys; recordings may end before a maintenance threshold is reached. No official RUL labels are loaded."},
}


def prepare_observations(frame):
    """Sort deterministically, then reuse strict schema/chronology validation."""
    if (not isinstance(frame, pd.DataFrame) or frame.empty
            or not frame.columns.is_unique or frame.columns.tolist() != SCHEMA):
        raise ValueError("Expected a nonempty FD001 DataFrame with the shared 26-column SCHEMA")
    result = frame.copy(deep=True)
    # Validate identifiers before sorting; do not silently cast fractions/bools.
    for column in ("engine_id", "cycle"):
        result[column] = [positive_integer(v, column) for v in result[column]]
    result = result.sort_values(["engine_id", "cycle"], kind="stable").reset_index(drop=True)
    validate_frame(result)
    return result


def load_fd001(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing historical FD001 file: {path}. Place the NASA file in data/raw/ or set FLEET_DATA_DIR.")
    try:
        frame = pd.read_csv(path, sep=r"\s+", header=None)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError(f"Cannot parse FD001 observations: {error}") from error
    if frame.shape[1] != len(SCHEMA):
        raise ValueError(f"FD001 needs {len(SCHEMA)} columns; found {frame.shape[1]}")
    frame.columns = SCHEMA
    return prepare_observations(frame)


def dataset_fingerprint(frame):
    """Identity covers all sorted observations, not just engine IDs or filename."""
    values = pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
    return hashlib.sha256(values).hexdigest()
