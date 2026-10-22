"""Causal Isolation Forest inference; flags are deviations, not fault diagnoses."""

from collections.abc import Mapping
from copy import deepcopy
from numbers import Real
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_validation import positive_integer, validate_config
from src.feature_engineering import StreamingFeatures


SCORE_CONVENTION = "negative_score_samples; larger_is_more_anomalous"


class AnomalyPredictor:
    """Load a trusted local bundle and keep independent per-engine histories.

    ``predict`` owns a standalone stream. ``predict_features`` is stateless:
    a combined-model caller can validate/update one shared StreamingFeatures
    instance and pass the resulting row here and to the fitted RUL pipeline.
    Both methods flag scores greater than or equal to the saved threshold.
    """

    def __init__(self, model_path):
        bundle = joblib.load(Path(model_path))
        required = {
            "model", "feature_columns", "selected_sensors", "window",
            "fill_age", "threshold", "score_convention", "model_version",
            "healthy_reference", "threshold_method",
        }
        if not isinstance(bundle, dict) or not required <= bundle.keys():
            raise ValueError("Incomplete anomaly model bundle")
        if bundle["score_convention"] != SCORE_CONVENTION:
            raise ValueError("Unsupported anomaly score convention")
        threshold = bundle["threshold"]
        if (isinstance(threshold, (bool, np.bool_))
                or not isinstance(threshold, Real) or not np.isfinite(threshold)):
            raise ValueError("threshold must be a finite number")
        if not isinstance(bundle["model_version"], str) or not bundle["model_version"]:
            raise ValueError("model_version must be a nonempty string")

        self.stream = StreamingFeatures(
            bundle["selected_sensors"], bundle["window"], bundle["fill_age"]
        )
        columns = bundle["feature_columns"]
        allowed = {
            f"{sensor}_{suffix}"
            for sensor in self.stream.sensors
            for suffix in ("clean", "rolling_mean", "rolling_std")
        }
        if (not isinstance(columns, list) or not columns
                or not all(isinstance(c, str) for c in columns)
                or len(set(columns)) != len(columns)
                or not set(columns) <= allowed):
            raise ValueError("Invalid sensor feature schema in anomaly bundle")
        self.model = bundle["model"]
        if not callable(getattr(self.model, "score_samples", None)):
            raise ValueError("Anomaly model must implement score_samples")
        names = getattr(self.model, "feature_names_in_", None)
        if names is None or list(names) != columns:
            raise ValueError("Saved feature order does not match the fitted model")
        self.feature_columns = columns.copy()
        self.threshold = float(threshold)
        self.model_version = bundle["model_version"]
        self.metadata = deepcopy({
            key: bundle[key] for key in (
                "model_version", "healthy_reference", "threshold_method",
                "score_convention",
            )
        })

    @property
    def feature_config(self):
        """Configuration required of a shared feature producer."""
        return {
            "sensors": self.stream.sensors.copy(),
            "window": self.stream.window,
            "fill_age": self.stream.fill_age,
        }

    def predict_features(self, row, *, feature_config):
        """Score a validated, engineered row without consuming stream state.

        The caller owns validation, ordering, and atomic state recovery for
        combined models. Extra sensors are allowed, but window/fill policy
        must match. Explicit NaN/None/NA values use the saved median imputer;
        absent feature keys and invalid engineered values raise errors.
        """
        expected = self.feature_config
        if not isinstance(feature_config, Mapping):
            raise ValueError("Shared feature configuration must be a mapping")
        validate_config(feature_config.get("window"), feature_config.get("fill_age"))
        sensors = feature_config.get("sensors")
        if (not isinstance(sensors, (list, tuple, set))
                or not all(isinstance(s, str) for s in sensors)
                or feature_config.get("window") != expected["window"]
                or feature_config.get("fill_age") != expected["fill_age"]
                or not set(expected["sensors"]) <= set(sensors)):
            raise ValueError("Shared feature configuration does not match the model")
        if not isinstance(row, Mapping):
            raise ValueError("Engineered observation must be a mapping")
        engine = positive_integer(row.get("engine_id"), "engine_id")
        cycle = positive_integer(row.get("cycle"), "cycle")
        missing_keys = set(self.feature_columns) - row.keys()
        if missing_keys:
            raise ValueError(f"Missing engineered features: {sorted(missing_keys)}")
        values = {}
        for name in self.feature_columns:
            value = row[name]
            if value is None or value is pd.NA:
                value = np.nan
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, Real) or np.isinf(value)):
                raise ValueError(f"Engineered feature {name} must be numeric or NaN")
            values[name] = float(value)
        model_input = pd.DataFrame([values], columns=self.feature_columns)
        score = float(-self.model.score_samples(model_input)[0])
        if not np.isfinite(score):
            raise ValueError("Model produced a non-finite anomaly score")
        return {
            "engine_id": engine,
            "cycle": cycle,
            "anomaly_score": score,
            "anomaly_flag": bool(score >= self.threshold),
            "threshold": self.threshold,
            "model_version": self.model_version,
            "score_convention": SCORE_CONVENTION,
            "missing_model_inputs": int(model_input.isna().sum().sum()),
            "interpretation": "model-detected deviation, not a confirmed physical fault",
        }

    def predict(self, row):
        """Validate and score one observation, rolling back on any failure."""
        if not isinstance(row, Mapping):
            raise ValueError("Observation must be a mapping")
        engine = positive_integer(row.get("engine_id"), "engine_id")
        had_state = engine in self.stream.state
        previous = deepcopy(self.stream.state.get(engine))
        try:
            features = self.stream.update(row)
            return self.predict_features(
                {**row, **features}, feature_config=self.feature_config
            )
        except Exception:
            if had_state:
                self.stream.state[engine] = previous
            else:
                self.stream.state.pop(engine, None)
            raise

    def reset(self, engine_id=None):
        self.stream.reset(engine_id)

    def export_state(self):
        """JSON-safe history; persist separately from the fitted model."""
        return {
            "model_version": self.model_version,
            "feature_columns": self.feature_columns.copy(),
            "stream": self.stream.export_state(),
        }

    def import_state(self, snapshot):
        """Restore compatible history; malformed snapshots leave state intact."""
        if (not isinstance(snapshot, dict)
                or snapshot.get("model_version") != self.model_version
                or snapshot.get("feature_columns") != self.feature_columns):
            raise ValueError("Anomaly state metadata does not match the model")
        self.stream.import_state(snapshot.get("stream"))
