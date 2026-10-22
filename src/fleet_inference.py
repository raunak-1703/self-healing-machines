"""One causal feature history feeding both frozen maintenance models."""

from collections.abc import Mapping
from copy import deepcopy
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.anomaly_inference import AnomalyPredictor
from src.data_validation import READINGS, SETTINGS, positive_integer
from src.feature_engineering import StreamingFeatures


class FleetPredictor:
    """Combined inference; exceptions consume no observation for that engine.

    The anomaly wrapper's standalone history stays empty. Only ``stream``
    receives updates. No fitting, target calculation or test labels are used.
    """

    def __init__(self, rul_model_path, anomaly_model_path):
        rul_path = Path(rul_model_path)
        anomaly_path = Path(anomaly_model_path)
        rul = joblib.load(rul_path)
        self.anomaly = AnomalyPredictor(anomaly_path)
        self.rul_model = rul["model"]
        self.rul_features = list(rul["feature_columns"])
        if (not self.rul_features or len(set(self.rul_features)) != len(self.rul_features)
                or list(self.rul_model.feature_names_in_) != self.rul_features):
            raise ValueError("RUL bundle feature order does not match its fitted model")
        config = self.anomaly.feature_config
        if rul["window"] != config["window"] or rul["fill_age"] != config["fill_age"]:
            raise ValueError("RUL and anomaly window/fill-age configurations differ")
        sensors = list(dict.fromkeys(list(rul["selected_sensors"]) + config["sensors"]))
        self.stream = StreamingFeatures(sensors, rul["window"], rul["fill_age"])
        self.feature_config = {
            "sensors": sensors.copy(), "window": self.stream.window,
            "fill_age": self.stream.fill_age,
        }
        self.required_readings = SETTINGS + sensors
        self.model_identity = {}
        for name, path in (("rul", rul_path), ("anomaly", anomaly_path)):
            with path.open("rb") as handle:
                self.model_identity[name] = hashlib.file_digest(handle, "sha256").hexdigest()
        self.rul_model_version = str(rul.get("model_version") or
            f"{rul.get('dataset', 'dataset')}-{rul.get('model_type', type(self.rul_model).__name__)}"
            f"-{rul.get('created_at', self.model_identity['rul'][:16])}")

    def predict(self, row):
        if not isinstance(row, Mapping):
            raise ValueError("Observation must be a mapping")
        engine = positive_integer(row.get("engine_id"), "engine_id")
        existed = engine in self.stream.state
        previous = deepcopy(self.stream.state.get(engine))
        try:
            generated = self.stream.update(row)  # Shared validation and a single update.
            record = {**row, **generated}
            # RUL uses raw setting columns. Normalize validator-rejected values
            # to missing for its saved imputer; keep valid settings unchanged.
            for setting in SETTINGS:
                if generated[f"{setting}_reason"] != "valid":
                    record[setting] = np.nan
            absent = set(self.rul_features) - record.keys()
            if absent:
                raise ValueError(f"Unavailable RUL feature schema: {sorted(absent)}")
            rul_input = pd.DataFrame([record], columns=self.rul_features)
            rul = float(self.rul_model.predict(rul_input)[0])
            if not np.isfinite(rul) or rul < 0:
                raise ValueError("Model produced an invalid RUL estimate")
            anomaly = self.anomaly.predict_features(record, feature_config=self.feature_config)
            if not np.isfinite(anomaly["anomaly_score"]):
                raise ValueError("Model produced a non-finite anomaly score")
            required_invalid = [c for c in self.required_readings if generated[f"{c}_missing"]]
            unavailable = [c for c in self.required_readings if generated[f"{c}_unavailable"]]
            quality = {
                "invalid_readings": {c: generated[f"{c}_reason"] for c in READINGS
                                     if generated[f"{c}_missing"]},
                "required_invalid_readings": required_invalid,
                "filled_readings": [c for c in self.required_readings if generated[f"{c}_filled"]],
                "unavailable_required_readings": unavailable,
                "required_reading_count": len(self.required_readings),
                "unavailable_required_fraction": len(unavailable) / len(self.required_readings),
                "rolling_ready": all(bool(generated[f"{s}_rolling_ready"]) for s in self.stream.sensors),
                "window_observations": len(self.stream.state[engine]["history"]),
                "missing_rul_inputs": int(rul_input.isna().sum().sum()),
                "missing_anomaly_inputs": anomaly["missing_model_inputs"],
            }
            return {
                "engine_id": int(engine), "cycle": int(self.stream.state[engine]["cycle"]),
                "predicted_rul": rul, "anomaly_score": float(anomaly["anomaly_score"]),
                "anomaly_flag": bool(anomaly["anomaly_flag"]),
                "anomaly_threshold": float(anomaly["threshold"]),
                "rul_model_version": self.rul_model_version,
                "anomaly_model_version": self.anomaly.model_version,
                "warmup_status": ("READY" if quality["window_observations"] >= self.stream.window
                                  else "WARMUP"),
                "data_quality_summary": quality,
                "interpretation": "uncertain RUL estimate and model-detected deviation; not certified safety",
            }
        except Exception:
            if existed:
                self.stream.state[engine] = previous
            else:
                self.stream.state.pop(engine, None)
            raise

    def reset(self, engine_id=None):
        self.stream.reset(engine_id)

    def export_state(self):
        return {"version": 1, "models": self.model_identity.copy(),
                "stream": self.stream.export_state()}

    def import_state(self, snapshot):
        if (not isinstance(snapshot, dict) or snapshot.get("version") != 1
                or snapshot.get("models") != self.model_identity):
            raise ValueError("Fleet snapshot version or model fingerprints do not match")
        # Existing import_state validates completely before replacing history.
        self.stream.import_state(snapshot.get("stream"))
