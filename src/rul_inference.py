from pathlib import Path
from copy import deepcopy

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import StreamingFeatures


class RULPredictor:
    def __init__(self, model_path):
        # Load the saved model bundle
        model_path = Path(model_path)
        bundle = joblib.load(model_path)

        self.model = bundle["model"]
        self.feature_columns = bundle["feature_columns"]

        # Create a streaming processor using saved settings
        self.stream = StreamingFeatures(
            sensors=bundle["selected_sensors"],
            window=bundle["window"],
            fill_age=bundle["fill_age"],
        )

    def predict(self, row):
        # Identify the engine being processed
        engine_id = row.get("engine_id")

        # Save this engine's previous state only
        had_previous_state = engine_id in self.stream.state

        previous_state = (
            deepcopy(self.stream.state[engine_id])
            if had_previous_state
            else None
        )

        try:
            # Generate streaming features
            features = self.stream.update(row)

            # Construct model input in the saved feature order
            model_record = {
                **row,
                **features,
            }

            X_single = pd.DataFrame(
                [model_record],
                columns=self.feature_columns,
            )

            # Predict remaining useful life
            prediction = self.model.predict(X_single)[0]

            if not np.isfinite(prediction):
                raise ValueError(
                    "Model produced a non-finite RUL prediction"
                )

            return float(prediction)

        except Exception:
            # Restore only the affected engine's state
            if had_previous_state:
                self.stream.state[engine_id] = previous_state
            else:
                self.stream.state.pop(engine_id, None)

            raise

    def reset(self, engine_id=None):
        self.stream.reset(engine_id)