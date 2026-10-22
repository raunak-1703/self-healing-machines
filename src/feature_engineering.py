from collections import deque

import numpy as np
import pandas as pd

from src.data_validation import (
    SCHEMA,
    READINGS,
    SENSORS,
    positive_integer,
    validate_config,
    validate_record,
    validate_frame,
)

class StreamingFeatures:
    def __init__(self, sensors, window=5, fill_age=2):
        validate_config(window, fill_age)

        self.sensors = list(sensors)

        if (
            not self.sensors
            or len(set(self.sensors)) != len(self.sensors)
            or not set(self.sensors) <= set(SENSORS)
        ):
            raise ValueError(
                "sensors must be a nonempty unique subset "
                "of the documented sensors"
            )

        self.window = window
        self.fill_age = fill_age
        self.state = {}

    def reset(self, engine=None):
        if engine is None:
            self.state.clear()
        else:
            self.state.pop(
                positive_integer(engine, "engine_id"),
                None
            )

    def export_state(self):
        engines = {}

        for engine_id, engine_state in self.state.items():
            engines[str(engine_id)] = {
                "cycle": engine_state["cycle"],

                "last_valid": {
                    column: [cycle, float(value)]
                    for column, (cycle, value)
                    in engine_state["last_valid"].items()
                },

                "history": [
                    {
                        "values": {
                            column: (
                                float(value)
                                if np.isfinite(value)
                                else None
                            )
                            for column, value
                            in record["values"].items()
                        },
                        "observed": dict(record["observed"])
                    }
                    for record in engine_state["history"]
                ]
            }

        return {
            "version": 1,
            "config": {
                "sensors": self.sensors.copy(),
                "window": self.window,
                "fill_age": self.fill_age
            },
            "engines": engines
        }

    def import_state(self, snapshot):
        if not isinstance(snapshot, dict):
            raise ValueError("Snapshot must be a dictionary")

        if snapshot.get("version") != 1:
            raise ValueError("Unsupported snapshot version")

        expected_config = {
            "sensors": self.sensors,
            "window": self.window,
            "fill_age": self.fill_age
        }

        if snapshot.get("config") != expected_config:
            raise ValueError("Snapshot configuration does not match")

        engines = snapshot.get("engines")

        if not isinstance(engines, dict):
            raise ValueError("Snapshot engines must be a dictionary")

        restored = {}

        for engine_key, saved in engines.items():
            if not isinstance(engine_key, str) or not engine_key.isdecimal():
                raise ValueError("Invalid saved engine ID")

            engine = positive_integer(int(engine_key), "engine_id")

            if str(engine) != engine_key or not isinstance(saved, dict):
                raise ValueError("Invalid engine state")

            cycle = positive_integer(saved.get("cycle"), "cycle")
            saved_last_valid = saved.get("last_valid")
            saved_history = saved.get("history")

            if not isinstance(saved_last_valid, dict):
                raise ValueError("Invalid last-valid readings")

            if not isinstance(saved_history, list):
                raise ValueError("Invalid history")

            if not 1 <= len(saved_history) <= self.window:
                raise ValueError("Invalid history length")

            if not set(saved_last_valid) <= set(READINGS):
                raise ValueError("Unknown measurement in last-valid state")

            last_valid = {}

            for column, observation in saved_last_valid.items():
                if not isinstance(observation, list) or len(observation) != 2:
                    raise ValueError("Invalid last-valid entry")

                valid_cycle = positive_integer(
                    observation[0], "last_valid_cycle"
                )

                value = observation[1]

                if (
                    valid_cycle > cycle
                    or isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value)
                ):
                    raise ValueError("Invalid last-valid observation")

                last_valid[column] = (valid_cycle, float(value))

            history = deque(maxlen=self.window)

            for record in saved_history:
                if not isinstance(record, dict) or set(record) != {"values", "observed"}:
                    raise ValueError("Invalid history record")

                values = record["values"]
                observed = record["observed"]

                if (
                    not isinstance(values, dict)
                    or not isinstance(observed, dict)
                    or set(values) != set(READINGS)
                    or set(observed) != set(READINGS)
                ):
                    raise ValueError("Invalid history measurement schema")

                restored_values = {}

                for column in READINGS:
                    value = values[column]

                    if value is None:
                        restored_values[column] = np.nan
                    elif (
                        isinstance(value, (bool, np.bool_))
                        or not isinstance(value, (int, float, np.integer, np.floating))
                        or not np.isfinite(value)
                    ):
                        raise ValueError("Invalid saved sensor value")
                    else:
                        restored_values[column] = float(value)

                    if not isinstance(observed[column], (bool, np.bool_)):
                        raise ValueError("Invalid observation flag")

                    if observed[column] and not np.isfinite(restored_values[column]):
                        raise ValueError("Observed readings must be finite")

                history.append({
                    "values": restored_values,
                    "observed": dict(observed)
                })

            restored[engine] = {
                "cycle": cycle,
                "last_valid": last_valid,
                "history": history
            }

        # Change the stored state only after validation succeeds.
        self.state = restored

    def update(self, row):
        engine = positive_integer(
            row.get("engine_id"),
            "engine_id"
        )

        old = self.state.get(engine)

        engine, cycle, values, reasons = validate_record(
            row,
            None if old is None else old["cycle"]
        )

        last_valid = (
            {} if old is None
            else old["last_valid"].copy()
        )

        history = deque(
            [] if old is None else old["history"],
            maxlen=self.window
        )

        repaired = {}
        output = {}

        for column in READINGS:
            value = values[column]
            missing = reasons[column] != "valid"

            if not missing:
                last_valid[column] = (cycle, value)

            last = last_valid.get(column)

            age = (
                np.nan if last is None
                else cycle - last[0]
            )

            filled = (
                missing
                and last is not None
                and age <= self.fill_age
            )

            repaired[column] = (
                last[1] if filled else value
            )

            output.update({
                f"{column}_clean": repaired[column],
                f"{column}_missing": int(missing),
                f"{column}_reason": reasons[column],
                f"{column}_age": age,
                f"{column}_filled": int(filled),
                f"{column}_unavailable": int(
                    not np.isfinite(repaired[column])
                )
            })

        history.append({
            "values": repaired,
            "observed": {
                column: reasons[column] == "valid"
                for column in READINGS
            }
        })

        for sensor in self.sensors:
            values_in_window = np.array(
                [
                    record["values"][sensor]
                    for record in history
                ],
                dtype=float
            )

            observed_count = sum(
                record["observed"][sensor]
                for record in history
            )

            available = values_in_window[
                np.isfinite(values_in_window)
            ]

            output.update({
                f"{sensor}_rolling_mean": (
                    float(available.mean())
                    if len(available) else np.nan
                ),
                f"{sensor}_rolling_std": (
                    float(available.std(ddof=0))
                    if len(available) else np.nan
                ),
                f"{sensor}_rolling_count": len(available),
                f"{sensor}_rolling_observed_count": observed_count,
                f"{sensor}_rolling_ready": int(
                    len(available) == self.window
                )
            })

        self.state[engine] = {
            "cycle": cycle,
            "last_valid": last_valid,
            "history": history
        }

        return output

def batch_features(data, sensors, window=5, fill_age=2):
    validate_frame(data)

    stream = StreamingFeatures(
        sensors,
        window,
        fill_age
    )

    outputs = [
        stream.update(row)
        for row in data.to_dict("records")
    ]

    if not outputs:
        quality_suffixes = [
            "clean", "missing", "reason",
            "age", "filled", "unavailable"
        ]

        rolling_suffixes = [
            "rolling_mean", "rolling_std",
            "rolling_count", "rolling_observed_count",
            "rolling_ready"
        ]

        columns = [
            f"{column}_{suffix}"
            for column in READINGS
            for suffix in quality_suffixes
        ]

        columns += [
            f"{sensor}_{suffix}"
            for sensor in stream.sensors
            for suffix in rolling_suffixes
        ]

        generated = pd.DataFrame(
            index=data.index,
            columns=columns
        )

    else:
        generated = pd.DataFrame(
            outputs,
            index=data.index
        )

    return pd.concat(
        [data.copy(), generated],
        axis=1
    )
