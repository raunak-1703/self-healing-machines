from numbers import Integral, Real

import numpy as np
import pandas as pd


SETTINGS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]

READINGS = SETTINGS + SENSORS
SCHEMA = ["engine_id", "cycle"] + READINGS


def positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")

    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be numeric")

    if not np.isfinite(value) or value <= 0 or value > 2**53 - 1:
        raise ValueError(f"{name} is outside the permitted range")

    if value != np.floor(value):
        raise ValueError(f"{name} must not contain a fractional part")

    return int(value)


def validate_config(window, fill_age):
    if (
        isinstance(window, (bool, np.bool_))
        or not isinstance(window, Integral)
        or window < 1
    ):
        raise ValueError("window must be a positive integer")

    if (
        isinstance(fill_age, (bool, np.bool_))
        or not isinstance(fill_age, Integral)
        or fill_age < 0
    ):
        raise ValueError("fill_age must be a nonnegative integer")


def validate_record(row, previous_cycle=None):
    if len(row) != len(SCHEMA) or set(row) != set(SCHEMA):
        raise ValueError(
            "Record must have exactly the documented schema"
        )

    engine = positive_integer(row["engine_id"], "engine_id")
    cycle = positive_integer(row["cycle"], "cycle")

    if previous_cycle is not None:
        if cycle <= previous_cycle:
            raise ValueError(
                "Duplicate or late event: cycle must increase"
            )

        if cycle != previous_cycle + 1:
            raise ValueError(
                "Cycle gap: reset explicitly or supply missing events"
            )

    values = {}
    reasons = {}

    for column in READINGS:
        value = row[column]

        if value is None or value is pd.NA:
            reason = "missing"

        elif isinstance(value, (bool, np.bool_)):
            reason = "nonnumeric"

        elif not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            reason = "nonnumeric"

        elif np.isnan(value):
            reason = "missing"

        elif not np.isfinite(value):
            reason = "infinite"

        else:
            reason = "valid"

        reasons[column] = reason
        values[column] = (
            float(value) if reason == "valid" else np.nan
        )

    return engine, cycle, values, reasons


def validate_frame(data):
    if (
        not data.columns.is_unique
        or len(data.columns) != len(SCHEMA)
        or set(data.columns) != set(SCHEMA)
    ):
        raise ValueError(
            "DataFrame must contain exactly the documented schema"
        )

    if not data.index.is_unique:
        raise ValueError(
            "Index must be unique to preserve row identity"
        )

    previous = {}

    counts = {
        column: dict.fromkeys(
            ["missing", "nonnumeric", "infinite"], 0
        )
        for column in READINGS
    }

    for row in data.to_dict("records"):
        engine = positive_integer(
            row["engine_id"], "engine_id"
        )

        engine, cycle, _, reasons = validate_record(
            row,
            previous.get(engine)
        )

        previous[engine] = cycle

        for column, reason in reasons.items():
            if reason != "valid":
                counts[column][reason] += 1

    return pd.DataFrame.from_dict(
        counts,
        orient="index"
    ).rename_axis("column")