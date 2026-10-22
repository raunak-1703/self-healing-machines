"""Input adapters for manual and CSV analysis; all decisions stay in the backend."""

from copy import deepcopy
import csv
import hashlib
from io import StringIO

import pandas as pd

from src.dashboard_controller import json_value
from src.dashboard_data import prepare_observations
from src.data_validation import SCHEMA, positive_integer


MAX_CSV_ROWS = 5000
MAX_CSV_BYTES = 5_000_000


def csv_template(example=None):
    """Header-only template, or clearly identified genuine historical rows."""
    frame = example[SCHEMA] if example is not None else pd.DataFrame(columns=SCHEMA)
    return frame.to_csv(index=False)


def parse_csv(payload):
    if not isinstance(payload, bytes) or not payload or len(payload) > MAX_CSV_BYTES:
        raise ValueError("Choose a nonempty CSV file smaller than 5 MB.")
    try:
        text = payload.decode("utf-8-sig")
        header = next(csv.reader(StringIO(text)))
        if len(header) != len(set(header)) or set(header) != set(SCHEMA):
            raise ValueError("The CSV must have exactly the 26 column names in the downloadable template; remove labels such as RUL.")
        frame = pd.read_csv(StringIO(text), nrows=MAX_CSV_ROWS + 1)
        if len(frame) > MAX_CSV_ROWS:
            raise ValueError("Please split this file into files of at most 5,000 readings.")
        result = prepare_observations(frame[SCHEMA])
        if result.engine_id.nunique() > 200:
            raise ValueError("Please choose a file with no more than 200 engines.")
        return result
    except (UnicodeError, StopIteration, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError("This file could not be read as a UTF-8 CSV. Download the template and check the header and rows.") from error


def upload_id(payload):
    return "CSV:" + hashlib.sha256(payload).hexdigest()


def parse_manual(values):
    if set(values) != set(SCHEMA):
        raise ValueError("Please include engine identity, all three operating settings and all 21 sensor fields.")
    row = {}
    for name in SCHEMA:
        value = values[name]
        if name in ("engine_id", "cycle"):
            try:
                if isinstance(value, bool):
                    raise ValueError("Boolean identifiers are invalid")
                row[name] = positive_integer(float(value), name)
            except (ValueError, TypeError) as error:
                label = "Engine ID" if name == "engine_id" else "Reading number"
                raise ValueError(f"{label} must be a positive whole number.") from error
        elif value is None or (isinstance(value, str) and not value.strip()):
            row[name] = None
        else:
            try:
                if isinstance(value, bool):
                    raise ValueError("Boolean measurements are invalid")
                row[name] = float(value)
            except (ValueError, TypeError) as error:
                raise ValueError(f"{name.replace('_', ' ').title()} must be a number, or left blank if unavailable.") from error
    return row


class ManualAnalysis:
    """A separately owned backend; manual engine IDs never join replay sources."""

    def __init__(self, system_factory):
        self._system_factory = system_factory
        self.system = system_factory()
        self.history, self.latest = [], {}

    @property
    def engines(self):
        return sorted(self.latest)

    def next_cycle(self, engine):
        record = self.latest.get(positive_integer(engine, "engine_id"))
        return record["inference"]["cycle"] + 1 if record else None

    def submit(self, values):
        row = parse_manual(values)
        expected = self.next_cycle(row["engine_id"])
        if expected is not None and row["cycle"] != expected:
            raise ValueError(f"Engine {row['engine_id']} needs reading {expected} next. No reading was analyzed; correct the number and try again.")
        # Commit backend and displayed evidence together, including wrapper failures.
        before = self.system.export_state()
        try:
            result = self.system.process(row)
            order = result["work_order"]["order"]
            record = {"observation": {k: json_value(v) for k, v in row.items()},
                      "inference": deepcopy(result["inference"]), "triage": deepcopy(result["triage"]),
                      "order_event": result["work_order"]["event"],
                      "work_order_id": order["work_order_id"] if order else None}
        except Exception:
            self.system.import_state(before)
            raise
        self.history.append(record)
        self.latest[row["engine_id"]] = record
        return deepcopy(record)

    def engine_history(self, engine):
        return deepcopy([r for r in self.history if r["inference"]["engine_id"] == engine])

    def orders(self):
        return list(self.system.work_orders.export_state()["orders"].values())

    def acknowledge(self, order_id, note):
        return self.system.work_orders.acknowledge(order_id, note)

    def close(self, order_id, note):
        return self.system.work_orders.close(order_id, note)

    def reset(self):
        system = self._system_factory()
        self.system, self.history, self.latest = system, [], {}


def predictions_csv(analysis):
    rows = []
    for record in analysis.history:
        inf, assessment = record["inference"], record["triage"]
        rows.append({"engine_id": inf["engine_id"], "cycle": inf["cycle"],
                     "estimated_cycles_remaining": inf["predicted_rul"],
                     "unusual_behavior_score": inf["anomaly_score"],
                     "unusual_behavior_detected": inf["anomaly_flag"],
                     "engine_condition": assessment["severity"],
                     "information_status": assessment["decision_status"],
                     "recommended_action": assessment["recommended_action"],
                     "rule_ids": "; ".join(assessment["rule_ids"]),
                     "maintenance_request_id": record["work_order_id"]})
    return pd.DataFrame(rows).to_csv(index=False)
