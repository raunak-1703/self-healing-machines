"""Session-local replay orchestration, usable without Streamlit."""

from copy import deepcopy
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

from src.dashboard_data import DATASETS, dataset_fingerprint, prepare_observations
from src.data_validation import positive_integer
from src.triage_agent import SEVERITIES
from src.work_orders import ACTIVE_STATUSES


MAX_TICKS_PER_CHUNK = 50
MAX_OBSERVATIONS_PER_CHUNK = 200


def json_value(value):
    """Retain original observed values, representing unavailable scalars as null."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


class DashboardController:
    def __init__(self, data, dataset_id, engines, system_factory):
        self._system_factory = system_factory
        self.configure(data, dataset_id, engines)

    def configure(self, data, dataset_id, engines):
        """Explicit new run: replace histories AND orders, never mix sources."""
        if dataset_id not in DATASETS and not (
                isinstance(dataset_id, str) and dataset_id.startswith("CSV:")
                and len(dataset_id) == 68 and all(c in "0123456789abcdef" for c in dataset_id[4:])):
            raise ValueError("Unknown replay source")
        prepared = prepare_observations(data)
        selected = sorted({positive_integer(e, "engine_id") for e in engines})
        if not selected or not set(selected) <= set(prepared.engine_id):
            raise ValueError("Select at least one engine present in the dataset")
        if len(selected) > MAX_OBSERVATIONS_PER_CHUNK:
            raise ValueError(f"A shared tick supports at most {MAX_OBSERVATIONS_PER_CHUNK} selected engines")
        rows = {e: prepared.loc[prepared.engine_id.eq(e)].to_dict("records") for e in selected}
        fingerprint = dataset_fingerprint(prepared)
        system = self._system_factory()  # Failure leaves the existing run intact.
        self.data, self.dataset_id, self.engines = prepared, dataset_id, selected
        self.fingerprint = fingerprint
        self._rows, self.system = rows, system
        self.cursors = dict.fromkeys(selected, 0)
        self.history, self.latest = [], {}
        self.tick = 0
        self.last_error = None

    @property
    def max_chunk_ticks(self):
        return min(MAX_TICKS_PER_CHUNK, MAX_OBSERVATIONS_PER_CHUNK // len(self.engines))

    @property
    def processed_count(self):
        return sum(self.cursors.values())

    @property
    def total_count(self):
        return sum(len(rows) for rows in self._rows.values())

    @property
    def completed(self):
        return all(self.cursors[e] == len(self._rows[e]) for e in self.engines)

    def next_tick(self, target_cycle=None):
        """Atomic shared tick; a failure retries the same observations next time."""
        if target_cycle is not None:
            target_cycle = positive_integer(target_cycle, "target_cycle")
        active = [e for e in self.engines if self.cursors[e] < len(self._rows[e])
                  and (target_cycle is None or self._rows[e][self.cursors[e]]["cycle"] <= target_cycle)]
        if not active:
            return 0
        before = self.system.export_state()
        staged = []
        try:
            for engine in active:
                row = self._rows[engine][self.cursors[engine]]
                result = self.system.process(deepcopy(row))
                order = result["work_order"]["order"]
                staged.append({
                    "observation": {k: json_value(v) for k, v in row.items()},
                    "inference": deepcopy(result["inference"]),
                    "triage": deepcopy(result["triage"]),
                    "order_event": result["work_order"]["event"],
                    "work_order_id": order["work_order_id"] if order else None,
                })
        except Exception as error:
            self.system.import_state(before)
            self.last_error = f"Tick not consumed: {error}. Fix the cause and retry; no engine was skipped."
            raise
        for engine, record in zip(active, staged):
            self.cursors[engine] += 1
            self.latest[engine] = record
        self.history.extend(staged)
        self.tick += 1
        self.last_error = None
        return len(staged)

    def advance(self, ticks=1, *, target_cycle=None, on_progress=None):
        ticks = positive_integer(ticks, "ticks")
        if ticks > self.max_chunk_ticks:
            raise ValueError(f"A chunk is limited to {self.max_chunk_ticks} ticks / {MAX_OBSERVATIONS_PER_CHUNK} observations")
        processed = 0
        for index in range(ticks):
            count = self.next_tick(target_cycle)
            if not count:
                break
            processed += count
            if on_progress:
                on_progress(index + 1, ticks)
        return processed

    def reset(self):
        self.configure(self.data, self.dataset_id, self.engines)

    def continue_to_change(self, *, max_readings=200, on_progress=None):
        """Process every intervening reading, stopping at a genuine milestone.

        A bound is a safe pause, not a jump. Changes include a new higher
        condition, order creation/priority increase, insufficient information,
        or completion. Existing tick rollback semantics remain unchanged.
        """
        limit = positive_integer(max_readings, "max_readings")
        if not len(self.engines) <= limit <= MAX_OBSERVATIONS_PER_CHUNK:
            raise ValueError("Choose a limit between the fleet size and 200 readings")
        previous = {e: r["triage"]["severity"] for e, r in self.latest.items()}
        start, last_event = self.processed_count, None
        while not self.completed and self.processed_count - start + len(self.engines) <= limit:
            count = self.next_tick()
            if not count:
                break
            for record in self.history[-count:]:
                engine = record["inference"]["engine_id"]
                assessment = record["triage"]
                old = previous.get(engine, "NORMAL")
                if (record["order_event"] in ("CREATED", "ESCALATED")
                        or SEVERITIES.index(assessment["severity"]) > SEVERITIES.index(old)
                        or assessment["decision_status"] == "INSUFFICIENT_DATA"):
                    last_event = deepcopy(record)
                    break
            if on_progress:
                on_progress(self.processed_count - start, limit)
            if last_event:
                break
        return {"processed": self.processed_count - start, "event": last_event,
                "completed": self.completed, "bounded_pause": not last_event and not self.completed}

    def orders(self):
        return list(self.system.work_orders.export_state()["orders"].values())

    def acknowledge(self, order_id, note):
        return self.system.work_orders.acknowledge(order_id, note)

    def close(self, order_id, note):
        return self.system.work_orders.close(order_id, note)

    def engine_history(self, engine):
        return deepcopy([h for h in self.history if h["inference"]["engine_id"] == engine])

    def engine_summary(self):
        active_orders = {o["engine_id"]: o for o in self.orders() if o["status"] in ACTIVE_STATUSES}
        rows = []
        for engine in self.engines:
            record = self.latest.get(engine)
            inf, triage = (record["inference"], record["triage"]) if record else ({}, {})
            order = active_orders.get(engine)
            rows.append({
                "engine_id": engine, "cycle": inf.get("cycle"),
                "predicted_rul": inf.get("predicted_rul"), "anomaly_score": inf.get("anomaly_score"),
                "anomaly_flag": inf.get("anomaly_flag"), "severity": triage.get("severity", "UNPROCESSED"),
                "evidence_status": triage.get("decision_status", "NOT_PROCESSED"),
                "replay_status": ("COMPLETED" if self.cursors[engine] == len(self._rows[engine]) else
                                  "ACTIVE" if record else "UNPROCESSED"),
                "active_order_status": order["status"] if order else "NONE",
                "active_order_id": order["work_order_id"] if order else None,
                "last_order_event": record["order_event"] if record else "NONE",
            })
        return pd.DataFrame(rows)

    def metrics(self):
        summary = self.engine_summary()
        orders = self.orders()
        return {"selected": len(self.engines), "processed": len(self.latest),
                "unprocessed": len(self.engines) - len(self.latest), "tick": self.tick,
                "observations": self.processed_count, "total": self.total_count,
                **{s: int(summary.severity.eq(s).sum()) for s in SEVERITIES},
                "insufficient": int(summary.evidence_status.eq("INSUFFICIENT_DATA").sum()),
                "active_orders": sum(o["status"] in ACTIVE_STATUSES for o in orders),
                "pending_reviews": sum(o["status"] == "PENDING_REVIEW" for o in orders)}

    def export_state(self):
        return {"version": 1, "dataset_id": self.dataset_id, "fingerprint": self.fingerprint,
                "engines": self.engines.copy(), "cursors": {str(e): c for e, c in self.cursors.items()},
                "tick": self.tick, "history": deepcopy(self.history), "backend": self.system.export_state()}

    def import_state(self, snapshot):
        """Restore a trusted JSON snapshot against the same source/selection/models.

        Validate chart records against consumed source prefixes and backend
        chronology before committing any controller changes.
        """
        if (not isinstance(snapshot, dict) or snapshot.get("version") != 1
                or snapshot.get("dataset_id") != self.dataset_id
                or snapshot.get("fingerprint") != self.fingerprint
                or snapshot.get("engines") != self.engines):
            raise ValueError("Snapshot source, dataset content or engine selection does not match this run")
        cursors = snapshot.get("cursors")
        if not isinstance(cursors, dict) or set(cursors) != {str(e) for e in self.engines}:
            raise ValueError("Invalid replay cursors")
        restored_cursors = {}
        for engine in self.engines:
            count = cursors[str(engine)]
            if type(count) is not int or not 0 <= count <= len(self._rows[engine]):
                raise ValueError("Replay cursor is outside the engine trajectory")
            restored_cursors[engine] = count
        history, tick = deepcopy(snapshot.get("history")), snapshot.get("tick")
        if (not isinstance(history, list) or len(history) != sum(restored_cursors.values())
                or type(tick) is not int or not max(restored_cursors.values()) <= tick <= len(history)):
            raise ValueError("Replay history/tick counts disagree with cursors")
        seen, latest = dict.fromkeys(self.engines, 0), {}
        for record in history:
            if not isinstance(record, dict) or not isinstance(record.get("inference"), dict):
                raise ValueError("Invalid dashboard history record")
            inf, triage = record["inference"], record.get("triage")
            required = {"engine_id", "cycle", "predicted_rul", "anomaly_score", "anomaly_flag",
                        "anomaly_threshold", "rul_model_version", "anomaly_model_version",
                        "warmup_status", "data_quality_summary"}
            if (not required <= inf.keys()
                    or any(isinstance(inf[k], bool) or not isinstance(inf[k], Real) or not isfinite(inf[k])
                           for k in ("predicted_rul", "anomaly_score", "anomaly_threshold"))
                    or inf["predicted_rul"] < 0 or type(inf["anomaly_flag"]) is not bool
                    or inf["anomaly_flag"] != (inf["anomaly_score"] >= inf["anomaly_threshold"])
                    or inf["warmup_status"] not in ("WARMUP", "READY")
                    or not isinstance(inf["data_quality_summary"], dict)):
                raise ValueError("Incomplete or invalid saved inference evidence")
            engine = positive_integer(inf.get("engine_id"), "engine_id")
            if engine not in seen or seen[engine] >= restored_cursors[engine]:
                raise ValueError("Duplicate or unknown history observation")
            expected = {k: json_value(v) for k, v in self._rows[engine][seen[engine]].items()}
            if (record.get("observation") != expected or inf.get("cycle") != expected["cycle"]
                    or not isinstance(triage, dict) or triage.get("evidence") != inf
                    or triage.get("engine_id") != engine or triage.get("cycle") != inf["cycle"]
                    or triage.get("severity") not in SEVERITIES
                    or triage.get("decision_status") not in ("SUFFICIENT_DATA", "INSUFFICIENT_DATA")
                    or not isinstance(triage.get("recommended_action"), str)
                    or any(not isinstance(triage.get(k), list) or not triage[k]
                           or not all(isinstance(v, str) for v in triage[k]) for k in ("rule_ids", "reasons"))
                    or record.get("order_event") not in ("NONE", "CREATED", "ESCALATED", "UNCHANGED")):
                raise ValueError("History does not match the source observations or triage evidence")
            seen[engine] += 1
            latest[engine] = record
        if seen != restored_cursors:
            raise ValueError("History is not a complete consumed prefix")
        before = self.system.export_state()
        try:
            self.system.import_state(snapshot.get("backend"))
            state = self.system.export_state()
            expected_cycles = {str(e): latest[e]["inference"]["cycle"] for e in latest}
            fleet_cycles = {e: s["cycle"] for e, s in state["fleet"]["stream"]["engines"].items()}
            if fleet_cycles != expected_cycles:
                raise ValueError("Backend and dashboard replay positions disagree")
            for record in history:
                order_id = record.get("work_order_id")
                if ((record["order_event"] == "NONE" and order_id is not None)
                        or (record["order_event"] != "NONE" and
                            order_id not in state["work_orders"]["orders"])):
                    raise ValueError("Dashboard history references an unknown work order")
            for engine, record in latest.items():
                if state["triage"]["engines"][str(engine)]["last_severity"] != record["triage"]["severity"]:
                    raise ValueError("Backend and displayed severity disagree")
        except Exception:
            self.system.import_state(before)
            raise
        self.cursors, self.tick, self.history, self.latest = restored_cursors, tick, history, latest
        self.last_error = None
