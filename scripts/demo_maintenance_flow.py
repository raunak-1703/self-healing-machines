"""Replay real local FD001 histories; never fit models or load official labels."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.data_validation import SCHEMA, validate_frame
from src.maintenance_system import MaintenanceSystem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/train_FD001.txt")
    parser.add_argument("--rul-model", type=Path, default=ROOT / "models/fd001_rul_random_forest.joblib")
    parser.add_argument("--anomaly-model", type=Path, default=ROOT / "models/fd001_isolation_forest.joblib")
    parser.add_argument("--engines", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/milestone5_demo.json")
    args = parser.parse_args()
    missing = [str(p) for p in (args.data, args.rul_model, args.anomaly_model) if not p.is_file()]
    if missing:
        parser.error("Missing local input(s): " + ", ".join(missing) +
                     ". Supply FD001 training data and the existing Milestone 3/4 bundles, "
                     "or pass --data, --rul-model and --anomaly-model. No models are trained by this demo.")
    if args.output.resolve() in {p.resolve() for p in (args.data, args.rul_model, args.anomaly_model)}:
        parser.error("Output must not overwrite the input dataset or either model bundle")
    raw = pd.read_csv(args.data, sep=r"\s+", header=None)
    if raw.shape[1] != len(SCHEMA):
        parser.error(f"Expected {len(SCHEMA)} columns; found {raw.shape[1]}")
    raw.columns = SCHEMA
    validate_frame(raw)
    selected = set(args.engines)
    if not selected or not selected <= set(raw.engine_id):
        parser.error("Requested engines must exist in the supplied dataset")
    # Interleave engines while preserving complete chronological histories.
    rows = raw.loc[raw.engine_id.isin(selected)].sort_values(["cycle", "engine_id"]).to_dict("records")
    stamp = datetime.now(timezone.utc).isoformat()
    system = MaintenanceSystem(args.rul_model, args.anomaly_model, clock=lambda: stamp)
    severity_counts, order_events = Counter(), Counter()
    last_severity, transitions = {}, []
    replay_verified = False
    print("Prototype: uncertain estimates and deviations; draft work orders require human review.")
    print(f"Shared model inputs: RUL={len(system.fleet.rul_features)}, anomaly={len(system.fleet.anomaly.feature_columns)}")
    for index, row in enumerate(rows):
        before = system.export_state() if index == len(rows) // 2 else None
        result = system.process(row)
        if before is not None:
            after = system.export_state()
            # JSON serialization exercises the same portable snapshot contract as callers.
            system.import_state(json.loads(json.dumps(before, allow_nan=False)))
            repeated = system.process(row)
            assert repeated == result and system.export_state() == after
            replay_verified = True
        inference, triage, event = result["inference"], result["triage"], result["work_order"]
        severity_counts[triage["severity"]] += 1
        order_events[event["event"]] += 1
        engine = inference["engine_id"]
        if last_severity.get(engine) != triage["severity"] or event["event"] in ("CREATED", "ESCALATED"):
            line = {"engine_id": engine, "cycle": inference["cycle"],
                    "predicted_rul": round(inference["predicted_rul"], 2),
                    "anomaly_score": round(inference["anomaly_score"], 5),
                    "anomaly_flag": inference["anomaly_flag"],
                    "warmup_status": inference["warmup_status"], "severity": triage["severity"],
                    "decision_status": triage["decision_status"], "rule_ids": triage["rule_ids"],
                    "order_event": event["event"],
                    "work_order_id": event["order"]["work_order_id"] if event["order"] else None}
            transitions.append(line)
            print(json.dumps(line))
        last_severity[engine] = triage["severity"]
    orders = list(system.work_orders.orders.values())
    active_engines = [o["engine_id"] for o in orders if o["status"] != "CLOSED"]
    assert len(active_engines) == len(set(active_engines))
    assert system.fleet.anomaly.stream.state == {}
    assert replay_verified
    report = {"observations": len(rows), "engines": sorted(selected),
              "severity_counts": dict(severity_counts), "work_order_events": dict(order_events),
              "work_orders": orders, "transitions": transitions,
              "snapshot_replay_verified": replay_verified,
              "independent_histories": sorted(system.fleet.stream.state),
              "rul_feature_count": len(system.fleet.rul_features),
              "anomaly_feature_count": len(system.fleet.anomaly.feature_columns),
              "model_fingerprints": system.fleet.model_identity,
              "policy": system.triage.export_state()["policy"],
              "interpretation": "Draft recommendations only; no physical aircraft-control action."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("SUMMARY", json.dumps({k: report[k] for k in
        ("observations", "engines", "severity_counts", "work_order_events", "snapshot_replay_verified")}))
    print("Draft orders:", len(orders), "| report:", args.output)


if __name__ == "__main__":
    main()
