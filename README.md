# Self-Healing Machines — Predictive Maintenance for a Connected Fleet

A predictive maintenance prototype developed for the **Tata Elxsi TELIPORT Hackathon**.

## Project Objective

Build a system that monitors aircraft-engine sensor data, identifies abnormal behavior, estimates Remaining Useful Life (RUL), and supports proactive maintenance decisions.

## Dataset

This project uses the NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset.

**Current dataset:** FD001

- 100 run-to-failure engine histories in the training dataset.
- 21 sensor measurements and 3 operational settings.
- Engine-level training and validation split to avoid sharing engine histories between partitions.

The raw datasets are excluded from Git.

## Current Implementation

**Completed:**
- Dataset loading and structural validation.
- Sensor-quality assessment and exploratory data analysis.
- Training-only sensor selection.
- Spike and flatline diagnostics.
- Causal missing-value repair using bounded forward filling.
- Rolling statistical feature generation.
- Independent streaming state for multiple engines.
- State export and restoration methods.
- Automated tests for validation, rolling calculations, causality, and state handling.
- Random Forest RUL training, reusable inference, and official FD001 evaluation (Notebook 03).
- Isolation Forest anomaly detection, calibration, validation, and reusable inference (Notebook 04).
- Shared RUL/anomaly inference, deterministic triage and draft maintenance work orders (Milestone 5).

**Planned:**
- Streamlit fleet monitoring dashboard.
- Live streaming adapters and production persistence.

## Project Structure

```text
self-healing-machines/
|-- data/raw/                 # Local datasets (Git-ignored)
|-- models/                   # Local trained bundles (Git-ignored)
|-- notebooks/
|   |-- 01_data_exploration.ipynb
|   |-- 02_data_validation.ipynb
|   |-- 03_rul_modeling.ipynb
|   `-- 04_anomaly_detection.ipynb
|-- src/
|   |-- data_validation.py
|   |-- feature_engineering.py
|   |-- rul_inference.py
|   |-- anomaly_inference.py
|   |-- fleet_inference.py
|   |-- triage_agent.py
|   |-- work_orders.py
|   `-- maintenance_system.py
|-- scripts/demo_maintenance_flow.py
|-- tests/                    # Synthetic unit tests; no FD001/model binaries needed
|-- requirements.txt
`-- README.md
```

## Getting Started

Create and activate a Python virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Place the FD001 dataset files inside `data/raw/`, including `train_FD001.txt`.

Run the automated tests:

```powershell
python -m pytest tests/ -v
```

Open `notebooks/02_data_validation.ipynb` in VS Code and execute the cells using the project's Python environment.

## Engineering Principles

- **Causal processing:** Future sensor readings must not influence earlier features.
- **Engine isolation:** Each engine maintains its own processing history.
- **Leakage-aware evaluation:** Complete engines are held out for validation.
- **Data-quality awareness:** Genuine and repaired readings are distinguishable.
- **Reusable implementation:** Common logic is shared between notebooks, tests and future applications.

## Milestone 4: Anomaly detection

The detector asks whether current sensor behavior deviates from an approximately healthy reference. It complements RUL prediction; **a flag is a model-detected deviation, not a confirmed physical fault**. FD001 has no per-cycle anomaly labels or verified fault-onset timestamps.

Notebook 04 verifies the exact Notebook 03 split: sorted engine IDs, `default_rng(42)`, shuffle, and the first `ceil(20%)` IDs held out. Of the remaining 80 engines, 64 fit the detector and 16 calibrate its threshold. No validation engine fits the imputer or forest. The training/calibration sections do not use official test observations or labels. Later Notebook 04 cells contain separate frozen-model official-test diagnostics, which Milestone 5 does not rerun. Existing RUL code, model and notebooks remain unchanged; historical official-test MAE 21.64 / RMSE 29.91 are not rerun by this milestone.

The notebook compares the first 20% and 30% of each fitting engine's observed trajectory. The **30% reference** was selected using calibration-engine diagnostics only. These observations are approximate healthy proxies: engines may already be degraded. Complete training trajectories define reference membership offline; failure cycle and life fraction are never inference inputs. The selected reference contains 4,046 fitting observations; 952 observations from the separate calibration engines set the cutoff.

The model uses **30 features: rolling means and population standard deviations for 15 varying sensors**, selected using fitting engines only. A 99% dominant-value screen is applied; none of the 15 varying sensors is excluded in this run. Features reuse `batch_features` / `StreamingFeatures`, window 5 and maximum forward-fill age 2. Cycle, engine ID, RUL, normalized age, settings, counts and quality indicators are excluded from model inputs. FD001 setting jitter is omitted; other operating regimes need separate investigation. Missing inputs use a median imputer fitted only on the fitting reference. No scaling is used.

Isolation Forest uses 200 trees, max_samples=256, max_features=1.0, bootstrap=False, random_state=42, n_jobs=1 and contamination="auto". Contamination is not a known fault fraction. The anomaly score is `-pipeline.score_samples(X)` (larger = more anomalous), following the [scikit-learn score convention](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html). A score **greater than or equal to 0.5961098231** is flagged. This threshold is the engine-weighted empirical 99th percentile of separate calibration-reference scores, not a guaranteed false-alert bound.

### Executed validation findings

Each validation engine contributes equally to reported macro rates; cycles within an engine are correlated.

| Diagnostic on 20 held-out engines | Result |
|---|---:|
| Engines with late-phase median score above early-phase median | 20 / 20 |
| Median per-engine score/life Spearman correlation | 0.8023 |
| Initial-20% proxy alert rate, macro average | 1.73% |
| Last-30% alert rate, macro average | 15.64% |
| Engines with any initial-20% flag | 13 / 20 |
| Engines with no last-30% flag | 1 / 20 (Engine 98) |
| Engines with early flags after three-consecutive-flag rule | 0 / 20 |
| Engines with no late persistent flag | 5 / 20 |
| Raw / three-consecutive-flag transitions | 163 / 46 |

All initial-20% alerts occurred during rolling-window warm-up; post-warm-up early proxy alerts were 0% in this sample. Scores show degradation-associated trends, but the conservative threshold misses many late observations. Persistence reduces chatter while delaying flags and leaving five engines without late persistent flags. It is an analysis-only rule, not part of `AnomalyPredictor`. The notebook also exposes 95% / 97.5% / 99% cutoff sensitivity without selecting on validation. No fault precision, recall, or F1 is claimed.

### Run the notebook and tests

Use the existing `.venv`; no new dependencies are required:

```powershell
.\.venv\Scripts\python.exe -m jupyter lab
```

Open `notebooks/04_anomaly_detection.ipynb`, select the project `.venv` Python kernel, and **Run All**. Paths work from the repository root or notebooks directory. It trains only the anomaly candidates and writes `models/fd001_isolation_forest.joblib`; it never retrains or overwrites the RUL model. The original 12 training/inference code cells were verified in a fresh `.venv` kernel during Milestone 4, including plots, save/load, batch/stream parity, shared inference, and state restoration. That execution claim does not include the subsequently added official-test diagnostic cells; Milestone 5 does not rerun either notebook.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

Milestone 4 suite result: **69 passed**, including the original 31 tests and 38 anomaly-inference cases. See Milestone 5 below for the current complete suite.

### Reusable inference

From the repository root, pass one complete raw observation with the shared 26-column schema:

```python
import pandas as pd
from src.data_validation import SCHEMA
from src.anomaly_inference import AnomalyPredictor

predictor = AnomalyPredictor("models/fd001_isolation_forest.joblib")
observations = pd.read_csv("data/raw/train_FD001.txt", sep=r"\s+",
                           header=None, names=SCHEMA)
for observation in observations.head(5).to_dict("records"):
    print(predictor.predict(observation))

snapshot = predictor.export_state()  # JSON-safe; model stored separately
predictor.reset()                    # Or reset(engine_id) for one engine
predictor.import_state(snapshot)
```

Results include engine ID, cycle, score, flag, threshold, score convention, model version, missing model-input count and interpretation. Engines may interleave; within-engine cycles must be consecutive and increasing. Missing/invalid sensor values follow existing repair rules. Rejected observations or failed/nonfinite model scores do not consume engine history. Explicit missing values are imputed, but absent engineered keys are errors. State restoration must match saved model metadata and feature configuration.

For later combined RUL/anomaly inference, update **one** shared feature stream:

```python
import joblib
from src.feature_engineering import StreamingFeatures

rul_bundle = joblib.load("models/fd001_rul_random_forest.joblib")
config = predictor.feature_config
assert rul_bundle["window"] == config["window"]
assert rul_bundle["fill_age"] == config["fill_age"]
sensors = list(dict.fromkeys(rul_bundle["selected_sensors"] + config["sensors"]))
stream = StreamingFeatures(sensors, config["window"], config["fill_age"])
shared_config = {**config, "sensors": sensors}
row = observations.iloc[0].to_dict()
features = {**row, **stream.update(row)}
anomaly = predictor.predict_features(features, feature_config=shared_config)
rul_input = pd.DataFrame([features], columns=rul_bundle["feature_columns"])
rul = float(rul_bundle["model"].predict(rul_input)[0])
```

`predict_features` is stateless and does not advance the standalone stream. The caller owns chronology, validation through the shared producer, and atomic rollback if either downstream model fails; do not also feed the same observation through a second state update. Anomaly sensors must be included in the shared sensor set, with matching window/fill settings. Notebook 04 verifies this integration path without modifying `RULPredictor`.

Only load trusted joblib bundles. The anomaly bundle stores the fitted pipeline, ordered features, sensors, repair/imputation configuration, reference definition, threshold rule, engine assignments, hyperparameters, versions, data hash, creation time and validation diagnostics. Models and raw data remain Git-ignored.

### Limitations and next integration

Reference contamination, engine offsets, startup windows, correlated observations, only 20 held-out engines and missing-data imputation limit interpretation. Imputation can conceal unavailable sensors; inspect quality information separately. Results apply to FD001 only and do not establish physical fault detection, calibrated fault probability or operational safety. Milestone 5 below consumes this score/flag/metadata API. No dashboard or physical maintenance action is implemented.

## Milestone 5: Rule-based triage and draft maintenance work orders

This **predictive-maintenance prototype** connects raw observations to reviewable recommendations. It uses no LLM, external AI API, database or UI. Model estimates remain uncertain; anomaly flags are deviations, not physical-fault diagnoses. Triage thresholds are configurable engineering assumptions, not certified aerospace ratings. All orders are drafts requiring human review. No real aircraft-control command, physical repair or executable maintenance action is performed.

### Architecture and contracts

```text
Raw FD001 observation
  -> FleetPredictor: one StreamingFeatures.update, independent engine histories
  -> frozen RUL pipeline (154 columns) + AnomalyPredictor.predict_features (30 columns)
  -> TriageAgent: severity, sufficiency status, rule IDs, reasons, action
  -> WorkOrderManager: create/deduplicate/escalate a human-review draft
```

`MaintenanceSystem.process(row)` coordinates the transaction and returns dictionaries under `inference`, `triage`, and `work_order`. `inference` contains integer engine/cycle IDs; float RUL, score and threshold; boolean anomaly flag; string model identifiers; `warmup_status` (`WARMUP`/`READY`); and a data-quality dictionary. Quality reports invalid/repaired/unavailable required readings, their unavailable fraction, rolling readiness, buffer length and missing model-input counts. Required readings are the three settings plus the union of selected sensors.

One shared stream validates schema and chronology and generates features once. The RUL pipeline receives its exact saved feature order; anomaly inference uses its existing stateless method. Its standalone history stays empty. Window/fill configurations must match, and the shared sensor set covers both bundles. RUL raw-setting columns retain valid values; validator-rejected settings become NaN for the saved imputer, avoiding invalid strings/infinities entering the estimator. Neither model is fitted or modified.

Warm-up depends on **history length**, not absolute cycle number: starting a new stream at cycle 100 still needs a full window. Persistence requires a full history, ready rolling features, no unavailable required readings and sufficient RUL evidence. A false, ineligible or warm-up flag resets that engine's streak. Engine histories and alert streaks are isolated.

### Default triage rules (most severe first)

| Severity | Trigger | Recommendation |
|---|---|---|
| CRITICAL | Finite, nonnegative predicted RUL <= 15 | Urgent human maintenance review |
| HIGH | 15 < RUL <= 30, or 3 consecutive eligible anomaly flags with RUL <= 60 | Inspection and maintenance planning |
| WATCH | 30 < RUL <= 60, eligible anomaly evidence without a higher rule, or data-quality concerns | Closer monitoring and telemetry review |
| NORMAL | No higher rule applies | Continue monitoring |

Startup-only anomalies are provisional and do not independently escalate severity. A missing anomaly flag never suppresses a low-RUL warning. Three persistent flags with RUL > 60 remain WATCH. Repaired/invalid required readings and incomplete post-startup rolling windows raise quality concerns.

Data sufficiency is separate from severity: `decision_status=INSUFFICIENT_DATA` when RUL is missing/invalid or **more than 25%** of required readings are unavailable. The default resulting severity is at least WATCH, never misleadingly NORMAL. A finite low-RUL estimate still escalates for human verification, with the insufficiency status retained. A telemetry inspection task is generated unless a HIGH/CRITICAL maintenance draft already addresses the concern. Missing or nonfinite anomaly inference fails the transaction; no partial decision is emitted.

Configure assumptions through `TriagePolicy(critical_rul=15, high_rul=30, watch_rul=60, persistence_cycles=3, max_unavailable_fraction=0.25)`. Decisions expose `rule_ids` (such as `RUL_CRITICAL`, `RUL_HIGH`, `PERSISTENT_ANOMALY_LOW_RUL`, `ANOMALY_WARMUP_PROVISIONAL`, `DATA_QUALITY_CONCERN`, `INSUFFICIENT_DATA`), human-readable `reasons`, evidence, the policy, `recommended_action`, `human_review_required`, and persistence information.

### Work-order policy, schema and lifecycle

NORMAL produces no order. WATCH returns a warning without a task by default; `WorkOrderPolicy(create_watch_tasks=True)` enables monitoring tasks. HIGH/CRITICAL automatically create maintenance-review drafts; insufficient data creates a telemetry-inspection task by default (`create_insufficient_data_tasks=False` disables it).

At most **one active draft/task per engine** is retained, across all kinds. Repeated warning cycles return `UNCHANGED`; escalation updates the existing ID and appends an audit event. A telemetry or monitoring task can be promoted to maintenance review. Severity never automatically downgrades, and normal readings do not close orders. Escalating an acknowledged order returns it to `PENDING_REVIEW`.

Each order contains:

- `work_order_id` (ledger UUID plus snapshot-persisted sequence), `engine_id`, `triggering_cycle`, `kind`, and `severity`.
- UTC `created_at` / `updated_at`, recommendation, explanation and triggering rule IDs.
- RUL, anomaly score/flag and quality at creation; model versions; immutable `creation_evidence` and latest escalation evidence.
- `status` (initially `PENDING_REVIEW`), `human_approval_required=True`, and an audit trail of creation, escalation, acknowledgement and closure.

Use `system.work_orders.acknowledge(order_id, "Reviewer note")` to record review and `close(order_id, "Closure rationale")` to explicitly close. A later qualifying observation may create a new ID after closure. Acknowledgement does not execute or authorize physical maintenance. Warning responses and order copies returned to callers cannot mutate stored orders.

### Transactions, reset and snapshots

State is **in-memory, single-threaded and single-process**. Each observation commits inference history, triage history and order changes together. An exception restores all three, including order sequence and audit entries; the failed observation can be retried. A successfully consumed observation is rejected if repeated, rather than generating another order.

`export_state()` produces a JSON-safe snapshot; `import_state()` validates all components before changing any. Compatibility checks include exact model-binary SHA256 fingerprints, feature configuration, policy, component versions, chronology alignment, unique active orders and lifecycle fields. These are explicit save/restore helpers, not automatic crash durability or a database. Persist the **whole system** snapshot, not independent component snapshots, to resume a coordinated run. The wall clock is outside the transaction; inject a fixed clock when exact replay timestamps are required. IDs and creation timestamps remain unchanged once stored.

`system.reset(engine_id)` or `system.reset()` clears telemetry and triage histories, preserving work orders and audit history. This permits a new telemetry segment; it does not mean maintenance was completed. A fully independent demo uses a new system instance and ledger UUID.

```python
import json
from src.maintenance_system import MaintenanceSystem
from src.triage_agent import TriagePolicy

system = MaintenanceSystem(
    "models/fd001_rul_random_forest.joblib",
    "models/fd001_isolation_forest.joblib",
    triage_policy=TriagePolicy(),
)
# row must be a complete raw observation using src.data_validation.SCHEMA
# result = system.process(row)
snapshot_json = json.dumps(system.export_state(), allow_nan=False)
system.import_state(json.loads(snapshot_json))
```

### Run and verified demonstration

From the repository root, using the existing environment:

```powershell
.\.venv\Scripts\python.exe scripts/demo_maintenance_flow.py
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

The demo reads local training trajectories and frozen model bundles, interleaves Engines 3 and 5 chronologically, prints severity/order transitions, verifies a JSON snapshot replay, and writes `outputs/milestone5_demo.json` (Git-ignored). Pass `--engines`, `--data`, `--rul-model`, `--anomaly-model`, or `--output` to override inputs/output. Missing input files produce actionable errors; synthetic results are never substituted. One UTC timestamp is injected for the demo run to make replay comparisons reproducible.

Executed local replay: **448 observations**, 338 NORMAL / 47 WATCH / 30 HIGH / 33 CRITICAL decisions; **2 created orders**, **2 escalations**, and 59 deduplicated active-order responses. Engine 5's cycle-1 anomaly remained provisional with no work order. Engine 3 created a HIGH draft at cycle 153 (RUL 29.59), escalating at cycle 166 (RUL 14.87); Engine 5 created at cycle 234 (RUL 29.60), escalating at cycle 251 (RUL 13.57). All four triggers occurred without an anomaly flag, demonstrating that low-RUL evidence remains actionable independently. Snapshot replay and separate engine histories passed.

Verified complete suite: **134 tests passed** (69 existing + 65 new Milestone 5 cases). Python syntax checks passed for all 21 source, test and demo files.

Core tests use lightweight synthetic bundles and need no local datasets or large models. They cover feature order/parity, quality, chronology, thresholds, persistence, deterministic triage, lifecycle/deduplication, atomic state import and failure/retry after state mutation. Existing Milestone 1-4 tests remain unchanged.

### Current limitations

The system inherits FD001/model limitations and does not calibrate model uncertainty or diagnose faults. Policies have not been validated for operational use. There is no automatic disk persistence, concurrency support, external work-order service or live telemetry adapter. Atomicity covers one in-process observation, not process crashes or remote delivery. Large fleets would need a more efficient transaction strategy than full in-memory snapshots. The dashboard and production/MLOps infrastructure remain outside this milestone.

## Status

Milestones 1-5 implemented. Shared model inference, deterministic triage, human-review draft work orders and an executed real-data demo are available. The Streamlit dashboard remains Milestone 6; no physical aircraft-control actions are performed.
