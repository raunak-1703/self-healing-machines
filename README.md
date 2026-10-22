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

**Planned:**
- Maintenance recommendation logic.
- Streamlit fleet monitoring dashboard.
- End-to-end streaming simulation.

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
|   `-- anomaly_inference.py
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

Notebook 04 verifies the exact Notebook 03 split: sorted engine IDs, `default_rng(42)`, shuffle, and the first `ceil(20%)` IDs held out. Of the remaining 80 engines, 64 fit the detector and 16 calibrate its threshold. No validation engine fits the imputer or forest. Neither official test observations nor labels are loaded. Existing RUL code, model and notebooks remain unchanged; historical official-test MAE 21.64 / RMSE 29.91 are not rerun by this milestone.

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

Open `notebooks/04_anomaly_detection.ipynb`, select the project `.venv` Python kernel, and **Run All**. Paths work from the repository root or notebooks directory. It trains only the anomaly candidates and writes `models/fd001_isolation_forest.joblib`; it never retrains or overwrites the RUL model. All 12 code cells were verified in a fresh `.venv` kernel, including plots, save/load, batch/stream parity, shared inference, and state restoration.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

Verified suite result: **69 passed**, including all 31 pre-existing tests and 38 new anomaly-inference cases.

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

Reference contamination, engine offsets, startup windows, correlated observations, only 20 held-out engines and missing-data imputation limit interpretation. Imputation can conceal unavailable sensors; inspect quality information separately. Results apply to FD001 only and do not establish physical fault detection, calibrated fault probability or operational safety. Future triage can consume the score/flag/metadata API; no agent, dashboard or maintenance-action logic is implemented here.

## Status

Milestones 1-4 implemented. Milestone 4 has an executed notebook, saved Isolation Forest and tested reusable inference. Triage, maintenance recommendations and dashboard integration remain future work.
