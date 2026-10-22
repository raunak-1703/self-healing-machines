# Self-Healing Machines
### AI-Powered Predictive Maintenance for a Connected Fleet

A predictive maintenance and intelligent decision-support system developed for the **Tata Elxsi TELIPORT Hackathon**.

Self-Healing Machines uses machine learning to analyze engine sensor data, estimate Remaining Useful Life (RUL), identify unusual operating behavior, and automatically generate maintenance recommendations through an explainable, rule-based decision system.

The project includes an interactive Streamlit dashboard for engine monitoring, historical simulation, manual sensor-data analysis, CSV uploads, and maintenance work-order management.

---

## Problem Statement

Traditional maintenance often follows fixed schedules or responds after equipment failure. This can lead to unnecessary servicing, unexpected downtime, and increased operational costs.

Predictive maintenance aims to identify potential deterioration before failure, allowing maintenance teams to make more informed decisions.

**Our solution bridges the gap between machine-learning predictions and actionable maintenance decisions.**

Rather than displaying predictions alone, it evaluates engine condition, identifies maintenance priorities, and generates draft work orders for human review.

## Key Features

- **Remaining Useful Life Prediction:** Estimates the number of operating cycles remaining using a Random Forest regression model.
- **Anomaly Detection:** Identifies unusual sensor behavior using Isolation Forest.
- **Intelligent Triage Agent:** Combines RUL predictions, anomaly evidence, and sensor-data quality to determine maintenance priority.
- **Automated Maintenance Work Orders:** Creates, updates, and escalates reviewable maintenance requests while preventing unnecessary duplicates.
- **Interactive Fleet Dashboard:** Visualizes engine condition, degradation trends, alerts, and recommendations.
- **Flexible Data Input:** Supports guided NASA engine simulations, manual sensor readings, and CSV-based analysis.
- **Explainable Decisions:** Provides understandable reasons behind maintenance recommendations.
- **Multi-Engine Monitoring:** Maintains independent sensor histories and maintenance records for multiple engines.

## System Architecture

```text
           Engine Sensor Data
                   |
                   v
        Data Validation & Cleaning
                   |
                   v
        Streaming Feature Engineering
                   |
          +--------+--------+
          |                 |
          v                 v
     Random Forest     Isolation Forest
     RUL Prediction    Anomaly Detection
          |                 |
          +--------+--------+
                   |
                   v
          Rule-Based Triage Agent
                   |
          +--------+--------+
          |        |        |
        NORMAL   WATCH    HIGH / CRITICAL
          |        |        |
          v        v        v
       Monitor   Monitor   Maintenance
                           Work Order
                              |
                              v
                         Human Review
```

The system processes sensor observations through a shared feature-engineering pipeline, allowing both machine-learning models to operate on consistent engine histories.

The Triage Agent evaluates model outputs using deterministic maintenance rules and produces explainable recommendations.

## Machine Learning Models

### 1. Remaining Useful Life Prediction

**Algorithm:** Random Forest Regressor

The RUL model estimates how many operating cycles remain before an engine reaches its simulated failure point.

It uses 154 engineered features derived from selected sensors, operating conditions, rolling statistics, engine-cycle information, and data-quality indicators.

**NASA FD001 official test results:**

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 21.64 cycles |
| Root Mean Squared Error (RMSE) | 29.91 cycles |
| Near-failure MAE (actual RUL ≤ 30) | 8.51 cycles |
| 30-cycle warning precision | 94.7% |
| 30-cycle warning recall | 72.0% |

The evaluation uses the final available observations from 100 unseen FD001 test engines.

The warning threshold is experimental, and missed near-failure warnings remain an important limitation.

### 2. Anomaly Detection

**Algorithm:** Isolation Forest

The anomaly-detection model identifies deviations from approximately healthy sensor behavior.

It uses 30 features consisting of rolling means and standard deviations from 15 selected sensors.

Its anomaly threshold is calibrated using a separate reference subset rather than official test labels.

**Selected evaluation findings:**

| Diagnostic | Result |
|---|---:|
| Held-out validation engines | 20 |
| Engines with higher late-life median anomaly scores | 20/20 |
| Median per-engine score/life correlation | 0.8023 |
| Official test post-warm-up flag rate | 0.62% |
| Official test score/proximity-to-failure correlation | 0.3426 |

These results indicate that anomaly scores tend to increase with degradation. However, anomaly flags are not confirmed physical faults, and the dataset does not provide verified per-cycle fault labels.

## Intelligent Maintenance Triage

The rule-based Triage Agent combines model predictions with anomaly persistence and sensor-data quality to determine maintenance priority.

| Priority | Prototype Condition | Recommended Action |
|---|---|---|
| NORMAL | No actionable concern detected | Continue monitoring |
| WATCH | RUL ≤ 60, isolated anomaly, or telemetry concern | Increase monitoring |
| HIGH | RUL ≤ 30, or persistent anomaly with RUL ≤ 60 | Request maintenance inspection |
| CRITICAL | RUL ≤ 15 | Request urgent maintenance review |

The agent also identifies insufficient or unreliable data and provides reasons for its decisions.

Thresholds are configurable prototype assumptions rather than certified aviation-maintenance limits.

### Automated Work-Order Management

When maintenance attention is required, the system automatically creates a draft work order containing:

- Engine identification and maintenance priority.
- Predicted RUL and anomaly evidence.
- Triggering rules and explanations.
- Recommended maintenance action.
- Creation and update timestamps.
- Work-order status and audit history.

Existing active orders are escalated rather than duplicated. Maintenance requests can be acknowledged and closed through human review.

## Interactive Dashboard

The application is built using **Streamlit** and provides a beginner-friendly interface for analyzing engine health.

Users can:

- Run guided simulations using historical NASA engine data.
- Enter individual engine sensor readings.
- Upload CSV files containing multiple engine observations.
- Monitor predicted RUL and anomaly trends.
- Understand maintenance warnings and recommended actions.
- Review, acknowledge, and close draft work orders.

All analysis uses the existing trained models and maintenance-decision pipeline rather than hardcoded predictions.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| RUL Prediction | Random Forest Regressor |
| Anomaly Detection | Isolation Forest |
| Feature Engineering | Causal rolling statistics and sensor-quality handling |
| Dashboard | Streamlit |
| Visualization | Altair, Matplotlib |
| Model Serialization | Joblib |
| Automated Testing | Pytest |

## Dataset

This project uses the **NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset**, specifically the **FD001** subset.

FD001 contains simulated turbofan engine degradation under one operating-condition regime and one fault-mode regime.

| Dataset Property | Description |
|---|---|
| Training engines | 100 |
| Test engines | 100 |
| Sensor measurements | 21 |
| Operating settings | 3 |
| Training trajectories | Run-to-failure |
| Test trajectories | Truncated before failure |

Dataset reference: [NASA Prognostics Center of Excellence — Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

Raw datasets and trained model binaries are excluded from Git version control.

## Getting Started

### Prerequisites

- Python 3.13 (the project was developed with Python 3.13.13).
- Git.
- The NASA C-MAPSS FD001 dataset.
- Compatible trained model bundles.

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd self-healing-machines
```

### 2. Create a virtual environment

For Windows PowerShell:

```powershell
python -m venv .venv
```

### 3. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The pinned development requirements have been used on Windows. Installation on other operating systems has not been independently verified.

### 4. Prepare the dataset and models

Place the FD001 data in:

```text
data/raw/
```

Place the saved model bundles in:

```text
models/
    fd001_rul_random_forest.joblib
    fd001_isolation_forest.joblib
```

The trained bundles are not included in the Git repository. They can be generated using the project's RUL and anomaly-modeling notebooks.

### 5. Launch the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL shown in the terminal, typically:

```text
http://localhost:8501
```

### 6. Run automated tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

The latest recorded local verification completed **189 passing tests** across the machine-learning backend, maintenance system, and dashboard workflows.

## Project Structure

```text
self-healing-machines/
|
|-- app.py                       # Streamlit application
|-- .streamlit/                  # Dashboard configuration
|
|-- data/raw/                    # Local FD001 datasets
|-- models/                      # Trained ML model bundles
|
|-- notebooks/                   # Data exploration and model development
|
|-- src/
|   |-- data_validation.py
|   |-- feature_engineering.py
|   |-- rul_inference.py
|   |-- anomaly_inference.py
|   |-- fleet_inference.py
|   |-- triage_agent.py
|   |-- work_orders.py
|   |-- maintenance_system.py
|   |-- dashboard_data.py
|   |-- dashboard_controller.py
|   |-- dashboard_inputs.py
|   |-- dashboard_journey.py
|   |-- dashboard_views.py
|   `-- dashboard_advanced.py
|
|-- scripts/                     # End-to-end demonstration
|-- tests/                       # Automated tests
|-- requirements.txt
`-- README.md
```

## Limitations

This system is a research and hackathon proof of concept.

- Models are trained for NASA C-MAPSS FD001 and may not generalize to other engines or operating conditions.
- RUL predictions contain errors and must not be interpreted as guaranteed safe operating limits.
- Anomaly scores indicate statistical deviations, not confirmed component failures.
- Maintenance thresholds are prototype engineering assumptions.
- The dashboard processes historical or user-supplied data, not real-time aircraft telemetry.
- Application state is primarily session-local and is not automatically persisted to a production database.
- Maintenance actions require human review; no physical repairs or aircraft-control commands are performed.

## Project Goal

**To transform engine sensor data into explainable predictions and actionable maintenance recommendations, helping maintenance teams identify potential deterioration earlier and make better-informed decisions.**

---

**Developed for the Tata Elxsi TELIPORT Hackathon.**
