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

**Planned:**
- Remaining Useful Life prediction.
- Anomaly detection and health monitoring.
- Maintenance recommendation logic.
- Streamlit fleet monitoring dashboard.
- End-to-end streaming simulation.

## Project Structure

```text
self-healing-machines/
├── data/raw/                 # Local dataset files (Git-ignored)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_data_validation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_validation.py
│   └── feature_engineering.py
├── tests/
│   ├── test_data_validation.py
│   ├── test_feature_engineering.py
│   └── test_streaming_state.py
├── requirements.txt
└── README.md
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

## Status

**Milestone 2 — Data engineering and automated testing implemented.**

RUL prediction and the application dashboard are not yet implemented.