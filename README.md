# Self-Healing Machines 🚀

### Predictive Maintenance for a Connected Fleet

**Tata Elxsi TELIPORT Hackathon — Case Study 1**

## Project Overview

This project aims to build an end-to-end predictive maintenance system that monitors machine sensor readings, detects abnormal behavior, predicts Remaining Useful Life (RUL), and automatically generates maintenance work orders through a rule-based Triage Agent.

The initial implementation uses the NASA C-MAPSS FD001 turbofan engine dataset.

## Project Objectives

- Clean and validate engine sensor data.
- Generate rolling-window features to capture degradation trends.
- Detect anomalous engine behavior.
- Predict Remaining Useful Life (RUL) in operational cycles.
- Track ML experiments and support a retraining demonstration using MLflow.
- Automatically classify maintenance severity using a non-LLM rule-based agent.
- Generate maintenance work orders.
- Visualize fleet health through a Streamlit dashboard.

## Technology Stack

- **Language:** Python
- **Development:** VS Code, Jupyter
- **Data Processing:** pandas, NumPy
- **Machine Learning:** scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **MLOps (planned):** MLflow
- **Dashboard (planned):** Streamlit
- **Version Control:** Git and GitHub

## Dataset

NASA C-MAPSS FD001 contains simulated aircraft-engine run-to-failure sensor observations.

- 100 training engines
- 100 testing engines
- 21 sensor measurements
- 3 operational settings
- 1 operating condition
- 1 fault mode (HPC degradation)

The dataset is not included in this repository.

Obtain the NASA C-MAPSS dataset and place the FD001 files inside `data/raw/`:

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

## Project Structure

```text
self-healing-machines/
├── data/
│   └── raw/
├── notebooks/
│   └── 01_data_exploration.ipynb
├── src/
│   └── __init__.py
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
```

## Getting Started

Use Python 3.13 and create a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open `notebooks/01_data_exploration.ipynb` in VS Code and select the project's `.venv` kernel.

## Current Development Status

**Milestone 1 — Project Setup (in progress)**

The first Jupyter notebook successfully loads and inspects the FD001 training dataset.

Later milestones will implement the ML models, MLOps workflow, triage agent, work-order generation, Streamlit dashboard, and integrated pipeline.

## Development Principles

- Prevent data leakage through engine-level validation splitting.
- Use only information available up to the current prediction cycle.
- Preserve the official test dataset for final evaluation.
- Keep raw data unchanged.
- Develop reusable, testable Python modules.
- Track development through milestone-based Git commits.

## License and Dataset Attribution

Dataset: NASA C-MAPSS simulated turbofan engine degradation data.

Reference: Saxena, A., Goebel, K., Simon, D., and Eklund, N. (2008), *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*.

The project's software license has not yet been selected.