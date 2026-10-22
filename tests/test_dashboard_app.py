"""Streamlit smoke checks with synthetic files; no real model binaries required."""

from pathlib import Path
import shutil

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app_inputs(tmp_path, model_factory, observation, monkeypatch):
    data_dir, models_dir = tmp_path / "data", tmp_path / "models"
    data_dir.mkdir(); models_dir.mkdir()
    data = pd.DataFrame([observation(e, c) for e in (3, 5) for c in range(1, 5)])
    for name in ("train_FD001.txt", "test_FD001.txt"):
        data.to_csv(data_dir / name, sep=" ", index=False, header=False)
    paths = model_factory(rul=20)
    for path, name in zip(paths, ("fd001_rul_random_forest.joblib", "fd001_isolation_forest.joblib")):
        shutil.copyfile(path, models_dir / name)
    monkeypatch.setenv("FLEET_DATA_DIR", str(data_dir))
    monkeypatch.setenv("FLEET_MODEL_DIR", str(models_dir))
    return data_dir, models_dir


def test_home_has_no_legacy_tools_and_demo_selects_source_and_engine(app_inputs):
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert not app.expander
    assert not app.radio
    assert "dashboard_controller" not in app.session_state
    assert not app.metric
    app.button(key="start_guided").click().run()
    assert not app.exception
    initial = app.session_state["guided_analysis"]
    assert initial.dataset_id == "FD001_TRAIN" and initial.engines == [3]
    assert initial.processed_count == 1
    app.button(key="guided_one").click().run()
    assert initial.processed_count == 2
    app.selectbox(key="guided_engine_FD001_TRAIN").set_value(5).run()
    assert not app.exception
    selected = app.session_state["guided_analysis"]
    assert selected is not initial
    assert selected.engines == [5] and selected.processed_count == 1
    assert all(r["inference"]["engine_id"] == 5 for r in selected.history)
    app.selectbox(key="guided_dataset").set_value("FD001_TEST").run()
    assert not app.exception
    test = app.session_state["guided_analysis"]
    assert test.dataset_id == "FD001_TEST" and test.processed_count == 1
    assert test.system is not selected.system
    assert test.orders()[0]["triggering_cycle"] == 1
    app.run()
    assert app.session_state["guided_analysis"] is test
    assert test.processed_count == 1
    app.button(key="journey_home").click().run()
    assert not app.expander and not app.radio
    app.button(key="start_guided").click().run()
    assert app.session_state["guided_analysis"] is test
    app.selectbox(key="guided_dataset").set_value("FD001_TRAIN").run()
    assert not app.exception
    restarted = app.session_state["guided_analysis"]
    assert restarted.dataset_id == "FD001_TRAIN" and restarted.processed_count == 1
    assert restarted is not initial and restarted is not selected


def test_missing_prerequisites_are_shown_without_fake_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEET_DATA_DIR", str(tmp_path / "absent"))
    monkeypatch.setenv("FLEET_MODEL_DIR", str(tmp_path / "absent"))
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert not app.error  # Home no longer loads hidden legacy simulations.
    app.button(key="start_guided").click().run()
    assert not app.exception
    assert any("selected demo dataset could not be loaded" in error.value for error in app.error)
    assert len(app.metric) == 0
