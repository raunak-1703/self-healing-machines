from pathlib import Path
import os
import shutil

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def progressive_files(tmp_path, model_factory, observation, monkeypatch):
    data_dir, model_dir = tmp_path / "data", tmp_path / "models"
    data_dir.mkdir(); model_dir.mkdir()
    frame = pd.DataFrame([observation(e, c) for e in (3, 5) for c in range(1, 7)])
    for name in ("train_FD001.txt", "test_FD001.txt"):
        frame.to_csv(data_dir / name, sep=" ", index=False, header=False)
    for path, name in zip(model_factory(rul=100), ("fd001_rul_random_forest.joblib", "fd001_isolation_forest.joblib")):
        shutil.copyfile(path, model_dir / name)
    monkeypatch.setenv("FLEET_DATA_DIR", str(data_dir)); monkeypatch.setenv("FLEET_MODEL_DIR", str(model_dir))
    return frame


def test_landing_guided_inline_request_escalation_review_rerun_resume_reset(progressive_files, monkeypatch):
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    assert not app.exception
    assert app.title[0].value == "Understand Your Engine's Health"
    assert app.button(key="start_guided").label == "Try a Guided Demo"
    assert app.button(key="start_manual").label == "Enter Engine Readings"
    assert app.button(key="start_csv").label == "Upload Engine Data"
    assert "guided_analysis" not in app.session_state
    app.button(key="start_guided").click().run()
    assert not app.exception
    analysis = app.session_state["guided_analysis"]
    assert analysis.processed_count == 1
    monkeypatch.setattr(analysis.system.fleet.rul_model, "predict",
        lambda X: [50 if X["cycle"].iloc[0] == 2 else 25 if X["cycle"].iloc[0] == 3 else 12])
    monkeypatch.setattr(analysis.system.fleet.anomaly.model, "score_samples", lambda X: [-.4])
    for expected in ("WATCH", "HIGH", "CRITICAL"):
        app.button(key="continue_guided").click().run()
        assert not app.exception
        assert analysis.latest[3]["triage"]["severity"] == expected
        assert any(s.value == "What changed and why?" for s in app.subheader)
        assert len(app.get("vega_lite_chart")) == 2
    assert [r["inference"]["cycle"] for r in analysis.history] == [1, 2, 3, 4]
    assert any(s.value == "Your maintenance request" for s in app.subheader)
    assert len(analysis.orders()) == 1
    app.run()
    assert len(analysis.orders()) == 1 and analysis.processed_count == 4
    app.text_area(key="guided_review_note").set_value("Reviewed this draft in the guided demo")
    next(b for b in app.button if b.label == "Save review").click().run()
    assert not app.exception and analysis.orders()[0]["status"] == "ACKNOWLEDGED"
    app.text_area(key="guided_review_note").set_value("Demo review completed")
    next(b for b in app.button if b.label == "Save review").click().run()
    assert not app.exception and analysis.orders()[0]["status"] == "CLOSED"
    app.button(key="journey_home").click().run()
    app.button(key="start_guided").click().run()
    assert analysis.processed_count == 4
    app.button(key="restart_guided").click().run()
    assert not app.exception and "guided_analysis" not in app.session_state
    assert app.title[0].value == "Understand Your Engine's Health"


def test_demo_uses_selected_files_and_only_their_engines(progressive_files):
    test_file = Path(os.environ["FLEET_DATA_DIR"]) / "test_FD001.txt"
    test_data = progressive_files.copy()
    test_data["engine_id"] = test_data.engine_id.map({3: 7, 5: 9})
    test_data.to_csv(test_file, sep=" ", index=False, header=False)
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    app.button(key="start_guided").click().run()
    training = app.session_state["guided_analysis"]
    app.selectbox(key="guided_dataset").set_value("FD001_TEST").run()
    assert not app.exception
    assert app.selectbox(key="guided_engine_FD001_TEST").options == ["Engine 7", "Engine 9"]
    test = app.session_state["guided_analysis"]
    assert test.dataset_id == "FD001_TEST" and test.engines == [7]
    assert test.processed_count == 1 and test.total_count == 6
    assert test.system is not training.system
    app.selectbox(key="guided_engine_FD001_TEST").set_value(9).run()
    assert not app.exception
    selected = app.session_state["guided_analysis"]
    assert selected.engines == [9] and selected.processed_count == 1
    app.button(key="continue_guided").click().run()
    assert not app.exception
    assert all(r["inference"]["engine_id"] == 9 for r in selected.history)
    assert [r["inference"]["cycle"] for r in selected.history] == list(range(1, selected.processed_count + 1))
    assert len(app.get("vega_lite_chart")) == 2
    test_file.unlink()
    app.run()
    assert not app.exception and app.error
    assert not app.get("vega_lite_chart")  # Never display stale results for a missing source.


def test_manual_form_inline_result_duplicate_rejection_and_source_isolation(progressive_files):
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    app.button(key="start_guided").click().run()
    demo = app.session_state["guided_analysis"]
    app.button(key="journey_home").click().run()
    app.button(key="start_manual").click().run()
    app.button(key="manual_example").click().run()
    assert not app.exception
    next(b for b in app.button if b.label == "Analyze Reading").click().run()
    assert not app.exception
    manual = app.session_state["manual_analysis"]
    assert len(manual.history) == 1 and demo.processed_count == 1
    assert manual.system is not demo.system
    assert len(app.get("vega_lite_chart")) == 2
    assert any("reading 2" in message.value for message in app.info)
    next(b for b in app.button if b.label == "Analyze Reading").click().run()
    assert not app.exception and len(manual.history) == 1
    assert any("reading 2 next" in message.value for message in app.error)


def test_manual_examples_select_engine_full_history_and_isolate_datasets(progressive_files):
    test_data = progressive_files.copy()
    test_data["sensor_2"] += 1
    test_data.to_csv(Path(os.environ["FLEET_DATA_DIR"]) / "test_FD001.txt",
                     sep=" ", index=False, header=False)
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    app.button(key="start_manual").click().run()
    app.selectbox(key="manual_example_engine_FD001_TRAIN").set_value(5).run()
    for cycle in range(1, 7):
        app.button(key="manual_example").click().run()
        assert not app.exception
        assert app.text_input(key="manual_engine_id").value == "5"
        assert app.text_input(key="manual_cycle").value == str(cycle)
        # Loading a sample never consumes it; only Analyze Reading advances history.
        assert len(app.session_state["manual_analysis"].history) == cycle - 1
        next(b for b in app.button if b.label == "Analyze Reading").click().run()
        assert not app.exception
    training = app.session_state["manual_analysis"]
    assert training.next_cycle(5) == 7
    assert app.button(key="manual_example").disabled
    assert any("All 6 recorded readings" in message.value for message in app.info)
    app.selectbox(key="manual_example_engine_FD001_TRAIN").set_value(3).run()
    app.button(key="manual_example").click().run()
    assert app.text_input(key="manual_engine_id").value == "3"
    assert app.text_input(key="manual_cycle").value == "1"
    app.selectbox(key="manual_dataset").set_value("FD001_TEST").run()
    app.selectbox(key="manual_example_engine_FD001_TEST").set_value(5).run()
    app.button(key="manual_example").click().run()
    expected = test_data.loc[test_data.engine_id.eq(5)].iloc[0]
    assert float(app.text_input(key="manual_sensor_2").value) == expected.sensor_2
    next(b for b in app.button if b.label == "Analyze Reading").click().run()
    assert not app.exception
    test = app.session_state["manual_analysis"]
    assert test is not training and test.system is not training.system
    assert test.next_cycle(5) == 2 and training.next_cycle(5) == 7
    app.button(key="journey_home").click().run()
    app.button(key="start_manual").click().run()
    assert app.session_state["manual_analysis"] is test
    assert app.selectbox(key="manual_example_engine_FD001_TEST").value == 5
    app.selectbox(key="manual_dataset").set_value("FD001_TRAIN").run()
    assert app.session_state["manual_analysis"] is training


def test_actual_csv_upload_inline_results_and_duplicate_import_prevention(progressive_files):
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    app.button(key="start_csv").click().run()
    payload = progressive_files.to_csv(index=False).encode()
    app.file_uploader(key="engine_csv_upload").upload("engines.csv", payload, "text/csv").run()
    assert not app.exception
    app.button(key="analyze_csv").click().run()
    assert not app.exception
    analysis = app.session_state["csv_analysis"]
    assert analysis.completed and analysis.processed_count == 12
    assert analysis.engines == [3, 5]
    assert app.button(key="analyze_csv").disabled
    assert any(m.label == "Engines analyzed" and m.value == "2" for m in app.metric)
    assert len(app.get("vega_lite_chart")) == 2
    app.run()
    assert analysis.processed_count == 12
    app.button(key="restart_csv").click().run()
    assert not app.exception and "csv_analysis" not in app.session_state


def test_invalid_csv_feedback_does_not_start_analysis(progressive_files):
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    app.button(key="start_csv").click().run()
    app.file_uploader(key="engine_csv_upload").upload("bad.csv", b"engine_id,cycle\n3,1\n", "text/csv").run()
    assert not app.exception
    assert app.button(key="analyze_csv").disabled
    assert any("Please check your file" in e.value for e in app.error)
    assert "csv_analysis" not in app.session_state
