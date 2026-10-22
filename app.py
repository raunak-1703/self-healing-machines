"""Progressive analysis workspace; all predictions/requests use the existing backend."""

import os
from pathlib import Path

import streamlit as st

from src.dashboard_controller import DashboardController
from src.dashboard_data import DATASETS, load_fd001
from src.dashboard_inputs import ManualAnalysis, csv_template, parse_csv, predictions_csv, upload_id
from src.dashboard_journey import fleet_summary, request_details, results
from src.data_validation import SCHEMA, SETTINGS, SENSORS
from src.maintenance_system import MaintenanceSystem

ROOT = Path(__file__).resolve().parent


def system_factory():
    folder = Path(os.environ.get("FLEET_MODEL_DIR", ROOT / "models"))
    paths = (folder / "fd001_rul_random_forest.joblib", folder / "fd001_isolation_forest.joblib")
    if any(not p.is_file() for p in paths):
        raise FileNotFoundError("The saved analysis models are missing. Add the existing model files to the models folder; this app will not train or replace them.")
    return lambda: MaintenanceSystem(*paths)


@st.cache_data(show_spinner=False)
def cached_observations(path, modified_ns, size):
    # Cache observations only; mutable model and maintenance state stay session-local.
    return load_fd001(path)


def historical_data(dataset_id="FD001_TRAIN"):
    path = Path(os.environ.get("FLEET_DATA_DIR", ROOT / "data/raw")) / DATASETS[dataset_id]["filename"]
    stat = path.stat()
    return cached_observations(str(path), stat.st_mtime_ns, stat.st_size)


def example_data():
    try:
        data = historical_data()
        engines = [e for e in (3, 5) if e in set(data.engine_id)] or [int(data.engine_id.iloc[0])]
        return data.loc[data.engine_id.isin(engines)].groupby("engine_id", sort=True).head(5)
    except (OSError, ValueError):
        return None


def go(page):
    st.session_state["journey_page"] = page
    st.rerun()


def notice():
    message = st.session_state.pop("journey_notice", None)
    if message:
        getattr(st, message[0])(message[1])


def home():
    st.title("Understand Your Engine's Health")
    st.write("Check how much operating life an engine may have left, spot unusual sensor readings, and see when maintenance should be reviewed.")
    a, b, c = st.columns(3)
    with a, st.container(border=True):
        st.caption("RECOMMENDED FOR YOUR FIRST VISIT")
        st.subheader("Try a Guided Demo")
        st.write("See how an engine changes from normal operation to needing maintenance.")
        if st.button("Try a Guided Demo", type="primary", key="start_guided", width="stretch"):
            go("guided")
    with b, st.container(border=True):
        st.caption("USE YOUR OWN MEASUREMENTS")
        st.subheader("Enter Engine Readings")
        st.write("Enter readings from an engine to check its condition.")
        if st.button("Enter Engine Readings", key="start_manual", width="stretch"):
            go("manual")
    with c, st.container(border=True):
        st.caption("ANALYZE A FILE")
        st.subheader("Upload Engine Data")
        st.write("Upload a CSV file to analyze multiple engine readings.")
        if st.button("Upload Engine Data", key="start_csv", width="stretch"):
            go("csv")
    saved = [(label, page, st.session_state.get(key)) for label, page, key in (
        ("Guided demo", "guided", "guided_analysis"),
        ("Entered readings", "manual", "manual_analysis"),
        ("Uploaded file", "csv", "csv_analysis"))]
    saved = [(label, page, analysis) for label, page, analysis in saved if analysis is not None and analysis.latest]
    if saved:
        st.subheader("Your current analyses")
        for label, page, analysis in saved:
            attention = sum(r["triage"]["severity"] != "NORMAL" for r in analysis.latest.values())
            urgent = sum(r["triage"]["severity"] == "CRITICAL" for r in analysis.latest.values())
            with st.container(border=True):
                st.write(f"**{label}:** {len(analysis.latest)} engine(s) analyzed, {attention} need attention, {urgent} need urgent review.")
                if st.button(f"Resume {label.lower()}", key=f"resume_{page}"):
                    go(page)
    st.caption("A historical demonstration and decision-support prototype. Predictions are estimates; maintenance requests need human review.")


def analyze_replay(analysis, *, important=False, readings=None):
    progress = st.progress(analysis.processed_count / analysis.total_count, text="Analyzing readings in order...")
    try:
        if important:
            outcome = analysis.continue_to_change(on_progress=lambda done, limit: progress.progress(
                analysis.processed_count / analysis.total_count, text=f"{analysis.processed_count} readings analyzed"))
            message = ("The next important change is shown below." if outcome["event"] else
                       "All available readings have been analyzed." if outcome["completed"] else
                       "Analysis paused safely. Continue to look for the next important change.")
        else:
            analysis.advance(readings or analysis.max_chunk_ticks,
                on_progress=lambda done, limit: progress.progress(analysis.processed_count / analysis.total_count))
            message = "All available readings have been analyzed." if analysis.completed else "The next readings have been analyzed. Your results are below."
        st.session_state["journey_notice"] = ("success", message)
    except Exception as error:
        st.session_state["journey_notice"] = ("error", "This reading could not be analyzed. Completed readings are kept; no reading was skipped. " + str(error))
    st.rerun()


def guided():
    st.title("Watch Your Engine's Health")
    st.write("Start demo  >  Watch engine health  >  See a maintenance warning  >  Review the request")
    previous = st.session_state.get("guided_analysis")
    saved_source = st.session_state.get("guided_source", previous.dataset_id if previous is not None else "FD001_TRAIN")
    dataset_id = st.selectbox("Demo dataset", list(DATASETS), index=list(DATASETS).index(saved_source),
        format_func=lambda key: "Training data (FD001)" if key == "FD001_TRAIN" else "Test data (FD001)",
        key="guided_dataset")
    st.session_state["guided_source"] = dataset_id
    st.caption(DATASETS[dataset_id]["description"])
    try:
        data = historical_data(dataset_id)
    except (OSError, ValueError) as error:
        st.error("The selected demo dataset could not be loaded. " + str(error))
        return
    engines = sorted(int(engine) for engine in data.engine_id.unique())
    saved_engines = st.session_state.get("guided_engine_choices", {})
    saved_engine = saved_engines.get(dataset_id, previous.engines[0]
        if previous is not None and previous.dataset_id == dataset_id else 3)
    engine = st.selectbox("Demo engine", engines, index=engines.index(saved_engine) if saved_engine in engines else 0,
        format_func=lambda value: f"Engine {value}", key=f"guided_engine_{dataset_id}")
    st.session_state["guided_engine_choices"] = {**saved_engines, dataset_id: engine}
    st.caption(f"Real historical NASA FD001 data, Engine {engine}. Every intermediate reading is analyzed by the saved models.")
    st.caption("Changing the dataset or engine starts a new demo and replaces the previous demo's progress and maintenance requests.")
    analysis = st.session_state.get("guided_analysis")
    if analysis is None or analysis.dataset_id != dataset_id or analysis.engines != [engine]:
        try:
            with st.spinner("Preparing your guided demo..."):
                candidate = DashboardController(data, dataset_id, [engine], system_factory())
                candidate.next_tick()
            st.session_state["guided_analysis"] = analysis = candidate
            st.session_state.pop("journey_notice", None)
        except Exception as error:
            st.error("The guided demo could not start. " + str(error))
            return
    primary, secondary = st.columns([3, 1])
    if primary.button("Continue Analysis", type="primary", key="continue_guided", disabled=analysis.completed):
        analyze_replay(analysis, important=True)
    if secondary.button("Start Over", key="restart_guided"):
        del st.session_state["guided_analysis"]
        go("home")
    st.progress(analysis.processed_count / analysis.total_count,
                text=f"{analysis.processed_count} of {analysis.total_count} historical readings analyzed")
    st.caption("Continue Analysis follows the readings until the next higher concern, maintenance-request change, or end of history. It can pause safely on longer histories.")
    if analysis.completed:
        st.success("You have reached the end of this engine's recorded history. Review the request below or start over.")
    notice()
    results(analysis, prefix="guided")
    with st.expander("Advanced Simulation Controls"):
        if st.button("Analyze the next reading", key="guided_one", disabled=analysis.completed):
            analyze_replay(analysis, readings=1)
        if st.button("Analyze the next 10 readings", key="guided_ten", disabled=analysis.completed):
            analyze_replay(analysis, readings=10)
        st.caption("Each command is bounded; the next-important-change action analyzes at most 200 readings and never skips a reading.")
        import json
        st.download_button("Download saved progress", json.dumps(analysis.export_state(), allow_nan=False),
                           file_name="guided_progress.json", mime="application/json")


def manual():
    st.title("Enter Engine Readings")
    st.write("Add one reading, then see the engine's condition and any maintenance request right here.")
    st.caption("Use measurements in the NASA FD001 format. Sensor labels do not establish physical units or compatibility with real aircraft.")
    st.caption("Not sure what to enter? Use the NASA example below. Do not guess measurements; these sensor names follow the dataset, not labeled aircraft instruments.")
    source = st.selectbox("NASA example dataset", list(DATASETS),
        index=list(DATASETS).index(st.session_state.get("manual_example_source", "FD001_TRAIN")),
        format_func=lambda key: "Training data (FD001)" if key == "FD001_TRAIN" else "Test data (FD001)",
        key="manual_dataset")
    st.caption("Choose an example engine, then load its next reading into the form. Analyze Reading saves it and advances to the next reading. Each dataset has a separate manual workspace; switching engines preserves their individual histories.")
    runs = st.session_state.get("manual_runs", {})
    if not runs and "manual_analysis" in st.session_state:
        runs[st.session_state.get("manual_example_source", "FD001_TRAIN")] = st.session_state["manual_analysis"]
    if source not in runs:
        try:
            runs[source] = ManualAnalysis(system_factory())
        except Exception as error:
            st.error(str(error)); return
    st.session_state["manual_runs"] = runs
    st.session_state["manual_analysis"] = analysis = runs[source]
    st.session_state["manual_example_source"] = source
    try:
        example = historical_data(source)
    except (OSError, ValueError) as error:
        example = None
        st.info("NASA examples are unavailable for this dataset. You can still enter your own readings. " + str(error))
    selection = (source, None)
    if example is not None:
        engines = sorted(int(value) for value in example.engine_id.unique())
        choices = st.session_state.get("manual_engine_choices", {})
        saved_engine = choices.get(source, engines[0])
        engine = st.selectbox("NASA example engine", engines,
            index=engines.index(saved_engine) if saved_engine in engines else 0,
            format_func=lambda value: f"Engine {value}", key=f"manual_example_engine_{source}")
        st.session_state["manual_engine_choices"] = {**choices, source: engine}
        selection = (source, engine)
    if st.session_state.get("manual_example_selection") != selection:
        for field in SCHEMA:
            st.session_state.pop(f"manual_{field}", None)
        st.session_state["manual_example_selection"] = selection
        st.session_state.pop("journey_notice", None)
    if example is not None:
        engine_rows = example.loc[example.engine_id.eq(engine)]
        cycle = analysis.next_cycle(engine)
        row = engine_rows.loc[engine_rows.cycle.eq(cycle)] if cycle is not None else engine_rows.head(1)
        if row.empty:
            st.info(f"All {len(engine_rows)} recorded readings for Engine {engine} have been used. Choose another engine or start over.")
        else:
            st.caption(f"Next NASA example: Engine {engine}, reading {int(row.iloc[0]['cycle'])} of {int(engine_rows.cycle.max())}.")
        a, b = st.columns(2)
        with a:
            if st.button("Use next NASA example reading", key="manual_example", disabled=row.empty):
                for field, value in row.iloc[0].items():
                    st.session_state[f"manual_{field}"] = str(int(value)) if field in ("engine_id", "cycle") else str(value)
        with b:
            st.download_button("Download genuine NASA example CSV", csv_template(engine_rows),
                file_name=f"{source.lower()}_engine_{engine}.csv", mime="text/csv")
        st.caption("These are genuine historical readings for the selected engine. Loading the example fills the form; it does not submit or invent a reading.")
    st.download_button("Download blank CSV template", csv_template(), file_name="engine_readings_template.csv", mime="text/csv", key="manual_template")
    if analysis.latest:
        st.info("Next expected readings: " + "; ".join(f"Engine {e}: reading {analysis.next_cycle(e)}" for e in analysis.engines))
    st.caption("A reading number is the engine's operating step (cycle). Continue with consecutive numbers so recent readings remain meaningful. The first few readings may be less reliable. Leave unavailable measurements blank.")
    with st.form("manual_reading_form"):
        st.subheader("Engine identity")
        a, b = st.columns(2)
        with a:
            st.text_input("Engine ID", key="manual_engine_id", help="A positive whole number identifying this engine within this manual analysis.")
        with b:
            st.text_input("Reading number (cycle)", key="manual_cycle", help="For an existing engine, use the next expected reading number shown above.")
        st.subheader("Operating conditions")
        for column, field in zip(st.columns(3), SETTINGS):
            with column:
                st.text_input(field.replace("_", " ").title(), key=f"manual_{field}")
        st.subheader("Sensor readings")
        for start in range(0, len(SENSORS), 3):
            for column, field in zip(st.columns(3), SENSORS[start:start+3]):
                with column:
                    st.text_input(field.replace("_", " ").title(), key=f"manual_{field}")
        submitted = st.form_submit_button("Analyze Reading", type="primary")
    if submitted:
        try:
            analysis.submit({field: st.session_state[f"manual_{field}"] for field in SCHEMA})
            st.session_state["journey_notice"] = ("success", "Your reading has been analyzed. The result and any request are below.")
        except Exception as error:
            st.session_state["journey_notice"] = ("error", str(error))
        st.rerun()
    notice()
    results(analysis, prefix="manual")
    if st.button("Start Over", key="restart_manual"):
        del st.session_state["manual_analysis"]
        st.session_state.get("manual_runs", {}).pop(source, None)
        for field in SCHEMA:
            st.session_state.pop(f"manual_{field}", None)
        go("home")


def csv_analysis():
    st.title("Upload Engine Data")
    st.write("Upload a CSV with consecutive readings for each engine. Your results and maintenance requests will appear below.")
    st.download_button("Download CSV template", csv_template(), file_name="engine_readings_template.csv", mime="text/csv")
    example = example_data()
    if example is not None:
        st.download_button("Download genuine NASA example CSV", csv_template(example), file_name="nasa_example.csv", mime="text/csv")
    st.caption("Include the template's 26 columns: engine ID, cycle, three operating settings and 21 sensors. Do not include true remaining-life labels. Limit: 5 MB and 5,000 readings; longer files can be split.")
    uploaded = st.file_uploader("Choose or drop your engine CSV here", type=["csv"], key="engine_csv_upload")
    data, source = None, None
    if uploaded is not None:
        try:
            payload = uploaded.getvalue()
            data, source = parse_csv(payload), upload_id(payload)
            st.success(f"File checked: {len(data):,} readings for {data.engine_id.nunique()} engine(s).")
            st.dataframe(data.head(5), hide_index=True, width="stretch")
            st.caption("Preview of the first five readings. Files are sorted within each engine; duplicate or skipped reading numbers are rejected.")
        except ValueError as error:
            st.error("Please check your file. " + str(error))
    analysis = st.session_state.get("csv_analysis")
    same = analysis is not None and analysis.dataset_id == source
    if st.button("Analyze File", type="primary", key="analyze_csv", disabled=data is None or same):
        try:
            candidate = DashboardController(data, source, sorted(data.engine_id.unique()), system_factory())
            st.session_state["csv_analysis"] = analysis = candidate
            analyze_replay(analysis)
        except Exception as error:
            st.error("This file could not be analyzed. " + str(error))
    if analysis is not None:
        if same:
            st.caption("This file is already part of the current analysis. Continue below; rereading the page will not import it again.")
        elif source is not None:
            st.warning("The results below belong to your previous file until you choose Analyze File. Starting a new file replaces that file's analysis and requests.")
        if not analysis.completed and st.button("Continue Analysis", type="primary", key="continue_csv"):
            analyze_replay(analysis)
        st.progress(analysis.processed_count / analysis.total_count,
                    text=f"{analysis.processed_count} of {analysis.total_count} readings analyzed")
        if analysis.completed:
            st.success("File analysis complete. The most urgent engines and their requests are shown below.")
        notice()
        results(analysis, prefix="csv")
        st.download_button("Download predictions and maintenance assessments", predictions_csv(analysis),
                           file_name="engine_assessments.csv", mime="text/csv")
        st.caption(f"Maintenance requests created in this file analysis: {len(analysis.orders())}")
        if st.button("Start Over", key="restart_csv"):
            del st.session_state["csv_analysis"]
            go("home")


def maintenance_center():
    st.title("Maintenance Center")
    contexts = {label: st.session_state.get(key) for label, key in [
        ("Guided demo", "guided_analysis"), ("Entered readings", "manual_analysis"),
        ("Uploaded file", "csv_analysis")]}
    contexts = {label: value for label, value in contexts.items() if value is not None}
    if not contexts:
        st.info("Start an analysis first. Maintenance requests will appear alongside its results."); return
    source = st.selectbox("Which analysis would you like to review?", list(contexts), key="center_source")
    analysis = contexts[source]
    orders = analysis.orders()
    if not orders:
        st.info("No maintenance requests have been created for this analysis."); return
    engines = sorted({o["engine_id"] for o in orders})
    engine = st.selectbox("Engine", engines, key="center_engine")
    engine_orders = [o for o in orders if o["engine_id"] == engine]
    labels = {o["work_order_id"]: f"Created at reading {o['triggering_cycle']} - {o['status'].replace('_', ' ').title()}"
              for o in engine_orders}
    order_id = st.selectbox("Maintenance request", list(labels), format_func=lambda key: labels[key], key="center_order")
    request_details(analysis, engine, prefix="center", order_id=order_id)


def main():
    st.set_page_config(page_title="Self-Healing Machines | Understand Your Engine's Health", page_icon=":material/settings:", layout="wide")
    st.markdown("""<style>
    .block-container {max-width: 1440px; padding: 5.5rem 2rem 3rem;}
    h1 {font-size: clamp(1.9rem, 3vw, 2.75rem) !important; letter-spacing: -.045em; font-weight: 700;}
    h2, h3 {letter-spacing: -.025em;}
    .app-brand {display: flex; flex-wrap: wrap; align-items: center; gap: .65rem 1rem;
        margin-bottom: 1.8rem; padding: 1rem 1.25rem; border: 1px solid #2b3040;
        border-radius: 14px; background: linear-gradient(115deg, #1b1930, #131720);}
    .brand-name {color: #eeeaff; font-size: .9rem; font-weight: 750; letter-spacing: .1em;}
    .brand-description {color: #aeb9ce; font-size: .78rem; letter-spacing: .08em;}
    .brand-dot {height: 9px; width: 9px; border-radius: 50%; background: #a899ff; box-shadow: 0 0 16px #a899ff55;}
    .health-card {background: linear-gradient(145deg, #191e29, #141821); border: 1px solid #2b3344;
        border-radius: 16px; padding: 22px; min-height: 132px; margin-bottom: 12px;
        box-shadow: 0 8px 24px #00000020;}
    .health-card p {color: #a3adbf; font-size: .78rem; font-weight: 600; letter-spacing: .03em; margin: 0 0 14px;}
    .health-card strong {font-size: 1.2rem; line-height: 1.5; overflow-wrap: anywhere;}
    @media (max-width: 640px) {
        .block-container {padding: 5rem 1rem 2rem;}
        .app-brand {padding: 1rem; gap: .5rem;}
        .brand-description {width: 100%; padding-left: 1.05rem; font-size: .7rem;}
    }
    </style>""", unsafe_allow_html=True)
    st.markdown('<div class="app-brand"><span class="brand-dot"></span>'
                '<span class="brand-name">SELF-HEALING MACHINES</span>'
                '<span class="brand-description">ENGINE HEALTH ASSISTANT</span></div>', unsafe_allow_html=True)
    page = st.session_state.get("journey_page", "home")
    if page != "home":
        a, b, _ = st.columns([1, 2, 4])
        if a.button("Home", key="journey_home"):
            go("home")
        if b.button("Maintenance Center", key="open_maintenance_center"):
            go("maintenance")
    if page == "guided":
        guided()
    elif page == "manual":
        manual()
    elif page == "csv":
        csv_analysis()
    elif page == "maintenance":
        maintenance_center()
    else:
        home()
    st.divider()
    st.caption("Estimates and unusual readings are uncertain, not fault diagnoses. Maintenance requests are drafts for human review. This prototype does not control or repair aircraft. Progress is stored only in this browser session.")


if __name__ == "__main__":
    main()
