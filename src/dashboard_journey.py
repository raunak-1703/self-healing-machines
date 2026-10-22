"""Plain-language, contextual results. This module translates, never decides."""

from html import escape

import pandas as pd
import streamlit as st

from src.dashboard_views import COLORS, _time_series
from src.data_validation import SENSORS
from src.triage_agent import SEVERITIES


CONDITIONS = {"NORMAL": "Operating normally", "WATCH": "Monitor more closely",
              "HIGH": "Maintenance inspection recommended", "CRITICAL": "Urgent maintenance review"}
REQUEST_STATUS = {"PENDING_REVIEW": "Waiting for review", "ACKNOWLEDGED": "Acknowledged", "CLOSED": "Closed"}
RULE_EXPLANATIONS = {
    "RUL_WATCH": "The estimated remaining life is within the closer-monitoring range.",
    "RUL_HIGH": "The estimated remaining life has reached the maintenance inspection range.",
    "RUL_CRITICAL": "The estimated remaining life has reached the urgent-review range.",
    "PERSISTENT_ANOMALY_LOW_RUL": "Unusual readings have continued while estimated remaining life is low.",
    "ANOMALY_PERSISTENT": "Unusual sensor behavior has continued for several consecutive readings.",
    "ANOMALY_ISOLATED": "The latest reliable reading looks unusual compared with the model's reference.",
    "ANOMALY_WARMUP_PROVISIONAL": "The system is still collecting initial readings; unusual behavior is not yet reliable.",
    "DATA_QUALITY_CONCERN": "Some required readings are missing, repaired or unreliable, so interpret this result with extra care.",
    "INSUFFICIENT_DATA": "There is not enough reliable information to rely on the remaining-life estimate.",
    "ROLLING_WINDOW_INCOMPLETE": "More usable sensor readings are needed for a complete recent history.",
    "NO_ACTIONABLE_CONCERN": "No concern requiring action was detected in the readings analyzed so far.",
}


def plain_text(text):
    for old, new in [("low-RUL", "remaining-life"), ("RUL", "remaining life"),
                     ("telemetry", "sensor data"), ("INSUFFICIENT_DATA", "not enough reliable information"),
                     ("model evidence", "the analysis"), ("prototype", "demonstration system")]:
        text = text.replace(old, new)
    return text


def latest_change(records):
    previous = "NORMAL"
    change = None
    for record in records:
        severity = record["triage"]["severity"]
        if (record["order_event"] in ("CREATED", "ESCALATED")
                or SEVERITIES.index(severity) > SEVERITIES.index(previous)):
            change = record
        previous = severity
    return change


def fleet_summary(analysis):
    """Rank already-decided conditions; do not recompute maintenance rules."""
    records = sorted(analysis.latest.values(),
                     key=lambda r: (-SEVERITIES.index(r["triage"]["severity"]), r["inference"]["engine_id"]))
    if not records:
        return
    a, b, c, d = st.columns(4)
    a.metric("Engines analyzed", len(records))
    b.metric("Need attention", sum(r["triage"]["severity"] != "NORMAL" for r in records))
    c.metric("Need maintenance review", sum(r["triage"]["severity"] in ("HIGH", "CRITICAL") for r in records))
    d.metric("Need urgent review", sum(r["triage"]["severity"] == "CRITICAL" for r in records))
    if len(records) > 1:
        st.write("**Most concerning engines first**")
        st.dataframe(pd.DataFrame([{
            "Engine": r["inference"]["engine_id"],
            "Engine condition": CONDITIONS[r["triage"]["severity"]],
            "Estimated cycles remaining": round(r["inference"]["predicted_rul"], 2),
            "Information": ("Not enough reliable information" if r["triage"]["decision_status"] == "INSUFFICIENT_DATA" else "Available"),
        } for r in records]), hide_index=True, width="stretch")


def request_details(analysis, engine, *, prefix, order_id=None):
    orders = [o for o in analysis.orders() if o["engine_id"] == engine]
    if not orders:
        return
    # Active request first; retain closed records as a visible audit.
    active = [o for o in orders if o["status"] != "CLOSED"]
    order = next((o for o in orders if o["work_order_id"] == order_id), None) if order_id else (active or orders)[-1]
    if order is None:
        return
    st.subheader("Your maintenance request")
    st.write(f"**Engine {engine} · {REQUEST_STATUS[order['status']]}**")
    st.write(plain_text(order["recommended_action"]))
    st.caption("This is a draft recommendation for a person to review. The application does not perform repairs or aircraft-control actions.")
    with st.expander("Request details and review actions"):
        st.write(f"**Created at reading {order['triggering_cycle']}** · {order['created_at']}")
        for reason in order["explanation"]:
            st.write("- " + plain_text(reason))
        for event in order["audit_trail"]:
            label = {"CREATED": "Request created", "ESCALATED": "Maintenance priority increased",
                     "ACKNOWLEDGED": "Request acknowledged", "CLOSED": "Request closed"}.get(event["event"], event["event"])
            st.write(f"**{label}**" + (f" at reading {event['cycle']}" if "cycle" in event else "") + f" · {event['timestamp']}")
            if event.get("note"):
                st.caption(event["note"])
        if order["status"] != "CLOSED":
            with st.form(f"{prefix}_request_review_{order['work_order_id']}"):
                choices = ["Acknowledge request", "Close request"] if order["status"] == "PENDING_REVIEW" else ["Close request"]
                action = st.selectbox("What would you like to record?", choices, key=f"{prefix}_review_action")
                note = st.text_area("Review note (required)", key=f"{prefix}_review_note",
                                    help="Explain what you reviewed or why you are closing this draft.")
                submit = st.form_submit_button("Save review", type="primary")
            if submit:
                try:
                    if action == "Acknowledge request":
                        analysis.acknowledge(order["work_order_id"], note)
                    else:
                        analysis.close(order["work_order_id"], note)
                    st.session_state["journey_notice"] = ("success", "Your review was recorded.")
                except ValueError:
                    st.session_state["journey_notice"] = ("error", "Please add a review note before saving.")
                st.rerun()
        else:
            st.success("This request was explicitly closed. Its history has been kept.")
        st.caption("Local demonstration only: no identity verification or authorization is provided.")
        st.caption(f"Request identifier: {order['work_order_id']}")


def results(analysis, *, prefix, focus=None):
    if not analysis.latest:
        st.info("Ready when you are. Analyze a reading to see the engine's condition and any maintenance recommendation here.")
        return
    if len(analysis.engines) > 1:
        fleet_summary(analysis)
        options = sorted(analysis.latest, key=lambda e: -SEVERITIES.index(analysis.latest[e]["triage"]["severity"]))
        engine = st.selectbox("Choose an engine to inspect here", options, format_func=lambda e: f"Engine {e}", key=f"{prefix}_focus")
    else:
        engine = focus if focus in analysis.latest else next(iter(analysis.latest))
    records = analysis.engine_history(engine)
    record = records[-1]
    inf, assessment = record["inference"], record["triage"]
    orders = [o for o in analysis.orders() if o["engine_id"] == engine]
    order = ([o for o in orders if o["status"] != "CLOSED"] or orders or [None])[-1]
    request_label = REQUEST_STATUS[order["status"]] if order else "None needed"
    if order and order["status"] == "PENDING_REVIEW":
        request_label = {"CREATED": "Created", "ESCALATED": "Priority increased"}.get(record["order_event"], "Awaiting review")
    reliable = (inf["warmup_status"] == "READY" and inf["data_quality_summary"]["rolling_ready"]
                and assessment["decision_status"] != "INSUFFICIENT_DATA")
    behavior = "Not yet reliable" if not reliable else "Detected" if inf["anomaly_flag"] else "Not detected"
    color = COLORS[assessment["severity"]]
    columns = st.columns(4)
    values = [("Engine Condition", CONDITIONS[assessment["severity"]], color),
              ("Estimated Operating Life Remaining", f"{inf['predicted_rul']:.2f} cycles", "#edf0f7"),
              ("Unusual Sensor Behavior", behavior, "#67d5e8"),
              ("Maintenance Request", request_label, "#edf0f7")]
    for column, (label, value, tint) in zip(columns, values):
        with column:
            st.markdown(f'<div class="health-card"><p>{escape(label)}</p><strong style="color:{tint}">{escape(value)}</strong></div>', unsafe_allow_html=True)
    st.caption(f"Engine {engine} · Reading {inf['cycle']}. One cycle is one recorded operating step. Remaining life is an estimate, not a guarantee; unusual behavior is not a fault diagnosis.")
    if assessment["decision_status"] == "INSUFFICIENT_DATA":
        st.warning("Not enough reliable information. The displayed estimate needs extra care; review the sensor-data concern and any urgent warning together.")
    change = latest_change(records)
    st.subheader("What changed and why?")
    if change:
        label = ("A maintenance request was created" if change["order_event"] == "CREATED" else
                 "Maintenance priority increased" if change["order_event"] == "ESCALATED" else
                 CONDITIONS[change["triage"]["severity"]])
        st.write(f"**Latest important change: {label} at reading {change['inference']['cycle']}.**")
    else:
        st.write("**The analysis has started.** More readings help show how the engine is changing.")
    for rule in assessment["rule_ids"]:
        st.write(RULE_EXPLANATIONS.get(rule, plain_text(" ".join(assessment["reasons"]))))
    st.info("**Recommended next action:** " + plain_text(assessment["recommended_action"]))
    # Requests are shown before charts so warnings never require another page.
    request_details(analysis, engine, prefix=prefix)
    st.subheader("How the engine is changing")
    frame = pd.DataFrame([{**r["inference"], "order_event": r["order_event"],
                           "work_order_id": r["work_order_id"]} for r in records])
    events = frame.loc[frame.order_event.isin(["CREATED", "ESCALATED"])].copy()
    events["order_event"] = events.order_event.map({"CREATED": "Request created", "ESCALATED": "Priority increased"})
    a, b = st.columns(2)
    with a:
        st.altair_chart(_time_series(frame, "predicted_rul", "Estimated cycles remaining", "#a899ff", events,
                                    x_title="Reading number"), width="stretch")
    with b:
        st.altair_chart(_time_series(frame, "anomaly_score", "Unusual behavior over time", "#67d5e8", events,
                                    inf["anomaly_threshold"], x_title="Reading number"), width="stretch")
    st.caption("Life estimates can rise or fall. A higher unusual-behavior score means more deviation, not a confirmed fault. Orange markers show request changes; the dashed line is the unusual-behavior threshold.")
    with st.expander("Advanced Model Details"):
        st.write({"Unrounded estimated cycles remaining": inf["predicted_rul"],
                  "Unusual behavior score": inf["anomaly_score"], "Threshold": inf["anomaly_threshold"],
                  "Initial-reading status": inf["warmup_status"], "Rule identifiers": assessment["rule_ids"],
                  "Model identifiers": [inf["rul_model_version"], inf["anomaly_model_version"]]})
        st.write("**Exact backend explanation**")
        st.write(assessment["reasons"])
        st.write("**Data quality**")
        st.write(inf["data_quality_summary"])
        chosen = st.multiselect("Sensor details", SENSORS, default=["sensor_2"], key=f"{prefix}_sensors")
        if chosen:
            raw = pd.DataFrame([r["observation"] for r in records])
            st.dataframe(raw[["cycle", *chosen]], hide_index=True, width="stretch")
        st.caption("These are original observed sensor values. Models use engineered and possibly imputed inputs. Actual future life is unknown; no true remaining-life labels are loaded.")
