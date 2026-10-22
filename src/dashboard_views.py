"""Rendering only: every value comes from the session controller/backend."""

import json

import altair as alt
import pandas as pd
import streamlit as st

from src.data_validation import SENSORS
from src.triage_agent import SEVERITIES


COLORS = {"NORMAL": "#34d399", "WATCH": "#facc15", "HIGH": "#fb923c",
          "CRITICAL": "#f87171", "UNPROCESSED": "#64748b"}
STATUS_COLOR = alt.Scale(domain=list(COLORS), range=list(COLORS.values()))


def severity_style(value):
    color = COLORS.get(value)
    if value == "INSUFFICIENT_DATA":
        color = "#c4b5fd"
    return f"color: {color}; font-weight: 700" if color else ""


def overview(controller):
    metrics = controller.metrics()
    top = st.columns(4)
    for column, label, key in zip(top, ["Selected engines", "Engines processed", "Shared ticks", "Active work orders"],
                                  ["selected", "processed", "tick", "active_orders"]):
        column.metric(label, metrics[key])
    counts = st.columns(6)
    for column, label, key in zip(counts, [*SEVERITIES, "Insufficient data", "Pending reviews"],
                                 [*SEVERITIES, "insufficient", "pending_reviews"]):
        column.metric(label, metrics[key])
    st.progress(metrics["observations"] / metrics["total"],
                text=f"{metrics['observations']:,} / {metrics['total']:,} historical observations processed")
    st.caption(f"{metrics['unprocessed']} unprocessed engine(s). NORMAL means no current prototype concern; it is not a safety certification.")
    summary = controller.engine_summary()
    chart_column, table_column = st.columns([1, 3])
    with chart_column:
        st.subheader("Fleet status")
        health = summary.groupby("severity").size().rename("engines").reset_index()
        chart = alt.Chart(health).mark_arc(innerRadius=58).encode(
            theta="engines:Q", color=alt.Color("severity:N", scale=STATUS_COLOR, title="Evidence severity"),
            tooltip=["severity", "engines"],
        ).properties(height=260)
        st.altair_chart(chart, width="stretch")
    with table_column:
        st.subheader("Engine roster")
        search = st.text_input("Search engine ID", placeholder="e.g. 3", key="engine_search")
        shown = summary[summary.engine_id.astype(str).str.contains(search, regex=False)] if search else summary
        st.dataframe(shown.style.map(severity_style, subset=["severity", "evidence_status"]),
                     hide_index=True, width="stretch",
                     column_config={"predicted_rul": st.column_config.NumberColumn("RUL estimate (cycles)", format="%.2f"),
                                    "anomaly_score": st.column_config.NumberColumn("Anomaly score", format="%.5f"),
                                    "engine_id": "Engine", "cycle": "Last cycle", "severity": "Severity",
                                    "evidence_status": "Evidence", "replay_status": "Replay",
                                    "active_order_status": "Active order", "active_order_id": "Active order ID"})
    st.caption("Tables can be sorted by column headers. Active work-order status is independent of the latest severity or order event.")


def _time_series(frame, field, title, color, events, threshold=None, *, x_title="Processed engine cycle"):
    base = alt.Chart(frame).encode(x=alt.X("cycle:Q", title=x_title))
    layers = [base.mark_line(color=color, strokeWidth=2, point=True).encode(
        y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("cycle:Q", title=x_title), alt.Tooltip(f"{field}:Q", title=title, format=".4f")])]
    if threshold is not None:
        layers.append(alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(
            color="#facc15", strokeDash=[6, 4]).encode(y="threshold:Q"))
    if len(events):
        layers.append(alt.Chart(events).mark_rule(color="#fb923c", opacity=.65).encode(
            x="cycle:Q", tooltip=[alt.Tooltip("cycle:Q", title=x_title),
                                    alt.Tooltip("order_event:N", title="Maintenance request change"),
                                    alt.Tooltip("work_order_id:N", title="Request identifier")]))
    return alt.layer(*layers).properties(height=250, title=title)


def diagnostics(controller):
    engine = st.selectbox("Engine diagnostics", controller.engines, format_func=lambda e: f"Engine {e}", key="diagnostic_engine")
    records = controller.engine_history(engine)
    if not records:
        st.info("This engine is UNPROCESSED. Advance the replay to generate model evidence.")
        return
    latest = records[-1]
    inf, triage = latest["inference"], latest["triage"]
    columns = st.columns(4)
    for column, label, value in zip(columns, ["Current cycle", "RUL estimate", "Anomaly score", "Severity"],
                                    [inf["cycle"], f"{inf['predicted_rul']:.2f} cycles",
                                     f"{inf['anomaly_score']:.5f}", triage["severity"]]):
        column.metric(label, value)
    st.write(f"**Evidence:** {triage['decision_status']} | **Window:** {inf['warmup_status']} | "
             f"**Anomaly flag:** {inf['anomaly_flag']} | **Threshold:** {inf['anomaly_threshold']:.5f}")
    if triage["decision_status"] == "INSUFFICIENT_DATA":
        st.warning("Input reliability is insufficient. Review the telemetry concern and any low-RUL warning together.")
    st.write("**Triggering rules:** " + ", ".join(triage["rule_ids"]))
    for reason in triage["reasons"]:
        st.write("- " + reason)
    st.info(triage["recommended_action"])
    with st.expander("Data quality and model identifiers"):
        st.json(inf["data_quality_summary"])
        st.write({"RUL model": inf["rul_model_version"], "Anomaly model": inf["anomaly_model_version"]})
    frame = pd.DataFrame([{**r["inference"], "severity": r["triage"]["severity"],
                           "order_event": r["order_event"], "work_order_id": r["work_order_id"]} for r in records])
    events = frame.loc[frame.order_event.isin(["CREATED", "ESCALATED"])]
    a, b = st.columns(2)
    with a:
        st.altair_chart(_time_series(frame, "predicted_rul", "Predicted RUL", "#34d399", events), width="stretch")
    with b:
        st.altair_chart(_time_series(frame, "anomaly_score", "Anomaly deviation score", "#7dd3fc", events,
                                    inf["anomaly_threshold"]), width="stretch")
    st.caption("Orange vertical markers identify order creation/escalation; the dashed line is the frozen anomaly threshold. RUL estimates may fluctuate.")
    severity_base = alt.Chart(frame).encode(
        x=alt.X("cycle:Q", title="Processed engine cycle"),
        y=alt.Y("severity:O", sort=list(reversed(SEVERITIES)), title="Severity"),
        tooltip=["cycle", "severity"],
    )
    severity = (severity_base.mark_line(interpolate="step-after", strokeWidth=2, color="#94a3b8") +
                severity_base.mark_point(filled=True, size=20).encode(
                    color=alt.Color("severity:N", scale=STATUS_COLOR, legend=None))).properties(
                        height=145, title="Severity progression")
    st.altair_chart(severity, width="stretch")
    sensors = st.multiselect("Observed sensors", SENSORS, default=["sensor_2", "sensor_11"], key="observed_sensors")
    if sensors:
        raw = pd.DataFrame([r["observation"] for r in records])
        sensor_values = raw[["cycle", *sensors]].copy()
        for sensor in sensors:
            sensor_values[sensor] = pd.to_numeric(sensor_values[sensor], errors="coerce")
        long = sensor_values.melt(id_vars="cycle", var_name="sensor", value_name="observed_value")
        chart = alt.Chart(long).mark_line(color="#a5b4fc", point=True).encode(
            x=alt.X("cycle:Q", title="Processed engine cycle"),
            y=alt.Y("observed_value:Q", title="Observed reading", scale=alt.Scale(zero=False)),
            tooltip=["cycle", "sensor", "observed_value"],
        ).properties(height=170).facet(row=alt.Row("sensor:N", title=None)).resolve_scale(y="independent")
        st.altair_chart(chart, width="stretch")
    st.caption("Original observations only; missing/nonnumeric readings appear as gaps. Models use causal engineered features and may impute unavailable inputs. No true RUL labels are plotted or used.")


def work_orders(controller):
    st.subheader("Draft maintenance recommendations")
    st.caption("Human review required. These local demonstration controls do not authenticate or verify an operator's identity.")
    orders = controller.orders()
    if not orders:
        st.info("No draft work orders have been generated. Continue replay to a HIGH/CRITICAL decision or telemetry-inspection concern.")
        return
    a, b, c = st.columns(3)
    with a:
        engines = st.multiselect("Order engines", controller.engines, default=controller.engines, key="order_engines")
    with b:
        severity = st.multiselect("Order severity", list(SEVERITIES), default=list(SEVERITIES), key="order_severity")
    with c:
        statuses = st.multiselect("Order status", ["PENDING_REVIEW", "ACKNOWLEDGED", "CLOSED"],
                                  default=["PENDING_REVIEW", "ACKNOWLEDGED", "CLOSED"], key="order_status")
    filtered = [o for o in orders if o["engine_id"] in engines and o["severity"] in severity and o["status"] in statuses]
    if not filtered:
        st.info("No orders match these filters.")
        return
    fields = ["work_order_id", "engine_id", "severity", "kind", "status", "triggering_cycle",
              "created_at", "updated_at", "predicted_rul_at_creation"]
    st.dataframe(pd.DataFrame(filtered)[fields].style.map(severity_style, subset=["severity"]),
                 width="stretch", hide_index=True)
    order_id = st.selectbox("Inspect work order", [o["work_order_id"] for o in filtered], key="inspect_order")
    order = next(o for o in filtered if o["work_order_id"] == order_id)
    st.write(f"**Engine {order['engine_id']} | {order['severity']} | {order['status']}**")
    st.info(order["recommended_action"])
    st.write("**Rule IDs:** " + ", ".join(order["rule_ids"]))
    for reason in order["explanation"]:
        st.write("- " + reason)
    with st.expander("Latest escalation evidence and creation metadata"):
        st.json({"latest_evidence": order["latest_evidence"],
                 "creation_evidence": order["creation_evidence"], "model_versions": order["model_versions"],
                 "human_approval_required": order["human_approval_required"]})
    st.write("**Audit history**")
    st.dataframe(pd.DataFrame(order["audit_trail"]), hide_index=True, width="stretch")
    if order["status"] != "CLOSED":
        with st.form("review_order"):
            actions = ["Acknowledge", "Close"] if order["status"] == "PENDING_REVIEW" else ["Close"]
            action = st.selectbox("Human review action", actions, key="review_action")
            note = st.text_area("Required review note", key="review_note", placeholder="Record what was reviewed and why this action is appropriate.")
            submitted = st.form_submit_button("Record review action", type="primary")
        if submitted:
            try:
                if action == "Acknowledge":
                    controller.acknowledge(order_id, note)
                else:
                    controller.close(order_id, note)
                st.session_state["notice"] = ("success", f"{action} recorded for Engine {order['engine_id']}.")
            except (ValueError, KeyError) as error:
                st.session_state["notice"] = ("error", str(error))
            st.rerun()
    else:
        st.success("Explicitly closed. The audit remains available; later evidence may create a new draft.")
    st.download_button("Download current work orders", json.dumps(orders, indent=2, allow_nan=False),
                       file_name="draft_work_orders.json", mime="application/json")
