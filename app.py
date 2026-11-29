"""Interactive student performance dashboard and prediction app."""

from __future__ import annotations

import plotly.express as px
import pandas as pd
import streamlit as st

from src.preprocessing import load_frames, normalize_frames
from src.prediction import classify_one, predict_one, recommendations
from src.train_model import load_model_artifacts, train_models


@st.cache_resource(show_spinner="Training and comparing the models…")
def get_models(data, schema, prefer_saved):
    if prefer_saved:
        saved = load_model_artifacts(data, schema)
        if saved is not None:
            return (*saved, True)
    return (*train_models(data, schema), False)


st.set_page_config(page_title="Student Performance Intelligence", page_icon="🎓", layout="wide")
st.markdown(
    """<style>
    .block-container{padding-top:1.8rem;padding-bottom:3rem;max-width:1500px}
    [data-testid="stMetric"]{background:#f6f8fc;border:1px solid #e9edf5;padding:14px 16px;border-radius:14px}
    [data-testid="stMetricLabel"]{color:#68758a}
    </style>""",
    unsafe_allow_html=True,
)

st.title("🎓 Student Performance Intelligence")
st.caption("Explore academic patterns, estimate examination marks, and use early signals to plan student support.")
st.warning("Learning prototype only. Predictions can be wrong and must not be used as the sole basis for decisions that affect students.")

with st.sidebar:
    st.header("Student data")
    data_source = st.radio("Choose data source", ["Bundled sample data", "Upload my data"], index=0)
    uploads = None
    if data_source == "Upload my data":
        uploads = st.file_uploader(
            "Upload CSV files or a ZIP",
            type=["csv", "zip"],
            accept_multiple_files=True,
            help="Supports the included UCI student-mat/student-por CSV format or the simple CSV template in the README.",
        )
    else:
        st.caption("Using the bundled Mathematics and Portuguese sample datasets.")

try:
    frames = load_frames(uploads)
    data, schema, cleaning_notes = normalize_frames(frames)
    models, scores, model_features, risk_models, risk_scores, using_saved_models = get_models(
        data, schema, data_source == "Bundled sample data"
    )
except Exception as exc:
    st.error(f"Could not prepare this dataset: {exc}")
    st.info("See the README for supported CSV columns and examples. Your original uploaded files are not changed.")
    st.stop()

scale = int(data["score_scale"].iloc[0])
scale_label = f"out of {scale}"
for note in cleaning_notes:
    st.info(note)
if data_source == "Bundled sample data":
    st.caption("Showing the bundled UCI Student Performance sample (Mathematics and Portuguese).")
    if using_saved_models:
        st.caption("Using saved models trained on these sample records.")

with st.sidebar:
    model_name = st.selectbox("Prediction model", list(models), index=0)
    risk_model_name = st.selectbox("Risk classification model", list(risk_models), index=0)
    st.caption("Metrics use a held-out 20% sample. A small or unrepresentative dataset can give misleading scores.")

subjects = sorted(data["subject"].dropna().astype(str).unique().tolist())
subject_filter_options = ["All subjects"] + subjects
tabs = st.tabs(["Overview", "Visual analysis", "Predict a student", "Student records", "About & data"])

with tabs[0]:
    subject_filter = st.selectbox("Course filter", subject_filter_options, key="overview_subject")
    view = data if subject_filter == "All subjects" else data[data["subject"].astype(str) == subject_filter]
    high_risk = int((view["risk"] == "High risk").sum())
    metrics = scores[model_name]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Student records", f"{len(view):,}")
    c2.metric("Average final mark", f"{view['final_mark'].mean():.1f} / {scale}")
    c3.metric("High-risk records", f"{high_risk}", help="Below 10/20 in the UCI data or below 40/100 in the simple template.")
    c4.metric("Held-out MAE", f"{metrics['MAE']:.2f} marks", help="Average absolute difference between predicted and actual marks on the test split.")
    c5.metric("Risk classifier accuracy", f"{risk_scores[risk_model_name]['Accuracy']:.0%}", help="Accuracy on the same held-out sample. Risk bands are demonstration labels derived from final marks.")

    left, right = st.columns(2)
    with left:
        st.subheader("Risk band distribution")
        risk_counts = view["risk"].value_counts().reindex(["On track", "Needs attention", "High risk"], fill_value=0)
        pie_data = risk_counts.rename_axis("Risk band").reset_index(name="Students")
        fig = px.pie(
            pie_data,
            names="Risk band",
            values="Students",
            hole=0.56,
            color="Risk band",
            color_discrete_map={"On track": "#16a085", "Needs attention": "#f2b84b", "High risk": "#e56b6f"},
        )
        fig.update_traces(textposition="inside", textinfo="label+percent", hovertemplate="%{label}: %{value} students<extra></extra>")
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Average performance by subject")
        subject_avg = view.groupby("subject", as_index=False).agg(Average=("final_mark", "mean"), Students=("final_mark", "size"))
        subject_fig = px.bar(
            subject_avg,
            x="subject",
            y="Average",
            color="subject",
            text_auto=".2f",
            hover_data={"Students": True, "Average": ":.2f", "subject": False},
            labels={"subject": "Subject", "Average": f"Average final mark ({scale_label})"},
            color_discrete_sequence=["#4263eb", "#15a88b", "#9a6de0", "#f0a44b"],
        )
        subject_fig.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(subject_fig, use_container_width=True)

    st.subheader("Compare models")
    comparison = []
    for name, values in scores.items():
        comparison.append({"Model": name, "MAE (lower is better)": values["MAE"], "R² (closer to 1 is better)": values["R²"]})
    st.dataframe(comparison, use_container_width=True, hide_index=True, column_config={
        "MAE (lower is better)": st.column_config.NumberColumn(format="%.2f"),
        "R² (closer to 1 is better)": st.column_config.NumberColumn(format="%.3f"),
    })
    st.subheader("Risk classification models")
    class_comparison = [{"Model": name, **values} for name, values in risk_scores.items()]
    st.dataframe(class_comparison, use_container_width=True, hide_index=True, column_config={
        "Accuracy": st.column_config.NumberColumn(format="%.1%"),
        "Balanced accuracy": st.column_config.NumberColumn(format="%.1%"),
    })

with tabs[1]:
    st.subheader("Explore academic patterns")
    visual_subject = st.selectbox("Show", subject_filter_options, key="visual_subject")
    chart_data = data if visual_subject == "All subjects" else data[data["subject"].astype(str) == visual_subject]
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Marks across exam periods")
        if schema == "uci":
            trend = chart_data.groupby("subject")[["previous_mark", "second_period_mark", "final_mark"]].mean().reset_index()
            trend = trend.melt(id_vars="subject", var_name="Exam period", value_name="Average mark")
            term_labels = {"previous_mark": "Period 1", "second_period_mark": "Period 2", "final_mark": "Final"}
            trend["Exam period"] = trend["Exam period"].map(term_labels)
            trend["Exam period"] = pd.Categorical(trend["Exam period"], categories=["Period 1", "Period 2", "Final"], ordered=True)
            line = px.line(trend, x="Exam period", y="Average mark", color="subject", markers=True, hover_data={"Average mark": ":.2f"}, labels={"subject": "Subject"})
        else:
            marks = chart_data[["previous_mark", "final_mark"]].mean().rename(index={"previous_mark": "Previous", "final_mark": "Final"}).reset_index()
            marks.columns = ["Exam period", "Average mark"]
            line = px.line(marks, x="Exam period", y="Average mark", markers=True)
        line.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend_title_text="Subject")
        st.plotly_chart(line, use_container_width=True)
    with col2:
        st.markdown("#### Final mark distribution")
        hist = px.histogram(chart_data, x="final_mark", color="subject", nbins=14, barmode="overlay", opacity=0.78, labels={"final_mark": f"Final mark ({scale_label})", "subject": "Subject"})
        hist.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend_title_text="Subject")
        st.plotly_chart(hist, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown("#### Attendance and final marks")
        if schema == "uci":
            att = px.scatter(
                chart_data,
                x="attendance_pct",
                y="final_mark",
                color="subject",
                hover_data=["absences", "previous_mark", "second_period_mark"],
                labels={"attendance_pct": "Estimated attendance (%)", "final_mark": f"Final mark ({scale_label})", "subject": "Subject"},
                opacity=0.72,
            )
            att.update_xaxes(range=[50, 101])
            st.plotly_chart(att, use_container_width=True)
            st.caption("Attendance estimate assumes 200 school days/year: 100 − absences ÷ 2. It is only a proxy; the source data records absences, not attendance percentage.")
        else:
            att = px.scatter(chart_data, x="attendance_pct", y="final_mark", color="subject", hover_data=["previous_mark"], labels={"attendance_pct": "Attendance (%)", "final_mark": f"Final mark ({scale_label})", "subject": "Subject"}, opacity=0.72)
            st.plotly_chart(att, use_container_width=True)
    with right:
        st.markdown("#### Study habits and final marks")
        if schema == "uci":
            study = px.box(chart_data, x="studytime", y="final_mark", color="subject", points="outliers", labels={"studytime": "Weekly study-time band (1–4)", "final_mark": f"Final mark ({scale_label})", "subject": "Subject"})
        else:
            study = px.scatter(chart_data, x="study_hours", y="final_mark", color="subject", labels={"study_hours": "Study hours/week", "final_mark": f"Final mark ({scale_label})", "subject": "Subject"})
        study.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend_title_text="Subject")
        st.plotly_chart(study, use_container_width=True)

    if schema == "uci":
        st.markdown("#### Absences by risk band")
        absences_fig = px.box(chart_data, x="risk", y="absences", color="risk", points="outliers", category_orders={"risk": ["On track", "Needs attention", "High risk"]}, labels={"risk": "Risk band", "absences": "Recorded absences"}, color_discrete_map={"On track": "#16a085", "Needs attention": "#f2b84b", "High risk": "#e56b6f"})
        absences_fig.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(absences_fig, use_container_width=True)

with tabs[2]:
    st.subheader("Estimate an individual student's final mark")
    st.write("Enter current academic indicators. The estimate is a planning signal, not a guarantee.")
    with st.form("prediction_form"):
        if schema == "uci":
            a, b, c = st.columns(3)
            subject = a.selectbox("Subject", subjects)
            first_mark = b.number_input("Period 1 mark (G1 / 20)", min_value=0.0, max_value=20.0, value=12.0, step=1.0)
            second_mark = c.number_input("Period 2 mark (G2 / 20)", min_value=0.0, max_value=20.0, value=12.0, step=1.0)
            d, e, f = st.columns(3)
            study_label = d.selectbox("Weekly study time", ["Less than 2 hours", "2–5 hours", "5–10 hours", "More than 10 hours"], index=1)
            absences = e.number_input("Absences so far", min_value=0, max_value=200, value=4, step=1)
            failures = f.number_input("Past class failures", min_value=0, max_value=4, value=0, step=1)
            submitted = st.form_submit_button("Predict final mark", type="primary")
            values = {"subject": subject, "previous_mark": first_mark, "second_period_mark": second_mark, "studytime": [1, 2, 3, 4][["Less than 2 hours", "2–5 hours", "5–10 hours", "More than 10 hours"].index(study_label)], "absences": absences, "failures": failures}
        else:
            a, b, c = st.columns(3)
            previous = a.number_input("Previous marks (%)", 0.0, 100.0, 65.0, 1.0)
            attendance = b.number_input("Attendance (%)", 0.0, 100.0, 85.0, 1.0)
            study_hours = c.number_input("Study hours/week", 0.0, 80.0, 10.0, 1.0)
            d, e = st.columns(2)
            assignments = d.number_input("Assignment completion (%)", 0.0, 100.0, 75.0, 1.0)
            sleep = e.number_input("Average sleep hours/night", 0.0, 24.0, 7.0, 0.5)
            submitted = st.form_submit_button("Predict final mark", type="primary")
            values = {"subject": subjects[0] if subjects else "All subjects", "previous_mark": previous, "attendance_pct": attendance, "study_hours": study_hours, "assignments_pct": assignments, "sleep_hours": sleep}

    if submitted:
        prediction, _ = predict_one(models[model_name], model_features, values, scale)
        risk = classify_one(risk_models[risk_model_name], model_features, values)
        l, r = st.columns([1, 2])
        with l:
            st.metric("Estimated final mark", f"{prediction:.1f} / {scale}")
            st.metric("Predicted risk band", risk)
            st.progress(min(100, max(0, int(round(prediction / scale * 100)))))
        with r:
            if risk == "High risk":
                st.error("Current indicators suggest a timely supportive check-in may help.")
            elif risk == "Needs attention":
                st.warning("Consider monitoring progress and checking whether extra support would be useful.")
            else:
                st.success("Current indicators suggest the student is on track.")
            st.markdown("**Suggested next steps**")
            for item in recommendations(values, prediction, scale, risk):
                st.markdown(f"- {item}")

with tabs[3]:
    st.subheader("Explore and download student records")
    table_subject = st.multiselect("Filter subjects", subjects, default=subjects)
    table = data[data["subject"].astype(str).isin(table_subject)] if table_subject else data.iloc[0:0]
    st.caption(f"Showing {len(table):,} of {len(data):,} cleaned records. Identifying student names are not included in the bundled sample.")
    display_cols = [column for column in ["subject", "previous_mark", "second_period_mark", "final_mark", "risk", "attendance_pct", "absences", "studytime", "failures"] if column in table]
    st.dataframe(table[display_cols].rename(columns={"subject": "Subject", "previous_mark": "Period 1", "second_period_mark": "Period 2", "final_mark": "Final mark", "risk": "Risk band", "attendance_pct": "Estimated attendance (%)", "absences": "Absences", "studytime": "Study-time band", "failures": "Past failures"}), use_container_width=True, hide_index=True)
    st.download_button("Download cleaned records as CSV", table.to_csv(index=False).encode("utf-8"), "cleaned_student_records.csv", "text/csv", disabled=table.empty)

with tabs[4]:
    st.subheader("About this project")
    st.write("This practical project demonstrates data upload and cleaning, supervised regression, held-out model comparison, interactive visual analysis, risk bands, and supportive recommendation prompts.")
    if schema == "uci":
        st.markdown("**Bundled sample:** UCI Student Performance dataset, with separate Mathematics and Portuguese-course records. Grades run from 0 to 20. G1 and G2 are earlier period marks; G3 is the final mark. This means the model uses earlier marks as predictors, which are strongly related to the final mark.")
        st.markdown("**Attendance:** the dataset supplies absences rather than an attendance percentage. The dashboard uses a clearly labeled estimate assuming 200 school days per year; it is not a recorded attendance measure.")
        st.markdown("**Data credit:** [Cortez (2008), UCI Machine Learning Repository](https://doi.org/10.24432/C5TG7T), licensed CC BY 4.0.")
    else:
        st.markdown("**CSV template:** `Previous marks`, `Attendance (%)`, `Study hours/week`, `Assignments (%)`, `Sleep hours`, and `Final marks`. Marks and percentages should use 0–100.")
    st.markdown("**Risk bands:** for the UCI grade scale, below 10/20 is high risk, 10–11.9 needs attention, and 12 or above is on track. The simple template uses below 40%, 40–59.9%, and 60% or above. These are illustrative thresholds, not validated policy.")
    st.markdown("**Responsible use:** this is a learning prototype, not a validated assessment product. Historical data can encode inequities, and predictions can be wrong. Protect student privacy, check errors across groups, and involve educators in decisions. Never treat a risk label as a diagnosis or disciplinary decision.")

