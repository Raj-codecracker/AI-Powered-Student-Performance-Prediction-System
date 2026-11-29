"""Student performance prediction demo built with Streamlit and scikit-learn."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(page_title="Student Performance AI", page_icon="🎓", layout="wide")

FEATURES = ["Previous marks", "Attendance (%)", "Study hours/week", "Assignments (%)", "Sleep hours"]
TARGET = "Final marks"


def demo_data(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Create clearly labeled illustrative data for first-run exploration."""
    rng = np.random.default_rng(seed)
    previous = rng.uniform(25, 95, n)
    attendance = rng.uniform(45, 100, n)
    study = rng.uniform(1, 35, n)
    assignments = rng.uniform(30, 100, n)
    sleep = rng.uniform(4, 10, n)
    noise = rng.normal(0, 7, n)
    final = np.clip(0.42 * previous + 0.18 * attendance + 0.65 * study + 0.12 * assignments + 1.15 * sleep - 7 + noise, 0, 100)
    return pd.DataFrame({"Previous marks": previous.round(1), "Attendance (%)": attendance.round(1), "Study hours/week": study.round(1), "Assignments (%)": assignments.round(1), "Sleep hours": sleep.round(1), "Final marks": final.round(1)})


def clean_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    data = frame.copy()
    data.columns = [str(c).strip() for c in data.columns]
    messages: list[str] = []
    missing = [c for c in FEATURES + [TARGET] if c not in data]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    for col in FEATURES + [TARGET]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    before = len(data)
    data = data.dropna(subset=FEATURES + [TARGET])
    if len(data) != before:
        messages.append(f"Removed {before - len(data)} rows with missing or non-numeric values.")
    data = data[(data[TARGET].between(0, 100))]
    for col in ["Previous marks", "Attendance (%)", "Assignments (%)"]:
        data[col] = data[col].clip(0, 100)
    data["Study hours/week"] = data["Study hours/week"].clip(0, 80)
    data["Sleep hours"] = data["Sleep hours"].clip(0, 24)
    if len(data) < 10:
        raise ValueError("At least 10 valid student records are required to train a model.")
    return data, messages


@st.cache_data
def train_models(data: pd.DataFrame):
    x = data[FEATURES]
    y = data[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=180, min_samples_leaf=2, random_state=42),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=4, random_state=42),
    }
    metrics = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        metrics[name] = {"MAE": mean_absolute_error(y_test, pred), "R²": r2_score(y_test, pred)}
    return models, metrics


def risk_label(mark: float) -> str:
    return "High risk" if mark < 40 else "Needs attention" if mark < 60 else "On track"


def advice(row: dict[str, float], prediction: float) -> list[str]:
    items = []
    if row["Attendance (%)"] < 80:
        items.append("Improve attendance; aim to attend at least 4 out of every 5 classes.")
    if row["Study hours/week"] < 8:
        items.append("Build a regular study routine, starting with a few focused sessions each week.")
    if row["Assignments (%)"] < 70:
        items.append("Complete and review assignments on time to strengthen understanding.")
    if row["Previous marks"] < 50:
        items.append("Revisit foundational topics and ask a teacher or tutor for targeted support.")
    if not items:
        items.append("Maintain these habits and use practice questions to identify any remaining gaps.")
    if prediction < 40:
        items.insert(0, "Prioritize a check-in with a teacher or academic advisor to make a support plan.")
    return items


st.title("🎓 Student Performance AI")
st.caption("An illustrative machine learning tool for academic performance analysis and early support planning.")
st.warning("This is an educational prototype. Predictions use historical patterns and must not be used as the sole basis for high-stakes decisions about students.")

with st.sidebar:
    st.header("Your data")
    uploaded = st.file_uploader("Upload a CSV dataset", type="csv", help="Required columns: " + ", ".join(FEATURES + [TARGET]))
    st.caption("No dataset yet? The app starts with clearly labeled synthetic demo data.")

try:
    raw = pd.read_csv(uploaded) if uploaded else demo_data()
    data, cleaning_notes = clean_data(raw)
    models, scores = train_models(data)
except Exception as exc:
    st.error(str(exc))
    st.info("Use a CSV with these columns: " + ", ".join(FEATURES + [TARGET]))
    st.stop()

if not uploaded:
    st.info("Showing synthetic demo data. Upload your own CSV to analyze real records.")
for note in cleaning_notes:
    st.caption(note)

with st.sidebar:
    model_name = st.selectbox("Prediction model", list(models), index=0)
    st.caption("Model quality is estimated on a held-out 20% split of the uploaded data.")
model = models[model_name]

tab_overview, tab_student, tab_data, tab_about = st.tabs(["Overview", "Student prediction", "Explore data", "About & limitations"])
with tab_overview:
    avg = data[TARGET].mean()
    high_risk = int((data[TARGET] < 40).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", f"{len(data):,}")
    c2.metric("Average final mark", f"{avg:.1f}%")
    c3.metric("High-risk records", f"{high_risk}", help="Predicted/observed mark below 40% in this dataset")
    c4.metric("Model MAE", f"{scores[model_name]['MAE']:.1f} marks", help="Mean absolute error on the held-out sample")
    left, right = st.columns(2)
    with left:
        st.subheader("Final mark distribution")
        st.bar_chart(data[TARGET].value_counts(bins=10, sort=False).sort_index())
    with right:
        st.subheader("Average marks by attendance band")
        bands = pd.cut(data["Attendance (%)"], bins=[0, 60, 75, 90, 100], include_lowest=True)
        st.bar_chart(data.groupby(bands, observed=False)[TARGET].mean())
    st.subheader("Model comparison")
    comparison = pd.DataFrame(scores).T.rename_axis("Model")
    st.dataframe(comparison.style.format({"MAE": "{:.2f}", "R²": "{:.3f}"}), use_container_width=True)

with tab_student:
    st.subheader("Estimate a student's expected mark")
    st.write("Enter recent information. The estimate is a planning signal, not a guarantee.")
    with st.form("student_form"):
        a, b, c = st.columns(3)
        previous = a.number_input("Previous marks (%)", 0.0, 100.0, 65.0, 1.0)
        attendance = b.number_input("Attendance (%)", 0.0, 100.0, 85.0, 1.0)
        study = c.number_input("Study hours per week", 0.0, 80.0, 10.0, 1.0)
        d, e = st.columns(2)
        assignments = d.number_input("Assignment completion (%)", 0.0, 100.0, 75.0, 1.0)
        sleep = e.number_input("Average sleep hours/night", 0.0, 24.0, 7.0, 0.5)
        submitted = st.form_submit_button("Predict performance", type="primary")
    if submitted:
        student = {"Previous marks": previous, "Attendance (%)": attendance, "Study hours/week": study, "Assignments (%)": assignments, "Sleep hours": sleep}
        predicted = float(np.clip(model.predict(pd.DataFrame([student]))[0], 0, 100))
        label = risk_label(predicted)
        st.metric("Estimated final mark", f"{predicted:.1f}%", label)
        st.progress(int(round(predicted)))
        if label == "High risk":
            st.error("This estimate suggests the student may benefit from timely additional support.")
        elif label == "Needs attention":
            st.warning("Consider checking in and monitoring progress.")
        else:
            st.success("Current indicators suggest the student is on track.")
        st.markdown("**Suggested next steps**")
        for tip in advice(student, predicted):
            st.markdown(f"- {tip}")

with tab_data:
    st.subheader("Subject-wise performance (optional)")
    st.caption("If your CSV includes subject columns such as Math, Science, or English, inspect their averages here.")
    subject_cols = [c for c in raw.columns if c not in FEATURES + [TARGET] and pd.api.types.is_numeric_dtype(raw[c])]
    if subject_cols:
        st.bar_chart(raw[subject_cols].mean().sort_values(ascending=False))
        st.dataframe(raw[subject_cols].describe().T, use_container_width=True)
    else:
        st.info("No extra numeric subject columns found. Add subject mark columns to your CSV to see this analysis.")
    st.subheader("Records used for the model")
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button("Download cleaned data", data.to_csv(index=False).encode("utf-8"), "cleaned_student_data.csv", "text/csv")

with tab_about:
    st.subheader("Project overview")
    st.write("This project demonstrates data cleaning, supervised regression, model comparison, risk banding, exploratory analysis, and rule-based study suggestions in one small application.")
    st.markdown("**Risk bands:** High risk < 40%; needs attention 40–59.9%; on track ≥ 60%. These are configurable demonstration thresholds, not validated policy.")
    st.markdown("**Data and fairness:** Demo records are synthetic and do not represent real students. With real data, obtain appropriate consent, minimize personal data, check missingness and subgroup error, and review outputs with educators. Do not use the tool for admissions, discipline, or other consequential decisions.")
    st.markdown("**Model limits:** Marks depend on many factors absent from this small feature set. Correlation is not causation; estimates can be wrong and recommendations are general prompts, not individualized professional advice.")

