# Student Performance AI

An educational Streamlit application that demonstrates student mark prediction, early risk flagging, data exploration, and study suggestions with scikit-learn.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The app opens with synthetic demo data so it works immediately. To use a dataset, upload a CSV containing these exact column names:

| Column | Meaning |
| --- | --- |
| `Previous marks` | Previous examination mark, 0–100 |
| `Attendance (%)` | Attendance percentage |
| `Study hours/week` | Self-reported study hours per week |
| `Assignments (%)` | Assignment completion/performance percentage |
| `Sleep hours` | Average hours of sleep per night |
| `Final marks` | Historical outcome used to train and evaluate the model |

Optional numeric subject columns (for example, `Math`, `Science`, `English`) appear in subject analysis. Do not upload names or other direct identifiers unless you have a clear need and appropriate authorization.

## Models and evaluation

The app compares Linear Regression, a shallow Decision Tree, and Random Forest. It holds out 20% of the uploaded records and reports mean absolute error (MAE) and R². These metrics are only meaningful when the sample is representative and sufficiently large. The selected model is retrained on the full uploaded dataset for interactive estimates.

Risk bands in this demo are below 40% (high risk), 40–59.9% (needs attention), and 60% or above (on track). Adjust them to match a locally reviewed support policy before any real-world pilot.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and push this project (`app.py`, `requirements.txt`, and `README.md`).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and authorize the repository.
3. Choose the repository, branch, and `app.py` as the entry point, then deploy.
4. Use the generated public URL to share the app. Keep real student records out of public repositories and avoid uploading identifiable data to a public demo.

GitHub stores the source code; Streamlit Community Cloud runs the application. A GitHub repository alone does not create a live app URL.

## Important limitations

This is a learning prototype, not a validated educational assessment product. Synthetic demo data is illustrative. Predictions can be inaccurate, encode historic inequities, and should not be used as the sole basis for decisions affecting students. Obtain appropriate consent, minimize data, assess model errors across relevant groups, and keep educators involved in any support decisions.

