# AI-Powered Student Performance Prediction System

**Student Performance Intelligence** is a practical machine learning project for the Coursera AI for Everyone certification. It explores academic records, visualizes performance and attendance patterns, estimates final marks, flags potential academic risk, and offers supportive next-step suggestions.

## What the app does

- Upload one or more CSV files, or a ZIP containing CSV files.
- Clean records and report rows that cannot be used.
- Show class statistics, risk-band proportions, mark distributions, and subject comparisons.
- Explore interactive pie, line, bar, histogram, scatter, and box plots.
- Compare Linear Regression, Decision Tree, and Random Forest regressors for mark estimates, plus Decision Tree and Random Forest classifiers for risk bands, all on held-out data.
- Enter one student's details, estimate a final mark, and get general study/support suggestions.
- Download the cleaned records for further analysis.

## Repository layout

```text
AI-Powered-Student-Performance-Prediction-System/
├── dataset/
│   ├── student-mat.csv
│   └── student-por.csv
├── src/
│   ├── preprocessing.py
│   ├── train_model.py
│   └── prediction.py
├── app.py
├── index.html
├── requirements.txt
└── README.md
```

`models/regression_model.pkl` and `models/classification_model.pkl` contain the trained regressors and risk classifiers for the bundled sample data. The app verifies the dataset fingerprint and scikit-learn version before loading them; if either differs, it retrains from the active dataset. Evaluation results are recorded in `models/training_metrics.json`.

## Included sample data

The bundled Mathematics and Portuguese CSV files come from the [UCI Student Performance dataset](https://doi.org/10.24432/C5TG7T), by Paulo Cortez (2008), licensed CC BY 4.0. The two files contain separate course records. Grades are on a 0–20 scale: `G1` and `G2` are earlier period marks and `G3` is the final mark.

The data includes absences, not an attendance percentage. For the attendance visualization only, the app estimates attendance as `100 − absences ÷ 2`, assuming 200 school days per year. This estimate is approximate and is labeled in the dashboard. The model itself uses absences rather than this derived percentage.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Upload your own data

The app accepts comma- or semicolon-separated CSVs. For the included UCI format, keep the column names `G1`, `G2`, `G3`, `studytime`, `absences`, and `failures`; `student-mat.csv` and `student-por.csv` are supported directly. You can upload both courses together or upload a ZIP that contains those CSVs.

The app also accepts the simple template below (marks and percentages use 0–100). `Subject` is optional.

```csv
Previous marks,Attendance (%),Study hours/week,Assignments (%),Sleep hours,Final marks,Subject
65,85,10,75,7,70,Mathematics
```

Do not include student names, contact details, or other direct identifiers unless you have a clear need and appropriate authorization. Avoid uploading private student records to this public repository or to a public demo.

## Models and risk bands

The app compares Linear Regression, Decision Tree, and Random Forest regressors with MAE and R², and Decision Tree and Random Forest classifiers with accuracy and balanced accuracy, on a held-out 20% sample. It then refits the models on all usable records for individual predictions. Risk classes are created from the demonstration mark thresholds. Small or unrepresentative datasets can produce misleading metrics.

To retrain and overwrite the saved model artifacts from the bundled data, run:

```bash
python -m src.train_model
```

For UCI grades, the demonstration bands are below 10/20 (high risk), 10–11.9 (needs attention), and 12 or above (on track). The 0–100 template uses below 40, 40–59.9, and 60 or above. These are illustrative thresholds, not validated academic policy.

## Deploy on Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with the GitHub account that can access this repository.
2. Choose **Create app** and select this repository, the `main` branch, and `app.py` as the entry point.
3. Select **Deploy**. Streamlit installs the packages from `requirements.txt` and provides a public `streamlit.app` link.

GitHub stores the source code; Streamlit Community Cloud runs the Python application. GitHub Pages can host the static `index.html` landing page, but it cannot run the Streamlit model itself.

## Responsible use

This is an educational prototype, not a validated assessment product. It demonstrates common machine learning methods; it does not prove that study habits cause grade changes. Predictions can be wrong and historical records can encode inequities. Protect student privacy, check errors across relevant groups, and keep educators involved in any support decisions. Never use a risk label alone for admissions, discipline, or another consequential decision.

