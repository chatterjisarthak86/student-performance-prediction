# StudentIQ — Student Performance Prediction

An advanced, runnable machine-learning college project with a colorful Streamlit dashboard.

## Features
- CSV upload and validation; bundled sample dataset for an instant demo.
- End-to-end preprocessing: missing-value imputation, numeric scaling, categorical one-hot encoding.
- Three regression models: Random Forest, Extra Trees, and Histogram Gradient Boosting.
- Holdout evaluation with MAE, RMSE, and R².
- Interactive EDA, correlation heatmap, actual-vs-predicted plot, and feature importance.
- Single-student prediction form with a plain-language performance band.
- Downloadable cleaned data and CSV template.

## Project structure
```text
student_performance_prediction/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── sample_students.csv
└── src/
    ├── __init__.py
    ├── data.py
    └── model.py
```

## Setup in VS Code

### 1. Install prerequisites
- Python 3.10 or newer
- Visual Studio Code
- VS Code Python extension

### 2. Open the project
Extract the ZIP file, open VS Code, choose **File → Open Folder**, and select `student_performance_prediction`.

### 3. Create a virtual environment
Open **Terminal → New Terminal** in VS Code.

Windows PowerShell:
```powershell
py -m venv .venv
.venv\\Scripts\\Activate.ps1
```
If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\\Scripts\\Activate.ps1
```

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install packages
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Run the website
```bash
streamlit run app.py
```
Streamlit will print a local URL (usually `http://localhost:8501`). Open it in your browser.

## Dataset format
Upload a CSV from the sidebar. It must:
- contain a numeric `final_score` column (the value to predict),
- contain at least 30 usable rows,
- have one or more feature columns.

Missing feature values are imputed automatically. Numeric columns are scaled; categorical columns are one-hot encoded. The sample CSV is synthetic demo data generated for this project. Replace it with a real, appropriately licensed dataset for empirical research and cite the source in your college report.

## Suggested viva explanation
1. **Problem:** Estimate a student's final score from study and background indicators.
2. **Type:** Supervised learning, regression.
3. **Preprocessing:** Median/mode imputation, standard scaling, one-hot encoding.
4. **Models:** Random Forest, Extra Trees, Histogram Gradient Boosting.
5. **Metrics:** MAE and RMSE measure error in score points; R² measures explained variance.
6. **Deployment:** Streamlit provides an interactive browser dashboard.

## Important limitations
- The included dataset is synthetic and intended only to demonstrate the workflow. Do not describe its results as findings from real students.
- Model performance depends on dataset quality and representativeness.
- Predictions can reflect bias in historical data. Do not use them as the sole basis for grading, admissions, discipline, or other high-impact decisions.
- For a research submission, document the real dataset source, consent/licensing, feature definitions, and evaluation protocol.
