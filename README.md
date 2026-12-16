# Smart MedOps | Hospital Operations & Predictive Analytics

Smart MedOps is an academic graduation project combining hospital operations, data analysis, machine learning, and web application development. It explores how predictive analytics and operational dashboards can support hospital workflows and emergency department planning.

## Project overview

The original system was designed around appointment management, QR-based check-in, emergency intake and severity scoring, congestion prediction, operational alerts, role-based access, bilingual interfaces, and real-time notifications.

This public repository is a **portfolio snapshot** containing selected application files, Python analytics and machine learning scripts, trained model artifacts, and interface screenshots. It does not contain the complete web application or the datasets required for end-to-end execution.

## Data science and machine learning

| Workstream | Approach |
| --- | --- |
| Data preparation | Dataset profiling, cleaning, and exploratory data analysis |
| Readmission modeling | Logistic regression, random forest, histogram gradient boosting, and CatBoost |
| Emergency department arrivals | Next-hour forecasting using historical profiles, Poisson regression, and histogram gradient boosting |
| Emergency waiting time | Regression modeling |
| Model integration | FastAPI inference endpoint for next-hour arrivals |

The training scripts include classification evaluation (ROC-AUC and average precision), probability calibration, threshold selection, and regression evaluation (MAE, RMSE, and R²). Numerical model results are not included in this repository.

## Data sources

- [UCI Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008): referenced by the dataset profiling script.
- `Hospital_ER_Data.csv`: required by the emergency department pipeline. Its original source is not documented in the repository.

Raw and processed datasets are not included.

## Repository guide

| File | Purpose |
| --- | --- |
| `01_dataset_description.py` | Dataset profiling |
| `02_data_cleaning.py`, `02b_er_cleaning.py` | Data preparation |
| `03_eda.py` | Exploratory data analysis |
| `04_train_models.py`, `04c_train_readmission_optimized.py` | Readmission model training |
| `04b_train_er_congestion.py` | ER arrivals and waiting-time modeling |
| `model_api.py` | FastAPI inference service |
| `run_pipeline.py`, `_paths.py` | Pipeline orchestration and file paths |
| `Program.cs`, `smart-medops-ml.csproj` | Selected ASP.NET Core application configuration |
| `*.joblib` | Serialized trained model artifacts |

## Technology stack

**Analytics:** Python, Pandas, NumPy, scikit-learn, CatBoost, Matplotlib, Seaborn, Joblib

**Application:** ASP.NET Core, .NET 8, C#, SQL Server, Entity Framework Core, ASP.NET Core Identity, SignalR, FastAPI, HTML, CSS, Bootstrap

## Application screenshots

### Operations dashboard

![Operations dashboard](operations-dashboard.jpeg)

### Emergency department workspace

![ED workspace](ed-workspace.jpeg)

### Operational alerts

![Alerts](alerts-list.jpeg)

### Login

![Login](login.jpeg)

## Reproducibility and limitations

The Python dependencies are listed in `requirements.txt`. The original scripts expect an `ml/` directory with sibling `Dataset/` and `models/` directories; the published files are currently flattened into the repository root. The original datasets, generated reports, and remaining ASP.NET Core source files would need to be restored and configured before running the full system. Only load serialized Joblib models from trusted sources.

This project is an academic prototype, not a clinically validated tool. Its predictions are not intended to replace professional medical judgment or clinical decision-making.

**Graduation project · 2026**
