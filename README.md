# Smart MedOps | Hospital Operations & Predictive Analytics

Smart MedOps is an academic graduation project combining hospital operations, data analysis, machine learning, and web application development. It explores how predictive analytics and operational dashboards can support hospital workflows and emergency department planning.

## My contribution · Nouf Alrasheedi

I prepared the datasets and trained machine learning models as part of our graduation project. The team studied three questions. Which patients were more likely to return within 30 days? How long might a patient wait in the emergency department? How many patients might arrive in the next hour?

## What the models showed

### Readmission within 30 days

The team split 101,766 encounters by patient to keep each patient's visits in one partition. Training used 61,215 encounters, validation used 20,398 and testing used 20,153. Only 10.67% of test encounters led to early readmission, so we compared how well each model ranked those cases using average precision.

| Model | Average precision after calibration | ROC-AUC before calibration |
| --- | ---: | ---: |
| CatBoost | **0.2103** | 0.6674 |
| Histogram gradient boosting | 0.2047 | **0.6694** |
| Logistic regression | 0.1832 | 0.6411 |

CatBoost achieved the highest average precision, nearly twice the constant-score baseline of 0.1067. The curve shows how precision falls as the model captures more readmissions. A review team would need to weigh missed cases against the workload of reviewing false positives.

![CatBoost precision and recall on the held-out test set](docs/figures/pr_curve_best_model_test.png)

### Emergency department demand

| Prediction | Test sample | Mean absolute error |
| --- | ---: | ---: |
| Waiting time · histogram gradient boosting | 1,844 visits | 13.23 minutes |
| Next-hour arrivals · historical weekday and hour average | 2,059 hours | **0.6891 arrivals** |
| Next-hour arrivals · Poisson regression | 2,059 hours | 0.6895 arrivals |
| Next-hour arrivals · histogram gradient boosting | 2,059 hours | 0.6897 arrivals |

The final 15% of hours formed the forecasting test set. The historical average for the same weekday and hour narrowly outperformed both trained models. For this dataset, it is the simplest starting point for planning.

The waiting-time model scored R² = −0.130, worse than a constant prediction using the test mean. Future work could test whether live bed availability and staffing levels improve estimates.

These results come from the project training outputs `model_comparison.json` and `er_model_report.json` and correspond to tables 3-10 and 3-11 in the graduation report.

## Exploratory analysis

| Readmission within 30 days | Length of stay |
| --- | --- |
| ![Most encounters did not lead to early readmission](docs/figures/02_binary_target_distribution.png) | ![Three days was the most frequent stay](docs/figures/03_time_in_hospital_distribution.png) |
| The large class imbalance makes accuracy alone misleading. | Three days was the most common stay. Longer stays were less frequent. |

[View the numeric correlation heatmap](docs/figures/06_numeric_correlation_heatmap.png). Longer stays tended to coincide with more medications. The association does not establish cause.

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

The training scripts include classification evaluation (ROC-AUC and average precision), probability calibration, threshold selection, and regression evaluation (MAE, RMSE, and R²).

## Data sources

- [UCI Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008): referenced by the dataset profiling script.
- `Hospital_ER_Data.csv`: required by the emergency department pipeline. The graduation report cites the [Hospital Emergency Dataset on Kaggle](https://www.kaggle.com/datasets/xavierberge/hospital-emergency-dataset).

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

