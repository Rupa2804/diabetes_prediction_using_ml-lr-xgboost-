# Diabetes Risk Prediction (Logistic Regression + XGBoost)

[![CI](https://github.com/Rupa2804/diabetes_prediction_using_ml-lr-xgboost-/actions/workflows/ci.yml/badge.svg)](https://github.com/Rupa2804/diabetes_prediction_using_ml-lr-xgboost-/actions/workflows/ci.yml)

A FastAPI web app that estimates a person's risk of diabetes or pre-diabetes from 24 health questions and shows which
answers affected the estimate most.

> This is a screening estimate, not a medical diagnosis.

## Run it

Tested with Python 3.10. The trained model is included, so you don't need the dataset.

```bash
git clone https://github.com/Rupa2804/diabetes_prediction_using_ml-lr-xgboost-.git
cd diabetes_prediction_using_ml-lr-xgboost-
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app
```

Open <http://127.0.0.1:8000>. On Windows, you can also double-click `run_app.bat` once the packages are installed.

Or run it with Docker:

```bash
docker build -t diabetes-risk .
docker run --rm -p 8000:8000 diabetes-risk
```

| Route | Purpose |
| --- | --- |
| `/` and `/predict_page` | Web app |
| `POST /api/predict` | Prediction as JSON |
| `/docs` | Interactive API documentation |
| `/health` | Health check |

## How it works

- **Data:** the CDC's 2013 BRFSS phone survey. After removing incomplete answers, 304,341 of 491,775 people remain.
- **Target:** diabetes or pre-diabetes, as reported by the person. Diabetes only during pregnancy counts as "no".
- **Model:** a weighted average of Logistic Regression (10%) and XGBoost (90%) log-odds. The weights were chosen on
  validation data.
- **Cut-off:** chosen on validation data to catch about 80% of cases. SMOTE is not used, because it distorts the
  probabilities.
- **Explanations:** SHAP values for both models are averaged with the same weights, so they explain the full ensemble's prediction. Very small
  effects are hidden.

## Results

Measured on 60,869 people (20% of the data) who were not used for training or for choosing the cut-off:

| Metric | Value |
| --- | --- |
| ROC-AUC | 0.830 |
| Recall, diabetes or pre-diabetes | 79.5% |
| Recall, diabetes only | 81.4% |
| Recall, pre-diabetes only | 65.4% |
| Specificity | 71.0% |
| Precision | 33.3% |
| F1-score | 0.470 |
| Accuracy | 72.3% |

About one in three people flagged as higher risk has diabetes or pre-diabetes. The low cut-off accepts these false alarms
in order to miss fewer cases. Accuracy is a poor guide here: always answering "no" would score 84.5% and catch nobody. With
a 50% cut-off, this model scores 85.6% but catches only 22% of cases.

The [model comparison](reports/model_comparison.md) tests Logistic Regression, SVM and Random Forest on the same people:

| Model | Test ROC-AUC |
| --- | --- |
| Random Forest (base) | 0.818 |
| SVM, linear | 0.821 |
| Logistic Regression | 0.821 |
| SVM, RBF kernel (approximate) | 0.823 |
| Random Forest (tuned) | 0.828 |
| XGBoost | 0.830 |
| **Ensemble (used in the app)** | **0.830** |

The [full evaluation report](reports/evaluation.md) covers calibration, cut-offs and fairness. Its main findings:

- **The percentages are reliable overall.** Predicted and actual rates differ by 0.5 percentage points on average.
- **It works poorly for people under 45.** It catches only 44.8% of their cases, compared with 86.8% for people 65 and
  over. A "lower risk" result means less for younger people, so the
  app adds a warning.
- **It underestimates risk for some racial and ethnic groups,** most of all Black (21.8% predicted, 24.9% actual) and
  "Other" respondents (14.4% predicted, 20.1% actual). Race is not a model input.
- **XGBoost does almost all the work.** The ensemble and XGBoost alone score the same in cross-validation (0.833).

**Limitations:** the data is from US adults in 2013 and is self-reported, so undiagnosed cases are labelled "no". The
model finds patterns that go with having diabetes; it does not predict who will develop it later.
Drinking alcohol, skipping checkups and untreated high blood pressure can lower the estimate because of how the survey
works, not because they protect anyone. The app shows a warning when one of them is listed.

## Retrain

Download the BRFSS 2013 CSV (about 1.1 GB; the version with text answers and columns such as `diabete3`), then run:

```bash
pip install -r requirements-dev.txt
python model_training.py --data path/to/brfss.csv
```

This replaces the files in `models/`. Use `--target-recall 0.7` for fewer false alarms and more missed cases.

To rebuild the reports, run `model_evaluation.py` and `model_comparison.py` with the same `--data` option.

## Tests

```bash
pytest
ruff check .
```

GitHub Actions runs both on every pull request, then builds the Docker image and checks that it starts.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | FastAPI routes and input validation |
| `features.py` | Model inputs, allowed values and form labels |
| `data_preprocessing.py` | Cleans the raw survey data |
| `model_training.py` | Trains and evaluates the model |
| `model_evaluation.py` | Writes the evaluation report and charts in `reports/` |
| `model_comparison.py` | Compares the model with SVM and Random Forest |
| `risk_model.py` | Loads the model, scores and computes SHAP values |
| `explainability.py` | Turns SHAP values into readable factors and adds general tips |
| `models/` | Trained model |
