# Diabetes Risk Prediction (Logistic Regression + XGBoost)

A FastAPI web app that estimates a person's risk of diabetes or pre-diabetes from 21 health questions and shows which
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

| Route | Purpose |
| --- | --- |
| `/` and `/predict_page` | Web app |
| `POST /api/predict` | Prediction as JSON |
| `/docs` | Interactive API documentation |
| `/health` | Health check |

## How it works

- **Data:** the CDC's 2013 BRFSS phone survey. After removing incomplete answers, 307,035 of 491,775 people remain.
- **Target:** diabetes or pre-diabetes, as reported by the person. Diabetes only during pregnancy counts as "no".
- **Model:** the average of Logistic Regression and XGBoost log-odds.
- **Cut-off:** chosen on validation data to catch about 80% of cases. SMOTE is not used, because it distorts the
  probabilities.
- **Explanations:** SHAP values for both models are averaged, so they explain the full ensemble's prediction. Very small
  effects are hidden.

## Results

Measured on 61,407 people (20% of the data) who were not used for training or for choosing the cut-off:

| Metric | Value |
| --- | --- |
| ROC-AUC | 0.827 |
| Recall, diabetes or pre-diabetes | 80.0% |
| Recall, diabetes only | 81.7% |
| Recall, pre-diabetes only | 66.9% |
| Specificity | 70.0% |
| Precision | 32.9% |
| Accuracy | 71.5% |

About one in three people flagged as higher risk has diabetes or pre-diabetes. The low cut-off accepts these false alarms
in order to miss fewer cases. Accuracy is a poor guide here: always answering "no" would score 84.5% and catch nobody.

**Limitations:** the data is from US adults in 2013 and is self-reported, so undiagnosed cases are labelled "no". The
model finds patterns that go with having diabetes; it does not predict who will develop it later.
Heavy drinking and skipping cholesterol checks both lower the estimate because of how the survey works, not because they
protect anyone. The app shows a warning when either one appears.

## Retrain

Download the BRFSS 2013 CSV (about 1.1 GB; the version with text answers and columns such as `diabete3`), then run:

```bash
pip install -r requirements-dev.txt
python model_training.py --data path/to/brfss.csv
```

This replaces the files in `models/`. Use `--target-recall 0.7` for fewer false alarms and more missed cases.

## Tests

```bash
pytest
```

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | FastAPI routes and input validation |
| `features.py` | Model inputs, allowed values and form labels |
| `data_preprocessing.py` | Cleans the raw survey data |
| `model_training.py` | Trains and evaluates the model |
| `risk_model.py` | Loads the model, scores and computes SHAP values |
| `explainability.py` | Turns SHAP values into readable factors and adds general tips |
| `models/` | Trained model |
