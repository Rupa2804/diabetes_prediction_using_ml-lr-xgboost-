import numpy as np
import pandas as pd
import pytest

from data_preprocessing import CATEGORICAL, preprocess
from features import FEATURE_NAMES
from model_training import pick_threshold, train
from risk_model import RiskModel, sigmoid


@pytest.fixture(scope="module")
def rows():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(200, len(FEATURE_NAMES))).astype(float)
    X[:, FEATURE_NAMES.index("BMI")] = rng.uniform(15, 50, 200)
    X[:, FEATURE_NAMES.index("Age")] = rng.integers(18, 81, 200)
    return X


def test_contributions_add_up_to_prediction(rows):
    model = RiskModel.load()
    contributions, base = model.explain(rows)
    np.testing.assert_allclose(sigmoid(base + contributions.sum(axis=1)), model.predict_proba(rows), atol=1e-5)


def test_threshold_reaches_target_recall():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 1000)
    prob = np.clip(y * 0.2 + rng.random(1000) * 0.8, 0, 1)
    threshold = pick_threshold(y, prob, 0.8)
    assert 0.8 <= (prob[y == 1] >= threshold).mean() < 0.81


def test_train_save_and_reload(tmp_path):
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.random((2000, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    status = pd.Series(np.where(X["BMI"] > 0.8, 2, np.where(X["Age"] > 0.9, 1, 0)))
    model = train(X, status, n_jobs=1)
    assert model.metrics["roc_auc"] > 0.9
    model.save(tmp_path)
    np.testing.assert_allclose(RiskModel.load(tmp_path).predict_proba(X), model.predict_proba(X), rtol=1e-6)


def raw_row(**changes):
    row = {column: next(iter(mapping)) for column, mapping in CATEGORICAL.values()}
    row.update(diabete3="Yes", bphigh4="Yes", bpmeds="Yes", X_age80=60, X_ageg5yr="Age 60 to 64", X_drnkmo4=30,
               X_bmi5=2663, cvdinfr4="No", cvdcrhd4="No", menthlth=0, physhlth=30)
    return {**row, **changes}


def test_preprocess():
    X, status = preprocess(pd.DataFrame([
        raw_row(),
        raw_row(cvdinfr4=None, cvdcrhd4="Yes", diabete3="No", bphigh4="No", bpmeds=None),
        raw_row(cvdinfr4=None, cvdcrhd4="No"),  # heart history unknown -> dropped
        raw_row(X_ageg5yr=None),                # age is only a guess -> dropped
        raw_row(genhlth=None),                  # missing answer -> dropped
        raw_row(menthlth=247),                  # invalid day count -> dropped
    ]))
    assert list(X.columns) == FEATURE_NAMES
    assert X["BMI"].tolist() == [26.63, 26.63]
    assert X["HeartDiseaseorAttack"].tolist() == [0, 1]
    assert X["HighBP"].tolist() == [2, 0]
    assert X["DrinksPerWeek"].tolist() == [7, 7]
    assert status.tolist() == [2, 0]
