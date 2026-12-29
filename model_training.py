"""Train and evaluate the diabetes risk model.

    python model_training.py --data path/to/brfss.csv
"""

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data_preprocessing import load_dataset
from risk_model import MODEL_DIR, RiskModel, sigmoid

SEED = 42


XGB_PARAMS = dict(learning_rate=0.05, max_depth=5, min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                  tree_method="hist", eval_metric="logloss", random_state=SEED)


def split_indices(status):
    """Row positions for 70% train, 10% validation (early stopping, weight, threshold), 20% test."""
    status = np.asarray(status)
    rest, test = train_test_split(np.arange(len(status)), test_size=0.2, random_state=SEED, stratify=status)
    train_rows, val = train_test_split(rest, test_size=0.125, random_state=SEED, stratify=status[rest])
    return train_rows, val, test


def fit_linear(X, y):
    """Standardised Logistic Regression, as the plain numbers RiskModel stores."""
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=1000).fit(scaler.transform(X), y)
    return {"mean": scaler.mean_, "scale": scaler.scale_, "coef": lr.coef_[0], "intercept": lr.intercept_[0]}


def pick_threshold(y, prob, target_recall):
    """Highest threshold that still catches at least `target_recall` of positives."""
    _, recall, thresholds = precision_recall_curve(y, prob)
    return float(thresholds[np.flatnonzero(recall[:-1] >= target_recall)[-1]])


def pick_linear_weight(model, X, y):
    """Logistic Regression's share of the ensemble (0 to 0.5) with the lowest log loss."""
    linear, tree = model.member_log_odds(X)
    weights = [w / 20 for w in range(11)]
    return min(weights, key=lambda w: log_loss(y, sigmoid(w * linear + (1 - w) * tree)))


def evaluate(status, prob, threshold):
    y = (status > 0).astype(int)
    flagged = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, flagged).ravel()
    return {
        "test_rows": int(len(y)),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, prob)),
        "average_precision": float(average_precision_score(y, prob)),
        "brier_score": float(brier_score_loss(y, prob)),
        "recall": float(recall_score(y, flagged)),
        "recall_diabetes": float(flagged[status == 2].mean()),
        "recall_prediabetes": float(flagged[status == 1].mean()),
        "specificity": float(tn / (tn + fp)),
        "precision": float(precision_score(y, flagged)),
        "f1": float(f1_score(y, flagged)),
        "accuracy": float(accuracy_score(y, flagged)),
        "accuracy_at_50_percent_cutoff": float(accuracy_score(y, prob >= 0.5)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train(X, status, target_recall=0.80, n_jobs=4):
    X, status = X.to_numpy(dtype=float), status.to_numpy()
    y = (status > 0).astype(int)
    train_rows, val, test = split_indices(status)
    X_train, X_val, X_test = X[train_rows], X[val], X[test]
    y_train, y_val, y_test = y[train_rows], y[val], y[test]

    # No SMOTE or class weights: they distort the probabilities shown to users.
    # The class imbalance is handled by the decision threshold instead.
    linear = fit_linear(X_train, y_train)

    xgb_model = XGBClassifier(**XGB_PARAMS, n_estimators=1000, early_stopping_rounds=30, n_jobs=n_jobs)
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    booster = xgb_model.get_booster()[: xgb_model.best_iteration + 1]

    model = RiskModel(booster, linear, threshold=0.5)
    model.linear_weight = pick_linear_weight(model, X_val, y_val)
    model.threshold = pick_threshold(y_val, model.predict_proba(X_val), target_recall)

    model.metrics = evaluate(status[test], model.predict_proba(X_test), model.threshold)
    model.metrics["roc_auc_by_model"] = {
        name: float(roc_auc_score(y_test, sigmoid(z)))
        for name, z in zip(("logistic_regression", "xgboost"), model.member_log_odds(X_test), strict=True)}
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="brfss.csv", help="BRFSS 2013 CSV (default: brfss.csv)")
    parser.add_argument("--target-recall", type=float, default=0.80,
                        help="share of true cases the threshold should catch (default: 0.80)")
    args = parser.parse_args()
    if not 0 < args.target_recall < 1:
        parser.error("--target-recall must be between 0 and 1")

    print("Loading and cleaning data...")
    X, status = load_dataset(args.data)
    print(f"{len(X):,} complete rows. Training...")
    model = train(X, status, args.target_recall)
    model.save()

    print(f"Saved to {MODEL_DIR}\nThreshold: {model.threshold:.3f}, "
          f"Logistic Regression weight: {model.linear_weight:.2f}")
    for name, value in model.metrics.items():
        print(f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}")


if __name__ == "__main__":
    main()
