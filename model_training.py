"""Train and evaluate the diabetes risk model.

    python model_training.py --data path/to/brfss.csv
"""

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data_preprocessing import load_dataset
from risk_model import MODEL_DIR, RiskModel, sigmoid

SEED = 42


def pick_threshold(y, prob, target_recall):
    """Highest threshold that still catches at least `target_recall` of positives."""
    _, recall, thresholds = precision_recall_curve(y, prob)
    return float(thresholds[np.flatnonzero(recall[:-1] >= target_recall)[-1]])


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
        "accuracy": float(accuracy_score(y, flagged)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train(X, status, target_recall=0.80, n_jobs=4):
    X, status = X.to_numpy(dtype=float), status.to_numpy()

    # 70% train, 10% validation (early stopping + threshold), 20% test (final numbers only)
    X_rest, X_test, s_rest, s_test = train_test_split(X, status, test_size=0.2, random_state=SEED, stratify=status)
    X_train, X_val, s_train, s_val = train_test_split(
        X_rest, s_rest, test_size=0.125, random_state=SEED, stratify=s_rest)
    y_train, y_val = (s_train > 0).astype(int), (s_val > 0).astype(int)

    # No SMOTE or class weights: they distort the probabilities shown to users.
    # The class imbalance is handled by the decision threshold instead.
    scaler = StandardScaler().fit(X_train)
    lr = LogisticRegression(max_iter=1000).fit(scaler.transform(X_train), y_train)

    xgb_model = XGBClassifier(
        n_estimators=1000, learning_rate=0.05, max_depth=5, min_child_weight=10, subsample=0.8,
        colsample_bytree=0.8, tree_method="hist", eval_metric="logloss", early_stopping_rounds=30,
        random_state=SEED, n_jobs=n_jobs)
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    booster = xgb_model.get_booster()[: xgb_model.best_iteration + 1]

    linear = {"mean": scaler.mean_, "scale": scaler.scale_, "coef": lr.coef_[0], "intercept": lr.intercept_[0]}
    model = RiskModel(booster, linear, threshold=0.5)
    model.threshold = pick_threshold(y_val, model.predict_proba(X_val), target_recall)

    model.metrics = evaluate(s_test, model.predict_proba(X_test), model.threshold)
    y_test = (s_test > 0).astype(int)
    model.metrics["roc_auc_by_model"] = {
        name: float(roc_auc_score(y_test, sigmoid(z)))
        for name, z in zip(("logistic_regression", "xgboost"), model.member_log_odds(X_test))}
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

    print(f"Saved to {MODEL_DIR}\nThreshold: {model.threshold:.3f}")
    for name, value in model.metrics.items():
        print(f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}")


if __name__ == "__main__":
    main()
