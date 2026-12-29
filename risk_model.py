"""Scoring and explanations for the Logistic Regression + XGBoost ensemble.

The ensemble is a weighted average of the two models' log-odds. SHAP values are
additive in log-odds, so averaging each model's SHAP values the same way explains the *whole* ensemble
exactly: base value + sum(contributions) == the ensemble's log-odds.
"""

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from features import FEATURE_NAMES

MODEL_DIR = Path(__file__).resolve().parent / "models"


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class RiskModel:
    def __init__(self, booster, linear, threshold, metrics=None, linear_weight=0.5):
        self.booster = booster
        self.mean = np.asarray(linear["mean"], dtype=float)
        self.scale = np.asarray(linear["scale"], dtype=float)
        self.coef = np.asarray(linear["coef"], dtype=float)
        self.intercept = float(linear["intercept"])
        self.threshold = threshold
        self.metrics = metrics or {}
        self.linear_weight = linear_weight  # share given to Logistic Regression; XGBoost gets the rest

    @classmethod
    def load(cls, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        info = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        if info["features"] != FEATURE_NAMES:
            raise ValueError("Saved model was trained on different features. Run model_training.py again.")
        booster = xgb.Booster(model_file=model_dir / "xgb_model.ubj")
        return cls(booster, info["logistic_regression"], info["threshold"], info["metrics"],
                   info["linear_weight"])

    def save(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(model_dir / "xgb_model.ubj")
        info = {
            "features": FEATURE_NAMES,
            "threshold": self.threshold,
            "linear_weight": self.linear_weight,
            "logistic_regression": {"mean": self.mean.tolist(), "scale": self.scale.tolist(),
                                    "coef": self.coef.tolist(), "intercept": self.intercept},
            "metrics": self.metrics,
        }
        (model_dir / "model.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    def explain(self, X):
        """Return (contributions, base) in log-odds; contributions is rows x features."""
        X = np.asarray(X, dtype=float)
        linear = (X - self.mean) / self.scale * self.coef
        # pred_contribs is XGBoost's built-in TreeSHAP; its last column is the base value.
        tree = self.booster.predict(xgb.DMatrix(X), pred_contribs=True)
        return self._blend(linear, tree[:, :-1]), self._blend(self.intercept, tree[:, -1])

    def _blend(self, linear, tree):
        return self.linear_weight * linear + (1 - self.linear_weight) * tree

    def member_log_odds(self, X):
        X = np.asarray(X, dtype=float)
        linear = (X - self.mean) / self.scale @ self.coef + self.intercept
        return linear, self.booster.predict(xgb.DMatrix(X), output_margin=True)

    def predict_proba(self, X):
        return sigmoid(self._blend(*self.member_log_odds(X)))
