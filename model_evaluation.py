"""Evaluate the saved model in depth and write reports/evaluation.md with charts.

    python model_evaluation.py --data path/to/brfss.csv
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from data_preprocessing import load_raw, preprocess
from model_training import SEED, XGB_PARAMS, fit_linear, split_indices
from risk_model import RiskModel, sigmoid

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["text.parse_math"] = False  # so "$25k-$50k" is not read as a formula

REPORT_DIR = Path(__file__).resolve().parent / "reports"
RACE_COLUMN = "X_racegr3"  # not a model input; used only to check fairness
RACE_NAMES = {"White only, Non-Hispanic": "White", "Black only, Non-Hispanic": "Black", "Hispanic": "Hispanic",
              "Other race only, Non-Hispanic": "Other", "Multiracial, Non-Hispanic": "Multiracial"}
MODELS = ["Logistic Regression", "XGBoost", "Ensemble"]

BLUE, ORANGE, INK, MUTED, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------- calculations ----------

def cross_validate(X, y, rounds, linear_weight, folds=5, n_jobs=4):
    """Score each model on `folds` held-out parts of the training data."""
    results = []
    for fit, held in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, y):
        booster = XGBClassifier(**XGB_PARAMS, n_estimators=rounds, n_jobs=n_jobs).fit(X[fit], y[fit]).get_booster()
        linear, tree = RiskModel(booster, fit_linear(X[fit], y[fit]), 0.5).member_log_odds(X[held])
        for name, z in zip(MODELS, (linear, tree, linear_weight * linear + (1 - linear_weight) * tree),
                           strict=True):
            p = sigmoid(z)
            results.append({"model": name, "roc_auc": roc_auc_score(y[held], p),
                            "average_precision": average_precision_score(y[held], p),
                            "brier": brier_score_loss(y[held], p)})
    return pd.DataFrame(results)


def bootstrap_auc(y, prob, repeats=200):
    rng = np.random.default_rng(SEED)
    scores = [roc_auc_score(y[i], prob[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(repeats))]
    return np.percentile(scores, [2.5, 97.5])


def calibration_table(y, prob, bins=10):
    groups = pd.qcut(prob, bins, labels=False, duplicates="drop")
    return pd.DataFrame({"y": y, "p": prob}).groupby(groups).agg(
        people=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))


def wilson(successes, total, z=1.96):
    """95% confidence interval for a proportion."""
    p, denominator = successes / total, 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return centre - half, centre + half


def rates(y, prob, threshold):
    flagged, positive = prob >= threshold, y == 1
    caught, false_alarms = int((flagged & positive).sum()), int((flagged & ~positive).sum())
    return {
        "recall": caught / positive.sum(),
        "specificity": 1 - false_alarms / (~positive).sum(),
        "precision": caught / flagged.sum() if flagged.any() else float("nan"),
        "missed_per_1000": 1000 * (positive.sum() - caught) / len(y),
        "false_alarms_per_1000": 1000 * false_alarms / len(y),
    }


def group_labels(X, race):
    """One label per person for each characteristic checked."""
    return {
        "Sex": X["Sex"].map({0: "Women", 1: "Men"}),
        "Age": pd.cut(X["Age"], [0, 44, 64, 200], labels=["18-44", "45-64", "65+"]),
        "Income": pd.cut(X["Income"], [0, 4, 6, 8], labels=["Under $25k", "$25k-$50k", "$50k or more"]),
        "Education": pd.cut(X["Education"], [0, 3, 5, 6],
                            labels=["No high school diploma", "High school or some college", "College graduate"]),
        "Race/ethnicity": race,
    }


def group_table(labels, y, prob, threshold):
    rows = []
    for characteristic, label in labels.items():
        label = label.astype("category")
        for group in label.cat.categories:
            mask = (label == group).to_numpy()
            yg, pg = y[mask], prob[mask]
            result = rates(yg, pg, threshold)
            low, high = wilson(result["recall"] * yg.sum(), yg.sum())
            rows.append({"characteristic": characteristic, "group": group, "people": len(yg), "cases": int(yg.sum()),
                         "observed": yg.mean(), "predicted": pg.mean(), "roc_auc": roc_auc_score(yg, pg),
                         "recall_low": low, "recall_high": high, **result})
    return pd.DataFrame(rows)


# ---------- charts ----------

def new_chart(title, xlabel, ylabel="", size=(8, 5)):
    fig, ax = plt.subplots(figsize=size, dpi=150, layout="constrained")
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="semibold", pad=14)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, folder, name):
    fig.savefig(folder / name, facecolor="white")
    plt.close(fig)


def plot_calibration(table, folder):
    fig, ax = new_chart("Predicted risk compared with actual rate", "Average predicted risk",
                        "Actual share with the condition", (6.5, 6))
    top = np.ceil(table[["predicted", "observed"]].to_numpy().max() * 10) / 10
    ax.plot([0, top], [0, top], color=MUTED, linewidth=1.5, dashes=(4, 2.7))
    ax.text(top * 0.70, top * 0.63, "Perfect match", color=MUTED)
    ax.plot(table["predicted"], table["observed"], color=BLUE, linewidth=2, marker="o", markersize=9,
            markeredgecolor="white", markeredgewidth=2)
    ax.set(xlim=(0, top), ylim=(0, top))
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    save(fig, folder, "calibration.png")


def plot_thresholds(y, prob, threshold, folder):
    cuts = np.linspace(0.02, 0.6, 117)
    table = pd.DataFrame([rates(y, prob, c) for c in cuts])
    fig, ax = new_chart("What each cut-off costs, per 1,000 people screened",
                        "Cut-off (risk at or above this is flagged)", "People")
    ax.axvline(threshold, color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=1)
    for column, color, label in (("false_alarms_per_1000", ORANGE, "False alarms"),
                                 ("missed_per_1000", BLUE, "Missed cases")):
        ax.plot(cuts, table[column], color=color, linewidth=2, label=label, zorder=2)
    ax.set(xlim=(0, 0.6), ylim=(0, None))
    ax.text(threshold + 0.008, ax.get_ylim()[1] * 0.95, f"Current cut-off: {threshold:.1%}", color=MUTED, va="top")
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.legend(frameon=False, labelcolor=INK, loc="upper right")
    save(fig, folder, "cutoffs.png")


def plot_groups(table, overall, folder):
    fig, ax = new_chart("Share of true cases caught, by group", "Recall, with 95% confidence interval", size=(8, 7.5))
    ax.grid(False)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.axvline(overall, color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=1)
    ticks, names, position = [], [], 0
    for characteristic, part in table.groupby("characteristic", sort=False):
        ax.text(-0.02, position, characteristic, color=INK, fontweight="semibold", ha="right", va="center",
                transform=ax.get_yaxis_transform())
        for row in part.itertuples():
            position += 1
            ticks.append(position)
            names.append(row.group)
            ax.plot([row.recall_low, row.recall_high], [position] * 2, color=BLUE, linewidth=2, zorder=2)
            ax.plot(row.recall, position, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1,
                    zorder=3)
        position += 1.4
    ax.set_yticks(ticks, names)
    ax.set_ylim(position - 0.6, -1.2)
    ax.set_xlim(min(0.4, np.floor(table["recall_low"].min() * 10) / 10), 1)
    ax.text(overall - 0.008, -0.8, f"Overall: {overall:.0%}", color=MUTED, ha="right", va="center")
    ax.xaxis.set_major_formatter("{x:.0%}")
    save(fig, folder, "groups.png")


# ---------- report ----------

def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| --- |" + " ---: |" * (len(headers) - 1)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def write_report(folder, model, y, prob, cv, calibration, groups, interval):
    overall = rates(y, prob, model.threshold)
    summary = cv.groupby("model").agg(["mean", "std"]).loc[MODELS]
    auc = {name: cv.loc[cv["model"] == name, "roc_auc"].to_numpy() for name in MODELS}
    gap = auc["XGBoost"] - auc["Ensemble"]
    cuts = sorted([0.05, 0.10, 0.20, 0.30, 0.50, model.threshold])
    worst, best = groups.loc[groups["recall"].idxmin()], groups.loc[groups["recall"].idxmax()]
    calibration_gap = np.average(abs(calibration["predicted"] - calibration["observed"]), weights=calibration["people"])

    under = groups[groups["observed"] - groups["predicted"] >= 0.02]
    under_text = ", ".join(f"{r.characteristic}: {r.group} ({r.predicted:.1%} predicted, {r.observed:.1%} actual)"
                           for r in under.itertuples()) or "none"

    cv_table = markdown_table(
        ["Model", "ROC-AUC", "Average precision", "Brier score (lower is better)"],
        [[name] + [f"{summary.loc[name, (m, 'mean')]:.4f} ± {summary.loc[name, (m, 'std')]:.4f}"
                   for m in ("roc_auc", "average_precision", "brier")] for name in MODELS])
    calibration_rows = markdown_table(
        ["Risk group", "People", "Predicted", "Actual"],
        [[f"{i + 1}{' (lowest)' if i == 0 else ' (highest)' if i == len(calibration) - 1 else ''}", f"{r.people:,}",
          f"{r.predicted:.1%}", f"{r.observed:.1%}"] for i, r in enumerate(calibration.itertuples())])
    cut_rows = []
    for cut in cuts:
        r = rates(y, prob, cut)
        cut_rows.append([f"**{cut:.1%} (current)**" if cut == model.threshold else f"{cut:.0%}", f"{r['recall']:.1%}",
                         f"{r['precision']:.1%}", f"{r['missed_per_1000']:.0f}", f"{r['false_alarms_per_1000']:.0f}"])
    cut_table = markdown_table(
        ["Cut-off", "Cases caught", "Flagged people who have it", "Missed per 1,000", "False alarms per 1,000"],
        cut_rows)
    group_rows = markdown_table(
        ["Group", "People", "Actual rate", "Predicted rate", "Cases caught (95% CI)", "False alarm rate", "ROC-AUC"],
        [[f"{r.characteristic}: {r.group}", f"{r.people:,}", f"{r.observed:.1%}", f"{r.predicted:.1%}",
          f"{r.recall:.1%} ({r.recall_low:.1%}-{r.recall_high:.1%})", f"{1 - r.specificity:.1%}", f"{r.roc_auc:.3f}"]
         for r in groups.itertuples()])

    text = f"""# Model evaluation

Generated by `model_evaluation.py`. "Condition" means self-reported diabetes or pre-diabetes. Except for the
cross-validation, every number comes from {len(y):,} test people who were not used to train the model or choose its cut-off.

## Summary

- **Ranking:** ROC-AUC is {roc_auc_score(y, prob):.3f} (95% CI {interval[0]:.3f}-{interval[1]:.3f}).
- **Cut-off:** at {model.threshold:.1%}, the model catches {overall['recall']:.1%} of cases, and {overall['precision']:.1%} of flagged people have the condition.
- **Calibration:** predicted and actual rates differ by {100 * calibration_gap:.1f} percentage points on average.
- **Fairness:** the share of cases caught ranges from {worst['recall']:.1%} ({worst['characteristic']}: {worst['group']}) to {best['recall']:.1%} ({best['characteristic']}: {best['group']}).
- **Risk underestimated by 2 points or more:** {under_text}.

## Which model is best?

Five-fold cross-validation on the 80% of data outside the test set (mean ± standard deviation):

{cv_table}

The ensemble gives Logistic Regression a weight of {model.linear_weight:.0%} and XGBoost {1 - model.linear_weight:.0%}. These weights were chosen on validation data.

XGBoost's ROC-AUC minus the ensemble's is {gap.mean():+.4f} on average, and XGBoost scores higher in {(gap > 0).sum()} of {len(gap)} folds.

## Can the percentages be trusted?

People are sorted by predicted risk and split into ten equal groups. On a well-calibrated model, the points follow the dashed line.

![Predicted risk compared with actual rate](calibration.png)

{calibration_rows}

## What does the cut-off cost?

A lower cut-off misses fewer cases but raises more false alarms.

![Missed cases and false alarms at each cut-off](cutoffs.png)

{cut_table}

## Does it work equally well for everyone?

The same cut-off is used for everyone. Race/ethnicity is not a model input; it is used only for this check, and people
with no recorded answer are left out of those rows.

![Share of cases caught by group](groups.png)

{group_rows}

"False alarm rate" is the share of people without the condition who are flagged. Groups with a higher actual rate usually
have more cases caught *and* more false alarms, because a single cut-off is applied to everyone.

## Limitations

- Undiagnosed people are labelled as not having the condition, so some "false alarms" may be real cases.
- People with incomplete answers were removed, and survey weights were not used, so results may not match the US population.
- The data is from 2013. The model has not been tested on newer data or outside the US.
"""
    (folder / "evaluation.md").write_text(text, encoding="utf-8", newline="\n")


def run(raw, model, folder=REPORT_DIR, n_jobs=4):
    X, status = preprocess(raw)
    y = (status > 0).to_numpy().astype(int)
    train_rows, val, test = split_indices(status)
    if model.metrics.get("test_rows") != len(test):
        raise SystemExit("The saved model was trained on different data. Run model_training.py with this file first.")

    values = X.to_numpy(dtype=float)
    prob, y_test = model.predict_proba(values[test]), y[test]
    if not np.isclose(roc_auc_score(y_test, prob), model.metrics["roc_auc"], atol=1e-4):
        raise SystemExit("The saved model's score doesn't match this data. Run model_training.py with this file first.")

    rest = np.concatenate([train_rows, val])
    print("Cross-validating...")
    cv = cross_validate(values[rest], y[rest], model.booster.num_boosted_rounds(), model.linear_weight, n_jobs=n_jobs)
    print("Checking calibration, cut-offs and groups...")
    calibration = calibration_table(y_test, prob)
    X_test = X.iloc[test]
    race = raw.loc[X_test.index, RACE_COLUMN].astype("string").str.strip().replace(RACE_NAMES)
    groups = group_table(group_labels(X_test, race), y_test, prob, model.threshold)

    folder.mkdir(parents=True, exist_ok=True)
    plot_calibration(calibration, folder)
    plot_thresholds(y_test, prob, model.threshold, folder)
    plot_groups(groups, rates(y_test, prob, model.threshold)["recall"], folder)
    write_report(folder, model, y_test, prob, cv, calibration, groups, bootstrap_auc(y_test, prob))
    print(f"Report saved to {folder / 'evaluation.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="brfss.csv", help="BRFSS 2013 CSV (default: brfss.csv)")
    args = parser.parse_args()
    print("Loading data...")
    run(load_raw(args.data, [RACE_COLUMN]), RiskModel.load())


if __name__ == "__main__":
    main()
