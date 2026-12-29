"""Turn a prediction's SHAP values and inputs into text for the user."""

from features import FEATURE_NAMES, FEATURES_BY_NAME


# Smaller SHAP values (in log-odds) are mostly noise, so they are not shown.
MIN_CONTRIBUTION = 0.1

# Answers that lower the estimate because of how the survey works, not because they protect anyone.
SURVEY_QUIRKS = {
    ("HvyAlcoholConsump", 1): "Heavy drinking does not protect you. A likely reason is that people with diabetes are told "
                              "to cut down, so fewer of them report it.",
    ("CholCheck", 0): "Skipping checkups does not protect you. People who are not tested are less likely to know "
                      "they have diabetes.",
}


def describe_factors(values, contributions, limit=5):
    """Split SHAP contributions into the strongest risk-raising and risk-lowering factors."""
    factors = []
    for name, contribution in zip(FEATURE_NAMES, contributions):
        if abs(contribution) < MIN_CONTRIBUTION:
            continue
        feature, value = FEATURES_BY_NAME[name], values[name]
        factors.append({
            "feature": name,
            "label": feature["label"],
            "answer": feature["options"][int(value)] if "options" in feature else f"{value:g}",
            "contribution": float(contribution),
            "note": SURVEY_QUIRKS.get((name, value)) if contribution < 0 else None,
        })
    factors.sort(key=lambda f: abs(f["contribution"]), reverse=True)
    return {
        "raising": [f for f in factors if f["contribution"] > 0][:limit],
        "lowering": [f for f in factors if f["contribution"] < 0][:limit],
    }


def recommend(values, higher_risk):
    """General, rule-based lifestyle tips. These do not come from the model."""
    tips = []
    if higher_risk:
        tips.append("Ask a doctor about a blood sugar test (A1C or fasting glucose). Only a test can diagnose diabetes.")
    if values["BMI"] >= 25:
        tips.append("Your BMI is above the healthy range. A balanced diet and regular exercise can help lower it.")
    if values["HighBP"] == 1:
        tips.append("High blood pressure often occurs with diabetes. Check it regularly and follow your doctor's advice.")
    if values["Smoker"] == 1:
        tips.append("If you still smoke, quitting lowers your risk of diabetes and heart disease.")
    if values["PhysActivity"] == 0:
        tips.append("Aim for about 150 minutes of moderate exercise a week, such as brisk walking.")
    if values["Fruits"] == 0 or values["Veggies"] == 0:
        tips.append("Try to eat both fruit and vegetables every day.")
    return tips or ["Keep up the good habits, and keep going to regular checkups."]
