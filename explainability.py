"""Turn a prediction's SHAP values and inputs into text for the user."""

from features import FEATURE_NAMES, FEATURES_BY_NAME, bmi

# Smaller SHAP values (in log-odds) are mostly noise, so they are not shown.
MIN_CONTRIBUTION = 0.1


def survey_quirk(name, value, contribution):
    """Warning for an answer that moved the estimate for a misleading reason, or None."""
    if contribution > 0:
        if name == "DrinksPerWeek" and value == 0:
            return ("This is not a reason to drink. A likely reason is that people with diabetes are told to cut down, "
                    "so more of them report not drinking.")
        return None
    if name == "HighBP" and value == 1:
        return ("Untreated high blood pressure does not protect you. In the survey, people with diabetes were more "
                "likely to be taking medicine for it.")
    if name == "DrinksPerWeek" and value > 0:
        return ("Drinking alcohol does not protect you. A likely reason is that people with diabetes are told to cut "
                "down, so they report drinking less.")
    if (name == "CholCheck" and value == 0) or (name == "LastCheckup" and value >= 2):
        return ("Skipping checkups does not protect you. People who are not tested are less likely to know they have "
                "diabetes.")
    if name == "Smoking" and value > 0:
        return "Smoking does not protect you. It raises the risk of diabetes and heart disease."
    return None


def describe_factors(values, contributions, limit=5):
    """Split SHAP contributions into the strongest risk-raising and risk-lowering factors."""
    values = {**values, "BMI": bmi(values["Height"], values["Weight"])}
    factors = []
    for name, contribution in zip(FEATURE_NAMES, contributions, strict=True):
        if abs(contribution) < MIN_CONTRIBUTION:
            continue
        feature, value = FEATURES_BY_NAME[name], values[name]
        factors.append({
            "feature": name,
            "label": feature["label"],
            "answer": feature["options"][int(value)] if "options" in feature else f"{round(value, 1):g}",
            "contribution": float(contribution),
            "note": survey_quirk(name, value, contribution),
        })
    factors.sort(key=lambda f: abs(f["contribution"]), reverse=True)
    return {
        "raising": [f for f in factors if f["contribution"] > 0][:limit],
        "lowering": [f for f in factors if f["contribution"] < 0][:limit],
    }


def caution(values, higher_risk):
    """Warning for people whose lower-risk result is less reliable, or None."""
    if not higher_risk and values["Age"] < 45:
        return ("This model misses more cases in people under 45, so don't rely on a lower-risk result. "
                "See a doctor if you have symptoms, a family history of diabetes or other concerns.")
    return None


def recommend(values, higher_risk):
    """General, rule-based lifestyle tips. These do not come from the model."""
    tips = []
    if warning := caution(values, higher_risk):
        tips.append(warning)
    if higher_risk:
        tips.append("Ask a doctor about a blood sugar test (A1C or fasting glucose). Only a test can confirm diabetes.")
    if bmi(values["Height"], values["Weight"]) >= 25:
        tips.append("Your BMI is above the healthy range. A balanced diet and regular exercise can help lower it.")
    if values["HighBP"] >= 1:
        tips.append("High blood pressure often occurs with diabetes. Check it regularly and follow medical advice.")
    if values["Smoking"] >= 2:
        tips.append("Quitting smoking lowers your risk of diabetes and heart disease.")
    if values["PhysActivity"] == 0:
        tips.append("Aim for about 150 minutes of moderate exercise a week, such as brisk walking.")
    if values["Fruits"] == 0 or values["Veggies"] == 0:
        tips.append("Try to eat both fruit and vegetables every day.")
    return tips or ["Keep up the good habits, and keep going to regular checkups."]
