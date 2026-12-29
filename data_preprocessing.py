"""Turn the raw BRFSS 2013 survey CSV into the 21 model features and a target."""

import pandas as pd

from features import FEATURE_NAMES

YES_NO = {"Yes": 1, "No": 0}

# feature -> (raw survey column, {raw answer: value}). Unlisted answers become missing.
CATEGORICAL = {
    "HighBP": ("bphigh4", {**YES_NO, "Told borderline or pre-hypertensive": 0,
                           "Yes, but female told only during pregnancy": 0}),
    "HighChol": ("toldhi2", YES_NO),
    "CholCheck": ("cholchk", {"Within past year": 1, "Within past 2 years": 1, "Within past 5 years": 1,
                              "5 or more years ago": 0, "Never": 0}),
    "Smoker": ("smoke100", YES_NO),
    "Stroke": ("cvdstrk3", YES_NO),
    "PhysActivity": ("exerany2", YES_NO),
    # CDC's own daily totals, which cover every fruit/vegetable question in the survey.
    "Fruits": ("X_frtlt1", {"Consumed fruit one or more times per day": 1,
                            "Consumed fruit less than one time per day": 0}),
    "Veggies": ("X_veglt1", {"Consumed vegetables one or more times per day": 1,
                             "Consumed vegetables less than one time per day": 0}),
    "HvyAlcoholConsump": ("X_rfdrhv4", YES_NO),
    "AnyHealthcare": ("hlthpln1", YES_NO),
    "NoDocbcCost": ("medcost", YES_NO),
    "GenHlth": ("genhlth", {"Excellent": 1, "Very good": 2, "Good": 3, "Fair": 4, "Poor": 5}),
    "DiffWalk": ("diffwalk", YES_NO),
    "Sex": ("sex", {"Female": 0, "Male": 1}),
    "Age": ("X_ageg5yr", {"Age 18 to 24": 1, "Age 25 to 29": 2, "Age 30 to 34": 3, "Age 35 to 39": 4,
                          "Age 40 to 44": 5, "Age 45 to 49": 6, "Age 50 to 54": 7, "Age 55 to 59": 8,
                          "Age 60 to 64": 9, "Age 65 to 69": 10, "Age 70 to 74": 11, "Age 75 to 79": 12,
                          "Age 80 or older": 13}),
    "Education": ("educa", {"Never attended school or only kindergarten": 1,
                            "Grades 1 through 8 (Elementary)": 2,
                            "Grades 9 though 11 (Some high school)": 3,  # typo is in the dataset
                            "Grade 12 or GED (High school graduate)": 4,
                            "College 1 year to 3 years (Some college or technical school)": 5,
                            "College 4 years or more (College graduate)": 6}),
    "Income": ("income2", {"Less than $10,000": 1, "Less than $15,000": 2, "Less than $20,000": 3,
                           "Less than $25,000": 4, "Less than $35,000": 5, "Less than $50,000": 6,
                           "Less than $75,000": 7, "$75,000 or more": 8}),
}

# 0 = no diabetes, 1 = pre-diabetes, 2 = diabetes
STATUS = {"No": 0, "Yes, but female told only during pregnancy": 0,
          "No, pre-diabetes or borderline diabetes": 1, "Yes": 2}

RAW_COLUMNS = [column for column, _ in CATEGORICAL.values()] + [
    "diabete3", "X_bmi5", "cvdinfr4", "cvdcrhd4", "menthlth", "physhlth"]


def _encode(series, mapping):
    return series.astype("string").str.strip().map(mapping).astype(float)


def preprocess(raw):
    """Return (X, status) with incomplete rows dropped."""
    data = pd.DataFrame({name: _encode(raw[col], mapping) for name, (col, mapping) in CATEGORICAL.items()})

    data["BMI"] = pd.to_numeric(raw["X_bmi5"], errors="coerce") / 100  # stored as BMI x 100

    attack, disease = _encode(raw["cvdinfr4"], YES_NO), _encode(raw["cvdcrhd4"], YES_NO)
    either = attack.add(disease).clip(upper=1)            # missing if either answer is missing...
    data["HeartDiseaseorAttack"] = either.mask((attack == 1) | (disease == 1), 1.0)  # ...unless one is "Yes"

    for name, col in (("MentHlth", "menthlth"), ("PhysHlth", "physhlth")):
        days = pd.to_numeric(raw[col], errors="coerce")
        data[name] = days.where(days.between(0, 30))

    data["status"] = _encode(raw["diabete3"], STATUS)
    data = data.dropna()
    return data[FEATURE_NAMES], data["status"].astype(int)


def load_dataset(path):
    raw = pd.read_csv(path, encoding="latin-1", usecols=RAW_COLUMNS, low_memory=False)
    return preprocess(raw)
