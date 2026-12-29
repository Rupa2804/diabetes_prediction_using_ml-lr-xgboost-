"""Turn the raw BRFSS 2013 survey CSV into the model features and a target."""

import pandas as pd

from features import FEATURE_NAMES, FEATURES_BY_NAME

YES_NO = {"Yes": 1, "No": 0}

# feature -> (raw survey column, {raw answer: value}). Unlisted answers become missing.
CATEGORICAL = {
    "HighChol": ("toldhi2", YES_NO),
    "CholCheck": ("cholchk", {"Within past year": 1, "Within past 2 years": 1, "Within past 5 years": 1,
                              "5 or more years ago": 0, "Never": 0}),
    "Smoking": ("X_smoker3", {"Never smoked": 0, "Former smoker": 1, "Current smoker - now smokes some days": 2,
                              "Current smoker - now smokes every day": 3}),
    "Stroke": ("cvdstrk3", YES_NO),
    "PhysActivity": ("exerany2", YES_NO),
    # CDC's own daily totals, which cover every fruit/vegetable question in the survey.
    "Fruits": ("X_frtlt1", {"Consumed fruit one or more times per day": 1,
                            "Consumed fruit less than one time per day": 0}),
    "Veggies": ("X_veglt1", {"Consumed vegetables one or more times per day": 1,
                             "Consumed vegetables less than one time per day": 0}),
    "KidneyDisease": ("chckidny", YES_NO),
    "LastCheckup": ("checkup1", {"Within past year": 1, "Within past 2 years": 2, "Within past 5 years": 3,
                                 "5 or more years ago": 4, "Never": 5}),
    "AnyHealthcare": ("hlthpln1", YES_NO),
    "NoDocbcCost": ("medcost", YES_NO),
    "GenHlth": ("genhlth", {"Excellent": 1, "Very good": 2, "Good": 3, "Fair": 4, "Poor": 5}),
    "DiffWalk": ("diffwalk", YES_NO),
    "Sex": ("sex", {"Female": 0, "Male": 1}),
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

HIGH_BP = {**YES_NO, "Told borderline or pre-hypertensive": 0, "Yes, but female told only during pregnancy": 0}

# 0 = no diabetes, 1 = pre-diabetes, 2 = diabetes
STATUS = {"No": 0, "Yes, but female told only during pregnancy": 0,
          "No, pre-diabetes or borderline diabetes": 1, "Yes": 2}

RAW_COLUMNS = [column for column, _ in CATEGORICAL.values()] + [
    "diabete3", "bphigh4", "bpmeds", "X_age80", "X_ageg5yr", "X_drnkmo4",
    "X_bmi5", "cvdinfr4", "cvdcrhd4", "menthlth", "physhlth"]


def _encode(series, mapping):
    return series.astype("string").str.strip().map(mapping).astype(float)


def preprocess(raw):
    """Return (X, status) with incomplete rows dropped."""
    data = pd.DataFrame({name: _encode(raw[col], mapping) for name, (col, mapping) in CATEGORICAL.items()})

    # 0 = no, 1 = yes, 2 = yes and on medicine. Only people who said "Yes" were asked about medicine.
    high_bp = _encode(raw["bphigh4"], HIGH_BP)
    data["HighBP"] = high_bp + _encode(raw["bpmeds"], YES_NO).where(high_bp == 1, 0)

    # X_age80 is filled in with a guess when age is unknown, so leave those people out.
    data["Age"] = pd.to_numeric(raw["X_age80"], errors="coerce").where(raw["X_ageg5yr"].notna())

    monthly_drinks = pd.to_numeric(raw["X_drnkmo4"], errors="coerce")
    data["DrinksPerWeek"] = (monthly_drinks * 7 / 30).clip(upper=FEATURES_BY_NAME["DrinksPerWeek"]["max"])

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


def load_raw(path, extra_columns=()):
    return pd.read_csv(path, encoding="latin-1", usecols=[*RAW_COLUMNS, *extra_columns], low_memory=False)


def load_dataset(path):
    return preprocess(load_raw(path))
