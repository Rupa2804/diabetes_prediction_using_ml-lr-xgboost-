"""The questions people answer and the model features made from them.

This is the single source of truth shared by preprocessing, training, the API
and the web form.
"""

YES_NO = {0: "No", 1: "Yes"}


def _yes_no(name, label, hint=""):
    return {"name": name, "label": label, "hint": hint, "options": YES_NO}


FEATURES = [
    {"name": "HighBP", "label": "High blood pressure", "hint": "Ever told by a health professional",
     "options": {0: "No", 1: "Yes, not taking medicine", 2: "Yes, taking medicine"}},
    _yes_no("HighChol", "High cholesterol", "Ever told by a health professional"),
    _yes_no("CholCheck", "Cholesterol checked in the last 5 years"),
    {"name": "Height", "label": "Height (cm)", "hint": "", "min": 90, "max": 240, "step": 0.1},
    {"name": "Weight", "label": "Weight (kg)", "hint": "", "min": 25, "max": 300, "step": 0.1},
    {"name": "Smoking", "label": "Smoking", "hint": "Former smoker: at least 100 cigarettes in your life",
     "options": {0: "Never smoked", 1: "Former smoker", 2: "Smoke some days", 3: "Smoke every day"}},
    _yes_no("Stroke", "Ever had a stroke"),
    _yes_no("HeartDiseaseorAttack", "Heart disease or heart attack"),
    _yes_no("PhysActivity", "Exercised in the past 30 days", "Outside of your job"),
    _yes_no("Fruits", "Eat fruit at least once a day"),
    _yes_no("Veggies", "Eat vegetables at least once a day"),
    {"name": "DrinksPerWeek", "label": "Alcoholic drinks per week", "hint": "Average over the past 30 days",
     "min": 0, "max": 100, "step": 0.5},
    _yes_no("KidneyDisease", "Kidney disease", "Not counting kidney stones or bladder infections"),
    {"name": "LastCheckup", "label": "Last routine checkup", "hint": "",
     "options": {1: "Within the past year", 2: "1 to 2 years ago", 3: "2 to 5 years ago", 4: "5 or more years ago",
                 5: "Never"}},
    _yes_no("AnyHealthcare", "Have health care coverage"),
    _yes_no("NoDocbcCost", "Skipped a doctor visit due to cost", "In the past 12 months"),
    {"name": "GenHlth", "label": "General health", "hint": "",
     "options": {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}},
    {"name": "MentHlth", "label": "Days of poor mental health", "hint": "In the past 30 days",
     "min": 0, "max": 30, "step": 1},
    {"name": "PhysHlth", "label": "Days of poor physical health", "hint": "In the past 30 days",
     "min": 0, "max": 30, "step": 1},
    _yes_no("DiffWalk", "Serious difficulty walking or climbing stairs"),
    {"name": "Sex", "label": "Sex", "hint": "", "options": {0: "Female", 1: "Male"}},
    {"name": "Age", "label": "Age (years)", "hint": "", "min": 18, "max": 120, "step": 1},
    {"name": "Education", "label": "Education", "hint": "",
     "options": {1: "Never attended school", 2: "Elementary", 3: "Some high school",
                 4: "High school graduate", 5: "Some college", 6: "College graduate"}},
    {"name": "Income", "label": "Household income (USD per year)", "hint": "",
     "options": {1: "Under $10,000", 2: "$10,000 - $15,000", 3: "$15,000 - $20,000", 4: "$20,000 - $25,000",
                 5: "$25,000 - $35,000", 6: "$35,000 - $50,000", 7: "$50,000 - $75,000", 8: "$75,000 or more"}},
]

BMI = {"name": "BMI", "label": "BMI", "hint": "Calculated from height and weight"}
MAX_AGE = 80  # the survey records everyone aged 80 or over as 80

# The model sees BMI in place of height and weight.
MODEL_FEATURES = [BMI if f["name"] == "Height" else f for f in FEATURES if f["name"] != "Weight"]
FEATURE_NAMES = [f["name"] for f in MODEL_FEATURES]
FEATURES_BY_NAME = {f["name"]: f for f in [*FEATURES, BMI]}

# How the form groups the questions. This does not affect the order the model uses.
FORM_SECTIONS = [
    ("About you", ["Age", "Sex", "Height", "Weight", "Education", "Income"]),
    ("Medical history", ["HighBP", "HighChol", "Stroke", "HeartDiseaseorAttack", "KidneyDisease", "DiffWalk"]),
    ("Daily habits", ["Smoking", "DrinksPerWeek", "PhysActivity", "Fruits", "Veggies"]),
    ("Health and care", ["GenHlth", "LastCheckup", "PhysHlth", "MentHlth", "CholCheck", "AnyHealthcare",
                         "NoDocbcCost"]),
]


def bmi(height_cm, weight_kg):
    return weight_kg / (height_cm / 100) ** 2


def model_row(answers):
    """Turn a person's answers into the model's inputs, in order."""
    values = {**answers, "BMI": bmi(answers["Height"], answers["Weight"]), "Age": min(answers["Age"], MAX_AGE)}
    return [values[name] for name in FEATURE_NAMES]
