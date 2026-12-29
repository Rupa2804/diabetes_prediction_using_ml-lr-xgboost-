"""The 21 model inputs: their order, allowed values and form labels.

This is the single source of truth shared by preprocessing, training, the API
and the web form.
"""

YES_NO = {0: "No", 1: "Yes"}


def _yes_no(name, label, hint=""):
    return {"name": name, "label": label, "hint": hint, "options": YES_NO}


FEATURES = [
    _yes_no("HighBP", "High blood pressure", "Ever told by a health professional"),
    _yes_no("HighChol", "High cholesterol", "Ever told by a health professional"),
    _yes_no("CholCheck", "Cholesterol checked in the last 5 years"),
    {"name": "BMI", "label": "BMI", "hint": "Weight (kg) / height (m) squared", "min": 10, "max": 100, "step": 0.1},
    _yes_no("Smoker", "Smoked at least 100 cigarettes in your life"),
    _yes_no("Stroke", "Ever had a stroke"),
    _yes_no("HeartDiseaseorAttack", "Heart disease or heart attack"),
    _yes_no("PhysActivity", "Exercised in the past 30 days", "Outside of your job"),
    _yes_no("Fruits", "Eat fruit at least once a day"),
    _yes_no("Veggies", "Eat vegetables at least once a day"),
    _yes_no("HvyAlcoholConsump", "Heavy alcohol use", "More than 2 drinks a day (men) or 1 a day (women)"),
    _yes_no("AnyHealthcare", "Have health care coverage"),
    _yes_no("NoDocbcCost", "Skipped a doctor visit due to cost", "In the past 12 months"),
    {"name": "GenHlth", "label": "General health", "hint": "",
     "options": {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}},
    {"name": "MentHlth", "label": "Days of poor mental health", "hint": "In the past 30 days", "min": 0, "max": 30, "step": 1},
    {"name": "PhysHlth", "label": "Days of poor physical health", "hint": "In the past 30 days", "min": 0, "max": 30, "step": 1},
    _yes_no("DiffWalk", "Serious difficulty walking or climbing stairs"),
    {"name": "Sex", "label": "Sex", "hint": "", "options": {0: "Female", 1: "Male"}},
    {"name": "Age", "label": "Age group", "hint": "",
     "options": {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
                 8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80 or older"}},
    {"name": "Education", "label": "Education", "hint": "",
     "options": {1: "Never attended school", 2: "Elementary", 3: "Some high school",
                 4: "High school graduate", 5: "Some college", 6: "College graduate"}},
    {"name": "Income", "label": "Household income (USD per year)", "hint": "",
     "options": {1: "Under $10,000", 2: "$10,000 - $15,000", 3: "$15,000 - $20,000", 4: "$20,000 - $25,000",
                 5: "$25,000 - $35,000", 6: "$35,000 - $50,000", 7: "$50,000 - $75,000", 8: "$75,000 or more"}},
]

FEATURE_NAMES = [f["name"] for f in FEATURES]
FEATURES_BY_NAME = {f["name"]: f for f in FEATURES}
