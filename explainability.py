import shap
import joblib
import numpy as np
import pandas as pd

# Load resources once to avoid reloading on every request
try:
    model = joblib.load('xgb_model.pkl') # Using XGBoost for SHAP as it's tree-based and faster with TreeExplainer
    # Note: For the ensemble, we might need KernelExplainer which is slower, or explain the dominant model.
    # For this project, explaining the XGBoost component is usually sufficient and much faster.
    
    # We need feature names
    feature_names = joblib.load('feature_names.pkl')
except:
    model = None
    feature_names = []

def get_explanation(input_data_scaled):
    """
    Generates SHAP values for a single prediction.
    input_data_scaled: numpy array of shape (1, 22)
    """
    if model is None:
        return None, "Model not loaded"

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data_scaled)

    # SHAP values for the positive class (Diabetes)
    # XGBoost binary classification shap_values might be 1D or 2D depending on version
    # If 1D, it's log-odds. 
    
    return shap_values, explainer.expected_value

def generate_recommendation(input_data_dict):
    """
    Generates simple text recommendations based on input values.
    This is rule-based for immediate utility, complementing the SHAP values.
    """
    recommendations = []
    
    # BMI
    bmi = float(input_data_dict.get('BMI', 0))
    if bmi > 25:
        recommendations.append("Your BMI is high. Consider a balanced diet and regular exercise to lower it.")
    
    # HighBP
    if int(input_data_dict.get('HighBP', 0)) == 1:
        recommendations.append("High Blood Pressure is a risk factor. Monitor your BP regularly and consult a doctor.")
        
    # Smoker
    if int(input_data_dict.get('Smoker', 0)) == 1:
        recommendations.append("Smoking increases diabetes risk. Quitting smoking can significantly improve your health.")
        
    # PhysActivity
    if int(input_data_dict.get('PhysActivity', 0)) == 0:
        recommendations.append("Lack of physical activity is detected. Aim for at least 30 minutes of moderate exercise daily.")
        
    # Fruits/Veggies
    if int(input_data_dict.get('Fruits', 0)) == 0 or int(input_data_dict.get('Veggies', 0)) == 0:
        recommendations.append("Increase your intake of fruits and vegetables for a healthier diet.")

    if not recommendations:
        recommendations.append("Keep up the good habits! Regular checkups are still recommended.")
        
    return recommendations
