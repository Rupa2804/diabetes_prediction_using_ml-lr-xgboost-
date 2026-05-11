import joblib
import numpy as np
import pandas as pd

try:
    print("Loading model...")
    model = joblib.load('voting_model.pkl')
    
    # Check classes
    if hasattr(model, 'classes_'):
        print(f"Model classes: {model.classes_}")
    else:
        print("Model does not have classes_ attribute (might be pipeline?)")
        
    # Create a dummy high-risk input
    # HighBP=1, HighChol=1, BMI=35, Smoker=1, Stroke=1, HeartDisease=1, GenHlth=5, Age=10 (65-69)
    # We need to match the feature order from data_preprocessing.py
    # REQUIRED_FEATURES = [
    #    'Diabetes_012', 'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker',
    #    'Stroke', 'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
    #    'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
    #    'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
    # ]
    # Input features (excluding Diabetes_012):
    feature_names = [
        'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker',
        'Stroke', 'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
        'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
        'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
    ]
    
    # High Risk Profile
    high_risk = [
        1.0, # HighBP
        1.0, # HighChol
        1.0, # CholCheck
        35.0, # BMI
        1.0, # Smoker
        1.0, # Stroke
        1.0, # HeartDiseaseorAttack
        0.0, # PhysActivity (No)
        0.0, # Fruits (No)
        0.0, # Veggies (No)
        0.0, # HvyAlcoholConsump (No)
        1.0, # AnyHealthcare
        0.0, # NoDocbcCost
        5.0, # GenHlth (Poor)
        15.0, # MentHlth
        20.0, # PhysHlth
        1.0, # DiffWalk
        1.0, # Sex (Male)
        10.0, # Age (65-69)
        4.0, # Education
        3.0  # Income
    ]
    
    # Load scaler
    print("Loading scaler...")
    scaler = joblib.load('scaler.pkl')
    
    # Scale
    input_data = np.array(high_risk).reshape(1, -1)
    input_scaled = scaler.transform(input_data)
    
    # Predict
    print("Predicting...")
    pred = model.predict(input_scaled)[0]
    probs = model.predict_proba(input_scaled)[0]
    
    print(f"Prediction: {pred}")
    print(f"Probabilities: {probs}")
    
    for i, c in enumerate(model.classes_):
        print(f"Class {c}: {probs[i]:.4f}")

except Exception as e:
    print(f"Error: {e}")
