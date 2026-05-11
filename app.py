from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import explainability

app = Flask(__name__)

# Load models and scaler
try:
    voting_model = joblib.load('voting_model.pkl')
    scaler = joblib.load('scaler.pkl')
    feature_names = joblib.load('feature_names.pkl')
except:
    voting_model = None
    scaler = None
    feature_names = []
    print("Models/Scaler not found. Make sure to run model_training.py first.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict_page')
def predict_page():
    return render_template('predict.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not voting_model or not scaler:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        # Extract features from form
        input_data = []
        input_dict = {}
        
        # We expect the form to send data with keys matching feature_names
        # But for safety, let's map them explicitly or assume order.
        # Better to map explicitly based on the 22 features.
        
        required_features = [
            'Diabetes_012', 'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker',
            'Stroke', 'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
            'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
            'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
        ]
        
        # Note: Diabetes_012 is the target, so it shouldn't be an input. 
        # Wait, the prompt said "select 22 essential features which are (Diabetes_012 ...)"
        # But Diabetes_012 is the TARGET variable in the dataset.
        # The user probably meant "select 22 columns including the target".
        # For prediction, we need the *other* 21 features.
        # Let's adjust the input list to exclude Diabetes_012.
        
        feature_inputs = [f for f in required_features if f != 'Diabetes_012']
        
        for feature in feature_inputs:
            val = request.form.get(feature)
            if val is None:
                return jsonify({'error': f'Missing value for {feature}'}), 400
            input_data.append(float(val))
            input_dict[feature] = float(val)

        # Preprocess
        input_array = np.array(input_data).reshape(1, -1)
        input_scaled = scaler.transform(input_array)

        # Predict
        prediction = voting_model.predict(input_scaled)[0]
        probs = voting_model.predict_proba(input_scaled)[0]
        probability = probs[int(prediction)]

        # Explainability
        # shap_values, expected_value = explainability.get_explanation(input_scaled)
        recommendations = explainability.generate_recommendation(input_dict)

        result = {
            'prediction': int(prediction),
            'probability': float(probability),
            'recommendations': recommendations
        }

        return render_template('result.html', result=result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
