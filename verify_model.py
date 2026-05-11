import joblib
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
import sys

try:
    with open("verify_log.txt", "w") as f:
        f.write("Loading data...\n")
        X_test = np.load('X_test.npy')
        y_test = np.load('y_test.npy')
        
        f.write("Loading model...\n")
        model = joblib.load('voting_model.pkl')
        
        f.write("Predicting...\n")
        y_pred = model.predict(X_test)
        
        f.write(f"Accuracy: {accuracy_score(y_test, y_pred)}\n")
        f.write("Classification Report:\n")
        f.write(classification_report(y_test, y_pred))
        f.write("Done.\n")
    
except Exception as e:
    with open("verify_log.txt", "w") as f:
        f.write(f"Error: {e}")
