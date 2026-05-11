import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

def train_models():
    # Load processed data
    if not os.path.exists('X_train.npy'):
        raise FileNotFoundError("Processed data not found. Run data_preprocessing.py first.")
        
    print("Loading processed data...")
    X_train = np.load('X_train.npy')
    X_test = np.load('X_test.npy')
    y_train = np.load('y_train.npy')
    y_test = np.load('y_test.npy')

    # 1. Logistic Regression
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)

    # 2. XGBoost
    print("Training XGBoost...")
    xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb_model.fit(X_train, y_train)

    # 3. Soft Voting Ensemble
    print("Training Soft Voting Ensemble...")
    voting_clf = VotingClassifier(
        estimators=[('lr', lr_model), ('xgb', xgb_model)],
        voting='soft'
    )
    voting_clf.fit(X_train, y_train)

    # Evaluation
    print("Evaluating models...")
    y_pred = voting_clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Ensemble Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save models
    print("Saving models...")
    joblib.dump(voting_clf, 'voting_model.pkl')
    # We might need individual models for SHAP if KernelExplainer is too slow with the ensemble
    joblib.dump(xgb_model, 'xgb_model.pkl') 
    joblib.dump(lr_model, 'lr_model.pkl')
    print("Models saved.")

if __name__ == "__main__":
    try:
        print("Starting model training...")
        
        # Load processed data
        if not os.path.exists('X_train.npy'):
            raise FileNotFoundError("Processed data not found. Run data_preprocessing.py first.")
            
        print("Loading processed data...")
        X_train = np.load('X_train.npy')
        X_test = np.load('X_test.npy')
        y_train = np.load('y_train.npy')
        y_test = np.load('y_test.npy')

        from sklearn.utils.class_weight import compute_sample_weight
        from imblearn.over_sampling import SMOTE
        
        print("Applying SMOTE to balance the classes...")
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

        # 1. Logistic Regression
        print("Training Logistic Regression (Balanced)...")
        lr_model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
        lr_model.fit(X_train_res, y_train_res)

        # 2. XGBoost
        print("Training XGBoost (Weighted)...")
        xgb_model = XGBClassifier(eval_metric='mlogloss', random_state=42)
        
        # Compute sample weights for XGBoost to handle imbalance
        sample_weights = compute_sample_weight(class_weight='balanced', y=y_train_res)
        xgb_model.fit(X_train_res, y_train_res, sample_weight=sample_weights)

        # 3. Soft Voting Ensemble
        print("Training Soft Voting Ensemble...")
        voting_clf = VotingClassifier(
            estimators=[('lr', lr_model), ('xgb', xgb_model)],
            voting='soft'
        )
        voting_clf.fit(X_train_res, y_train_res)

        # Evaluation
        print("Evaluating models...")
        y_pred = voting_clf.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Ensemble Accuracy: {accuracy:.4f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred))

        # Save models
        print("Saving models...")
        joblib.dump(voting_clf, 'voting_model.pkl')
        joblib.dump(xgb_model, 'xgb_model.pkl') 
        joblib.dump(lr_model, 'lr_model.pkl')
        print("Models saved.")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
