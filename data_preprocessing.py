import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Define the 22 features we need
REQUIRED_FEATURES = [
    'Diabetes_012', 'HighBP', 'HighChol', 'CholCheck', 'BMI', 'Smoker',
    'Stroke', 'HeartDiseaseorAttack', 'PhysActivity', 'Fruits', 'Veggies',
    'HvyAlcoholConsump', 'AnyHealthcare', 'NoDocbcCost', 'GenHlth',
    'MentHlth', 'PhysHlth', 'DiffWalk', 'Sex', 'Age', 'Education', 'Income'
]

def load_and_preprocess_data(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")

    print("Loading dataset...")
    # Read with latin-1 as discovered
    df = pd.read_csv(filepath, encoding='latin-1')

    # Mapping Logic
    print("Mapping features...")
    df_clean = pd.DataFrame()

    # Mapping Logic (String based)
    print("Mapping features...")
    df_clean = pd.DataFrame()

    # Helper to clean strings
    def clean_str(x):
        if isinstance(x, str):
            return x.strip()
        return x

    # 1. Diabetes_012: diabete3
    def map_diabetes(x):
        s = clean_str(x)
        if s == "Yes": return 2.0
        if s == "No": return 0.0
        if s == "No, pre-diabetes or borderline diabetes": return 1.0
        if s == "Yes, but female told only during pregnancy": return 0.0
        return np.nan
    df_clean['Diabetes_012'] = df['diabete3'].apply(map_diabetes)

    # 2. HighBP: bphigh4
    def map_yes_no(x, yes_val=1.0, no_val=0.0):
        s = clean_str(x)
        if s == "Yes": return yes_val
        if s == "No": return no_val
        return np.nan # Drop borderline/pregnancy for strict binary
    
    # Custom for BP to handle borderline as 0 (or drop)
    def map_bp(x):
        s = clean_str(x)
        if s == "Yes": return 1.0
        if s == "No": return 0.0
        if s == "Told borderline or pre-hypertensive": return 0.0 # Treat as No for binary
        if s == "Yes, but female told only during pregnancy": return 0.0
        return np.nan
    df_clean['HighBP'] = df['bphigh4'].apply(map_bp)

    # 3. HighChol: toldhi2
    df_clean['HighChol'] = df['toldhi2'].apply(lambda x: 1.0 if clean_str(x)=="Yes" else (0.0 if clean_str(x)=="No" else np.nan))

    # 4. CholCheck: cholchk
    # "Within past year", "Within past 2 years", "Within past 5 years" -> 1
    # "5 or more years ago" -> 0 (Assuming "Check in 5 years" definition)
    # "Never" -> 0
    def map_chol(x):
        s = clean_str(x)
        if not isinstance(s, str): return np.nan
        if "Within past" in s: return 1.0
        if "5 or more" in s: return 0.0
        if "Never" in s: return 0.0
        return np.nan
    df_clean['CholCheck'] = df['cholchk'].apply(map_chol)

    # 5. BMI: X_bmi5 (Likely numeric or string number)
    s_bmi = pd.to_numeric(df['X_bmi5'], errors='coerce')
    df_clean['BMI'] = s_bmi.apply(lambda x: x/100.0 if x > 100 else x)

    # 6. Smoker: smoke100
    df_clean['Smoker'] = df['smoke100'].apply(lambda x: 1.0 if clean_str(x)=="Yes" else (0.0 if clean_str(x)=="No" else np.nan))

    # 7. Stroke: cvdstrk3
    df_clean['Stroke'] = df['cvdstrk3'].apply(lambda x: 1.0 if clean_str(x)=="Yes" else (0.0 if clean_str(x)=="No" else np.nan))

    # 8. HeartDiseaseorAttack: cvdinfr4 or cvdcrhd4
    def map_heart(row):
        a = clean_str(row['cvdinfr4'])
        b = clean_str(row['cvdcrhd4'])
        if a == "Yes" or b == "Yes": return 1.0
        if a == "No" and b == "No": return 0.0
        return np.nan
    df_clean['HeartDiseaseorAttack'] = df.apply(map_heart, axis=1)

    # 9. PhysActivity: exerany2
    df_clean['PhysActivity'] = df['exerany2'].apply(lambda x: 1.0 if clean_str(x)=="Yes" else (0.0 if clean_str(x)=="No" else np.nan))

    # 10. Fruits: fruit1
    s_fruit = pd.to_numeric(df['fruit1'], errors='coerce')
    def map_fruit_code(x):
        if pd.isna(x): return np.nan
        if 101 <= x <= 199: return 1.0
        if 207 <= x <= 299: return 1.0 # 1/day approx
        return 0.0
    df_clean['Fruits'] = s_fruit.apply(map_fruit_code)

    # 11. Veggies: vegetab1
    s_veg = pd.to_numeric(df['vegetab1'], errors='coerce')
    df_clean['Veggies'] = s_veg.apply(map_fruit_code)

    # 12. HvyAlcoholConsump: X_rfdrhv4
    df_clean['HvyAlcoholConsump'] = df['X_rfdrhv4'].apply(lambda x: 1.0 if clean_str(x)=="Yes" else (0.0 if clean_str(x)=="No" else np.nan))

    # 13. AnyHealthcare: hlthpln1
    df_clean['AnyHealthcare'] = df['hlthpln1'].apply(lambda x: 1.0 if clean_str(x)=="Yes" else (0.0 if clean_str(x)=="No" else np.nan))

    # 14. NoDocbcCost: medcost
    df_clean['NoDocbcCost'] = df['medcost'].apply(lambda x: 1.0 if clean_str(x)=="Yes" else (0.0 if clean_str(x)=="No" else np.nan))

    # 15. GenHlth: genhlth
    def map_genhlth(x):
        s = clean_str(x)
        if s == "Excellent": return 1.0
        if s == "Very good": return 2.0
        if s == "Good": return 3.0
        if s == "Fair": return 4.0
        if s == "Poor": return 5.0
        return np.nan
    df_clean['GenHlth'] = df['genhlth'].apply(map_genhlth)

    # 16. MentHlth: menthlth
    def map_days(x):
        if pd.isna(x): return np.nan 
        if isinstance(x, str):
            if "None" in x: return 0.0
        try:
            v = float(x)
            if v == 88: return 0.0
            if 1 <= v <= 30: return v
            return 0.0 
        except:
            return np.nan
    df_clean['MentHlth'] = df['menthlth'].apply(map_days)

    # 17. PhysHlth: physhlth
    df_clean['PhysHlth'] = df['physhlth'].apply(map_days)

    # 18. DiffWalk: diffwalk
    df_clean['DiffWalk'] = df['diffwalk'].apply(lambda x: 1.0 if clean_str(x)=="Yes" else (0.0 if clean_str(x)=="No" else np.nan))

    # 19. Sex: sex
    def map_sex(x):
        s = clean_str(x)
        if s == "Male": return 1.0
        if s == "Female": return 0.0
        return np.nan
    df_clean['Sex'] = df['sex'].apply(map_sex)

    # 20. Age: X_ageg5yr
    def map_age(x):
        s = clean_str(x)
        if not isinstance(s, str): return np.nan
        if "18 to 24" in s: return 1.0
        if "25 to 29" in s: return 2.0
        if "30 to 34" in s: return 3.0
        if "35 to 39" in s: return 4.0
        if "40 to 44" in s: return 5.0
        if "45 to 49" in s: return 6.0
        if "50 to 54" in s: return 7.0
        if "55 to 59" in s: return 8.0
        if "60 to 64" in s: return 9.0
        if "65 to 69" in s: return 10.0
        if "70 to 74" in s: return 11.0
        if "75 to 79" in s: return 12.0
        if "80" in s: return 13.0
        return np.nan
    df_clean['Age'] = df['X_ageg5yr'].apply(map_age)

    # 21. Education: educa
    def map_edu(x):
        s = clean_str(x)
        if not isinstance(s, str): return np.nan
        if "Never attended" in s or "Kindergarten" in s: return 1.0
        if "Elementary" in s: return 2.0
        if "Some high school" in s: return 3.0
        if "High school graduate" in s: return 4.0
        if "Some college" in s: return 5.0
        if "College graduate" in s: return 6.0
        return np.nan
    df_clean['Education'] = df['educa'].apply(map_edu)

    # 22. Income: income2
    def map_income(x):
        s = clean_str(x)
        if not isinstance(s, str): return np.nan
        if "Less than" in s:
            if "10,000" in s: return 1.0
            if "15,000" in s: return 2.0
            if "20,000" in s: return 3.0
            if "25,000" in s: return 4.0
            if "35,000" in s: return 5.0
            if "50,000" in s: return 6.0
            if "75,000" in s: return 7.0
        if "75,000 or more" in s: return 8.0
        return np.nan
    df_clean['Income'] = df['income2'].apply(map_income)

    print("Dropping missing values...")
    log.write(f"Shape before dropna: {df_clean.shape}\n")
    log.write(f"Missing values per column:\n{df_clean.isna().sum()}\n")
    df_clean = df_clean.dropna()
    print(f"Cleaned dataset shape: {df_clean.shape}")

    # Separate Target and Features
    X = df_clean.drop('Diabetes_012', axis=1)
    y = df_clean['Diabetes_012']

    # Split into Train and Test
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Scale features
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save the scaler for later use in the web app
    joblib.dump(scaler, 'scaler.pkl')
    print("Scaler saved to scaler.pkl")

    return X_train_scaled, X_test_scaled, y_train, y_test, list(X.columns)

if __name__ == "__main__":
    # Placeholder for dataset path - user needs to provide this
    dataset_path = "brfss.csv" 
    with open("preprocessing.log", "w") as log:
        try:
            log.write("Starting preprocessing...\n")
            X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data(dataset_path)
            log.write("Data preprocessing complete.\n")
            log.write(f"Training shape: {X_train.shape}\n")
            log.write(f"Testing shape: {X_test.shape}\n")
            
            # Save processed data for model training script
            np.save('X_train.npy', X_train)
            np.save('X_test.npy', X_test)
            np.save('y_train.npy', y_train)
            np.save('y_test.npy', y_test)
            joblib.dump(feature_names, 'feature_names.pkl')
            log.write("Files saved successfully.\n")
            
        except Exception as e:
            log.write(f"Error: {e}\n")
            import traceback
            log.write(traceback.format_exc())
