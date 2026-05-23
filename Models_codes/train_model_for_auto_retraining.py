import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

import joblib
import os

def train_model():

    print("\n🔄 Retraining model...")

    # Load drifted data
    data = pd.read_csv("drift_project/new_data_with_drift.csv")

    # Drop unnecessary columns
    drop_cols = ["Unnamed: 0", "cc_num", "first", "last", "street", "trans_num"]
    data = data.drop(columns=drop_cols, errors="ignore")

    # Handle missing values
    data = data.fillna(0)

    # ✅ Extract datetime features (matching original model)
    if "trans_date_trans_time" in data.columns:
        data["trans_date_trans_time"] = pd.to_datetime(
            data["trans_date_trans_time"], dayfirst=True, errors="coerce"
        )
        data["hour"] = data["trans_date_trans_time"].dt.hour
        data["day"] = data["trans_date_trans_time"].dt.day
        data = data.drop(columns=["trans_date_trans_time"])
    
    # ✅ Extract age from DOB (matching original model)
    if "dob" in data.columns:
        data["dob"] = pd.to_datetime(data["dob"], dayfirst=True, errors="coerce")
        data["age"] = 2025 - data["dob"].dt.year
        data = data.drop(columns=["dob"])

    # ✅ FIX: Use LabelEncoder instead of one-hot encoding to match original model
    categorical_cols = ["merchant", "category", "gender", "city", "state", "job"]
    le = LabelEncoder()
    
    for col in categorical_cols:
        if col in data.columns:
            data[col] = le.fit_transform(data[col].astype(str))

    # Split features and target
    X = data.drop(columns=["is_fraud"])
    y = data["is_fraud"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ✅ FIX: Load old model with proper handling for both formats
    os.makedirs("models", exist_ok=True)
    model_files = sorted(os.listdir("models"))

    old_model = None
    old_features = None
    old_acc = None

    if model_files:
        latest_model_path = f"models/{model_files[-1]}"
        loaded_obj = joblib.load(latest_model_path)
        
        # Check if loaded as tuple or just model
        if isinstance(loaded_obj, tuple):
            old_model, old_features = loaded_obj
        else:
            # If just model object, use current features
            old_model = loaded_obj
            old_features = X.columns.tolist()

        # ✅ Align test data with old model features
        X_test_old = X_test[old_features] if all(f in X_test.columns for f in old_features) else X_test
        old_preds = old_model.predict(X_test_old)
        old_acc = accuracy_score(y_test, old_preds)

        print(f"📦 Old Model Accuracy: {old_acc:.4f}")

        # ✅ Align training data too
        X_train = X_train[old_features] if all(f in X_train.columns for f in old_features) else X_train
        X_test = X_test[old_features] if all(f in X_test.columns for f in old_features) else X_test

    # -------------------------------
    # 🤖 TRAIN NEW MODEL
    # -------------------------------
    new_model = RandomForestClassifier(n_estimators=50, random_state=42)
    new_model.fit(X_train, y_train)

    new_preds = new_model.predict(X_test)
    new_acc = accuracy_score(y_test, new_preds)

    print(f"🆕 New Model Accuracy: {new_acc:.4f}")

    # -------------------------------
    # ⚖️ COMPARE MODELS
    # -------------------------------
    #change th model accuracy here also to chnage and make to save new model bcz the output is now
    # 1 at both side so if u remove = the model will savenew model...
    if old_model is not None:
        if new_acc <= old_acc:
            print("❌ New model is worse → NOT saving")
            return


    # 💾 SAVE NEW MODEL
    version = len(model_files) + 1
    model_name = f"models/model_v{version}.pkl"

    # ✅ Save model + feature list as tuple
    joblib.dump((new_model, X.columns.tolist()), model_name)
    print("\n📊 New Model Metrics:")
    print(classification_report(y_test, new_preds))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, new_preds))

    print(f"✅ New model accepted and saved as {model_name}")