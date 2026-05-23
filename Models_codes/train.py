import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def retrain_model(data, old_model=None):

    print("🔄 Retraining model...")

    # ==============================
    # 1. DROP USELESS COLUMNS
    # ==============================
    drop_cols = ["Unnamed: 0", "cc_num", "first", "last", "street", "trans_num"]
    data = data.drop(columns=drop_cols, errors="ignore")

    # ==============================
    # 2. HANDLE MISSING VALUES
    # ==============================
    data = data.fillna(0)

    # ==============================
    # 3. HANDLE DATETIME
    # ==============================
    if "trans_date_trans_time" in data.columns:
        data["trans_date_trans_time"] = pd.to_datetime(
            data["trans_date_trans_time"], dayfirst=True, errors="coerce"
        )
        data["hour"] = data["trans_date_trans_time"].dt.hour
        data["day"] = data["trans_date_trans_time"].dt.day
        data = data.drop(columns=["trans_date_trans_time"])

    # ==============================
    # 4. HANDLE DOB → AGE
    # ==============================
    if "dob" in data.columns:
        data["dob"] = pd.to_datetime(data["dob"], dayfirst=True, errors="coerce")
        data["age"] = 2025 - data["dob"].dt.year
        data = data.drop(columns=["dob"])

    # ==============================
    # 5. ENCODE CATEGORICAL FEATURES
    # ==============================
    categorical_cols = ["merchant", "category", "gender", "city", "state", "job"]

    le = LabelEncoder()
    for col in categorical_cols:
        if col in data.columns:
            data[col] = le.fit_transform(data[col].astype(str))
    # ==============================
    # 🔥 FINAL CLEAN (ADD THIS HERE)
    # ==============================

    data = data.replace([np.inf, -np.inf], 0)
    data = data.fillna(0)

    print("🔍 NaN check:\n", data.isna().sum())

    # ==============================
    # 🔍 DEBUG NaN SOURCE
    # ==============================


    print("\n🔍 Checking NaN column-wise:")

    nan_cols = data.columns[data.isna().any()]

    if len(nan_cols) == 0:
        print("✅ No NaN values found")
    else:
        for col in nan_cols:
            print(f"❌ {col} → {data[col].isna().sum()} NaN values")

    # ==============================
    # 6. SPLIT FEATURES & TARGET
    # ==============================
    target_column = "is_fraud"

    if target_column not in data.columns:
        print("❌ Target column not found!")
        return None, None

    X = data.drop(columns=[target_column])
    y = data[target_column]

    # ==============================
    # 7. TRAIN-TEST SPLIT
    # ==============================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ==============================
    # 8. TRAIN MODEL
    # ==============================
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)

    # ==============================
    # 9. EVALUATE MODEL
    # ==============================
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"✅ New Model Accuracy: {acc:.4f}")

    # ==============================
   # ==============================
# 10. SAVE MODEL (WITH VERSION)
# ==============================
    import os

    os.makedirs("models", exist_ok=True)

    # Get all existing model files
    existing_models = [f for f in os.listdir("models") if f.startswith("model_v")]

    # Generate next version number
    version = len(existing_models) + 1

    model_name = f"models/model_v{version}.pkl"

    # Save model
    joblib.dump((model, X.columns.tolist()), model_name)

    print(f"💾 Model saved as {model_name}")

    return model, acc