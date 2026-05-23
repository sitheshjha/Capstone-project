import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

# ==============================
# 1. LOAD DATA
# ==============================
data = pd.read_csv("drift_project/new fraud train.csv")

print("✅ Dataset Loaded:", data.shape)

# ==============================
# 2. DROP USELESS COLUMNS
# ==============================
drop_cols = [
    "Unnamed: 0", "cc_num", "first", "last",
    "street", "trans_num"
]

data = data.drop(columns=drop_cols, errors="ignore")

print("✅ Dropped unnecessary columns")

# ==============================
# 3. HANDLE DATETIME
# ==============================

# Transaction time
data["trans_date_trans_time"] = pd.to_datetime(
    data["trans_date_trans_time"], dayfirst=True, errors="coerce"
)

# Extract features
data["hour"] = data["trans_date_trans_time"].dt.hour
data["day"] = data["trans_date_trans_time"].dt.day

# Drop original
data = data.drop(columns=["trans_date_trans_time"])

# ==============================
# 4. HANDLE DOB → AGE
# ==============================

data["dob"] = pd.to_datetime(data["dob"], dayfirst=True, errors="coerce")

data["age"] = 2025 - data["dob"].dt.year

data = data.drop(columns=["dob"])

print("✅ Date features created")

# ==============================
# 5. HANDLE MISSING VALUES (IMPORTANT)
# ==============================

data = data.fillna(0)

# ==============================
# 6. ENCODE CATEGORICAL FEATURES
# ==============================

categorical_cols = [
    "merchant", "category", "gender",
    "city", "state", "job"
]

le = LabelEncoder()

for col in categorical_cols:
    data[col] = le.fit_transform(data[col].astype(str))

print("✅ Encoding completed")

# ==============================
# 7. SPLIT FEATURES & TARGET
# ==============================

if "is_fraud" not in data.columns:
    print("❌ Target column 'is_fraud' not found")
    exit()

X = data.drop("is_fraud", axis=1)
y = data["is_fraud"]

# ==============================
# 8. TRAIN-TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("✅ Data split completed")

# ==============================
# 9. TRAIN MODEL
# ==============================

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("✅ Model training completed")

# ==============================
# 10. EVALUATE MODEL
# ==============================

y_pred = model.predict(X_test)

print("\n📊 MODEL PERFORMANCE:\n")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ==============================
# 11. SAVE MODEL
# ==============================

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/model_v1.pkl")

print("\n✅ Model saved at models/model_v1.pkl")