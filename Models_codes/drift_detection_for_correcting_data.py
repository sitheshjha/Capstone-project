import pandas as pd
import numpy as np
from scipy.stats import ks_2samp, chi2_contingency

# ==============================
# 1. LOAD DATA
# ==============================
old_data = pd.read_csv("drift_project/new fraud train.csv")
new_data = pd.read_csv("drift_project/new_data_with_drift.csv")

print("✅ Data loaded successfully\n")

# ==============================
# 2. DROP USELESS COLUMNS
# ==============================
drop_cols = [
    "Unnamed: 0", "cc_num", "first", "last",
    "street", "trans_num"
]

old_data = old_data.drop(columns=drop_cols, errors="ignore")
new_data = new_data.drop(columns=drop_cols, errors="ignore")

# ==============================
# 3. HANDLE DATETIME (same as training)
# ==============================
old_data["trans_date_trans_time"] = pd.to_datetime(
    old_data["trans_date_trans_time"], dayfirst=True, errors="coerce"
)
new_data["trans_date_trans_time"] = pd.to_datetime(
    new_data["trans_date_trans_time"], dayfirst=True, errors="coerce"
)

old_data["hour"] = old_data["trans_date_trans_time"].dt.hour
old_data["day"] = old_data["trans_date_trans_time"].dt.day

new_data["hour"] = new_data["trans_date_trans_time"].dt.hour
new_data["day"] = new_data["trans_date_trans_time"].dt.day

old_data = old_data.drop(columns=["trans_date_trans_time"])
new_data = new_data.drop(columns=["trans_date_trans_time"])

# DOB → age
old_data["dob"] = pd.to_datetime(old_data["dob"], dayfirst=True, errors="coerce")
new_data["dob"] = pd.to_datetime(new_data["dob"], dayfirst=True, errors="coerce")

old_data["age"] = 2025 - old_data["dob"].dt.year
new_data["age"] = 2025 - new_data["dob"].dt.year

old_data = old_data.drop(columns=["dob"])
new_data = new_data.drop(columns=["dob"])

# Fill missing
old_data = old_data.fillna(0)
new_data = new_data.fillna(0)

# ==============================
# 4. SEPARATE FEATURE TYPES
# ==============================
numerical_cols = old_data.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = old_data.select_dtypes(include=["object"]).columns

# Remove target
numerical_cols = [col for col in numerical_cols if col != "is_fraud"]

# ==============================
# 5. DRIFT SEVERITY FUNCTION
# ==============================
def get_severity(p):
    if p < 0.01:
        return "HIGH CHANGE 🔴"
    elif p < 0.05:
        return "MODERATE CHANGE 🟡"
    else:
        return "SMALL / NO CHANGE 🟢"

# ==============================
# 6. NUMERICAL DRIFT (KS TEST)
# ==============================
print("📊 NUMERICAL DRIFT:\n")

for col in numerical_cols:
    old_vals = old_data[col].dropna()
    new_vals = new_data[col].dropna()

    stat, p_value = ks_2samp(old_vals, new_vals)

    severity = get_severity(p_value)

    print(f"{col} → p-value={p_value:.5f} → {severity}")

# ==============================
# 7. CATEGORICAL DRIFT (CHI-SQUARE)
# ==============================
print("\n📊 CATEGORICAL DRIFT:\n")

for col in categorical_cols:
    old_counts = old_data[col].value_counts()
    new_counts = new_data[col].value_counts()

    # Align categories
    combined = pd.concat([old_counts, new_counts], axis=1).fillna(0)
    combined.columns = ["old", "new"]

    chi2, p_value, _, _ = chi2_contingency(combined)

    severity = get_severity(p_value)

    print(f"{col} → p-value={p_value:.5f} → {severity}")