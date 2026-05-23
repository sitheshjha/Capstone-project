import pandas as pd
from scipy.stats import ks_2samp

# ==============================
# 1. LOAD DATA
# ==============================
old_data = pd.read_csv("drift_project/new fraud train.csv")
new_data = pd.read_csv("drift_project/new_data_with_drift.csv")

print("✅ Data loaded")

# ==============================
# 2. SELECT NUMERICAL FEATURES
# ==============================
numerical_cols = old_data.select_dtypes(include=["int64", "float64"]).columns

# Remove target if present
if "is_fraud" in numerical_cols:
    numerical_cols = numerical_cols.drop("is_fraud")

print("Checking drift for features:", list(numerical_cols))

# ==============================
# 3. APPLY KS TEST
# ==============================
drift_results = []

for col in numerical_cols:
    old_values = old_data[col].dropna()
    new_values = new_data[col].dropna()

    stat, p_value = ks_2samp(old_values, new_values)

    drift_detected = p_value < 0.05

    drift_results.append({
        "feature": col,
        "p_value": p_value,
        "drift": drift_detected
    })

# ==============================
# 4. PRINT RESULTS
# ==============================
print("\n📊 DRIFT REPORT:\n")

for result in drift_results:
    status = "DRIFT DETECTED" if result["drift"] else "No Drift"
    print(f"{result['feature']} → {status} (p-value={result['p_value']:.5f})")