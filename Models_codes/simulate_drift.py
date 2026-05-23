import pandas as pd
import numpy as np

# ==============================
# 1. LOAD ORIGINAL DATA
# ==============================
data = pd.read_csv("drift_project/new fraud train.csv")

print("✅ Original data loaded:", data.shape)

# ==============================
# 2. CREATE COPY (NEW INCOMING DATA)
# ==============================
new_data = data.copy()

# ==============================
# 3. SIMULATE DRIFT
# ==============================

# Drift 1: Increase transaction amount
if "amt" in new_data.columns:
    new_data["amt"] = new_data["amt"] * 1.8

# Drift 2: Change category distribution
if "category" in new_data.columns:
    new_data["category"] = new_data["category"].sample(frac=1.0, random_state=42)

# Drift 3: Modify location slightly
if "lat" in new_data.columns:
    new_data["lat"] = new_data["lat"] + np.random.normal(0, 0.5, size=len(new_data))

if "long" in new_data.columns:
    new_data["long"] = new_data["long"] + np.random.normal(0, 0.5, size=len(new_data))

print("✅ Drift simulated successfully")

# ==============================
# 4. SAVE NEW DATA
# ==============================
new_data.to_csv("drift_project/new_data_with_drift.csv", index=False)

print("✅ New drifted dataset saved: data/new_data_with_drift.csv")