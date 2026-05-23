import pandas as pd
import time
import matplotlib.pyplot as plt   # ✅ ADDED

from drift_detection import detect_drift
from decision_engine import make_decision
from train import retrain_model
from utils import log_message

# 🔥 Load initial training data
train_data = pd.read_csv("new for testing/new fraud train.csv")

batch_size = 1000
model = None   # 🔥 Keep track of model

# ✅ ADDED FOR GRAPH
batch_numbers = []
high_drift_list = []
moderate_drift_list = []

for i in range(10):   # simulate continuous system

    print(f"\n📦 Processing Batch {i+1}")
    log_message(f"Batch {i+1} started")

    # 🔥 STEP A: RELOAD DATA EVERY TIME (LIVE SIMULATION)
    incoming_data = pd.read_csv("new for testing/new_data_with_drift.csv")

    # 🔥 STEP B: TAKE NEXT BATCH
    start = i * batch_size
    end = start + batch_size

    batch = incoming_data.iloc[start:end]

    # ✅ ADDED (ROW RANGE DISPLAY)
    print(f"📊 Batch {i+1} → Rows {start} to {end-1}")

    if batch.empty:
        print("⚠️ No more new data available")
        break

    # 🔹 Drift Detection
    drift_results = detect_drift(train_data, batch)

    # 🔹 Show drift details
    print("\n🔍 Drift Details:")
    for feature, p in drift_results.items():
        print(f"{feature}: {p:.4f}")

    # 🔹 Decision Engine
    decision, high, moderate = make_decision(drift_results)

    print(f"\n📊 Drift Summary → High: {high}, Moderate: {moderate}")
    log_message(f"Decision: {decision} | High: {high}, Moderate: {moderate}")

    # ✅ ADDED (STORE FOR GRAPH)
    batch_numbers.append(i+1)
    high_drift_list.append(high)
    moderate_drift_list.append(moderate)

    # 🔹 ACTION BASED ON DECISION
    if decision == "RETRAIN":

        print("🚨 Drift detected!")

        user_input = input("Do you want to retrain? (yes/no): ")

        if user_input.lower() == "yes":

            print("🔄 Retraining model...")

            # 🔥 Combine old + new data
            updated_data = pd.concat([train_data, batch])

            # 🔥 Retrain + get model + accuracy
            model, accuracy = retrain_model(updated_data)

            if model is not None:
                print(f"✅ Accuracy: {accuracy}")
                log_message(f"Model retrained with accuracy: {accuracy}")

                # 🔥 Update training window (sliding window)
                train_data = updated_data.tail(4000)

            else:
                print("❌ Retraining failed")

    elif decision == "ALERT":
        print("⚠️ Monitoring drift...")

    else:
        print("✅ System Stable")

    # 🔥 Debug: check if Excel changes reflect
    print("\nSample amt values from batch:")
    print(batch["amt"].head())

    print("⏳ Waiting... you can modify Excel now\n")
    time.sleep(5)

# ==============================
# 📈 GRAPH (ADDED AT END)
# ==============================
print("\n📈 Generating Drift Graph...")

plt.figure()
plt.plot(batch_numbers, high_drift_list, marker='o', label="High Drift")
plt.plot(batch_numbers, moderate_drift_list, marker='o', label="Moderate Drift")

plt.xlabel("Batch Number")
plt.ylabel("Drift Count")
plt.title("Drift Trend Over Batches")
plt.legend()

plt.show()