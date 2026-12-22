
import os
import sys

# Project root path
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, BASE_DIR)

from src.anomaly_detection import detect_anomalies

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "CICIDS2017.csv"
)

print("\n===== CYBERSENSE AI - ANOMALY TESTING =====")

print("Loading dataset...")

results = detect_anomalies(DATA_PATH)

print("\n===== ANOMALY DETECTION RESULTS =====")

print(results["Anomaly Status"].value_counts())

print("\nSample Results:")

print(
    results[
        ["Anomaly Status", "Anomaly Score"]
    ].head(10)
)

# Save results
OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "anomaly_results.csv"
)

results.to_csv(OUTPUT_PATH, index=False)

print("\nResults saved successfully!")
print("File:", OUTPUT_PATH)
