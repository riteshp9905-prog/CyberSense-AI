
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# =====================================
# PROJECT PATHS
# =====================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "CICIDS2017_cleaned.csv"
)

FEATURE_PATH = os.path.join(
    BASE_DIR,
    "models",
    "feature_columns.pkl"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "isolation_forest_model.pkl"
)


# =====================================
# TRAIN ANOMALY DETECTION MODEL
# =====================================

def train_anomaly_model():

    print("\n===== CYBERSENSE AI - ANOMALY DETECTION =====")

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        raise ValueError("Dataset must contain Label column.")

    features = joblib.load(FEATURE_PATH)

    # Select BENIGN traffic
    benign_df = df[
        df["Label"].astype(str).str.strip() == "BENIGN"
    ].copy()

    if benign_df.empty:
        raise ValueError("No BENIGN records found.")

    X = benign_df.reindex(columns=features)

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    print("Normal traffic records:", len(X))
    print("Total features:", len(features))

    # Isolation Forest Pipeline
    anomaly_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "isolation_forest",
            IsolationForest(
                n_estimators=150,
                contamination=0.05,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    print("\nTraining Isolation Forest...")

    anomaly_pipeline.fit(X)

    os.makedirs(
        os.path.dirname(MODEL_PATH),
        exist_ok=True
    )

    joblib.dump(anomaly_pipeline, MODEL_PATH)

    print("\nModel saved successfully!")
    print("Model path:", MODEL_PATH)

    # Training data check
    predictions = anomaly_pipeline.predict(X)

    normal_count = int(np.sum(predictions == 1))
    anomaly_count = int(np.sum(predictions == -1))

    print("\n===== TRAINING DATA CHECK =====")
    print("Normal records:", normal_count)
    print("Anomalies detected:", anomaly_count)

    print("\nTraining completed successfully!")


# =====================================
# DETECT ANOMALIES IN CSV
# =====================================

def detect_anomalies(csv_path):

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Anomaly model not found. Train the model first."
        )

    if not os.path.exists(FEATURE_PATH):
        raise FileNotFoundError(
            "Feature columns file not found."
        )

    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)

    print("\nLoading uploaded dataset...")

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Validate required features
    missing_features = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Invalid dataset. Missing {len(missing_features)} "
            f"required features: {missing_features[:10]}"
        )

    X = df[features].copy()

    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    print("Running anomaly detection...")

    predictions = model.predict(X)
    scores = model.decision_function(X)

    results = df.copy()

    results["Anomaly Status"] = np.where(
        predictions == -1,
        "Anomaly",
        "Normal"
    )

    results["Anomaly Score"] = scores

    print("Anomaly detection completed!")

    return results


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":
    train_anomaly_model()
