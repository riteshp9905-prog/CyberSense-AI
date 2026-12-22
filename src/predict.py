
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

MODEL_PATH = Path("models/random_forest_model.pkl")
FEATURE_PATH = Path("models/feature_columns.pkl")


# Rule-based severity classification
SEVERITY_MAPPING = {
    "BENIGN": "Normal",
    "PortScan": "Medium",
    "FTP-Patator": "High",
    "SSH-Patator": "High",
    "DoS GoldenEye": "High",
    "DoS Hulk": "Critical",
    "DDoS": "Critical",
    "DoS slowloris": "High",
    "DoS Slowhttptest": "High",
    "Bot": "Critical",
    "Web Attack Brute Force": "High",
    "Web Attack XSS": "High",
    "Web Attack Sql Injection": "Critical",
    "Infiltration": "Critical",
    "Heartbleed": "Critical"
}


def predict_traffic(csv_path):

    if not MODEL_PATH.exists() or not FEATURE_PATH.exists():
        raise FileNotFoundError(
            "Trained model files not found. Train the model first."
        )

    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)

    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip()

    if "Label" in df.columns:
        df = df.drop(columns=["Label"])

    df = df.reindex(columns=features)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    predictions = model.predict(df)

    result = pd.DataFrame({
        "Predicted Attack": predictions
    })

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(df)
        result["Confidence (%)"] = (
            probabilities.max(axis=1) * 100
        ).round(2)
    else:
        result["Confidence (%)"] = np.nan

    result["Risk Level"] = np.where(
        result["Predicted Attack"].astype(str).str.upper() == "BENIGN",
        "Normal",
        "Suspicious"
    )

    result["Severity"] = (
        result["Predicted Attack"]
        .map(SEVERITY_MAPPING)
        .fillna("Unknown")
    )

    return result


if __name__ == "__main__":

    test_file = "data/raw/CICIDS2017.csv"

    predictions = predict_traffic(test_file)

    print("\n===== CYBERSENSE AI PREDICTIONS =====")
    print(predictions.head(10))

    print("\nPrediction Distribution:")
    print(predictions["Predicted Attack"].value_counts())

    print("\nSeverity Distribution:")
    print(predictions["Severity"].value_counts())

    predictions.to_csv(
        "data/processed/prediction_results.csv",
        index=False
    )

    print("\nPrediction results saved successfully!")
