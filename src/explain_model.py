
import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"
FEATURE_PATH = BASE_DIR / "models" / "feature_columns.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "CICIDS2017_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"


def explain_model():

    print("\n===== CYBERSENSE AI - EXPLAINABLE AI =====")

    # 1. Check files
    for path in [MODEL_PATH, FEATURE_PATH, DATA_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    # 2. Load trained pipeline
    print("\nLoading trained model...")

    pipeline = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)

    # Extract pipeline components
    imputer = pipeline.named_steps["imputer"]
    classifier = pipeline.named_steps["classifier"]

    print("Model loaded successfully!")
    print("Classifier:", type(classifier).__name__)
    print("Total features:", len(features))

    # 3. Load dataset
    print("\nLoading dataset...")

    df = pd.read_csv(DATA_PATH, low_memory=False)
    df.columns = df.columns.str.strip()

    X = df.reindex(columns=features)
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    # 4. Select sample
    X_sample = X.sample(
        n=min(100, len(X)),
        random_state=42
    )

    # 5. Apply trained imputer
    print("\nPreprocessing sample...")

    X_transformed = imputer.transform(X_sample)

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=features
    )

    # 6. SHAP Tree Explainer
    print("\nCalculating SHAP values...")

    explainer = shap.TreeExplainer(classifier)

    shap_values = explainer.shap_values(X_transformed)

    # 7. Calculate global feature importance
    if isinstance(shap_values, list):
        values = np.mean(
            np.abs(np.stack(shap_values, axis=0)),
            axis=0
        )

    else:
        values = np.asarray(shap_values)

        if values.ndim == 3:
            values = np.mean(np.abs(values), axis=2)
        elif values.ndim == 2:
            values = np.abs(values)
        else:
            raise ValueError(
                f"Unexpected SHAP output shape: {values.shape}"
            )

    importance = pd.DataFrame({
        "Feature": features,
        "Mean Absolute SHAP Value": values.mean(axis=0)
    })

    importance = importance.sort_values(
        by="Mean Absolute SHAP Value",
        ascending=False
    )

    # 8. Save feature importance
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "shap_feature_importance.csv"

    importance.to_csv(
        csv_path,
        index=False
    )

    # 9. Generate feature importance chart
    top_features = importance.head(15).sort_values(
        "Mean Absolute SHAP Value"
    )

    plt.figure(figsize=(11, 7))

    plt.barh(
        top_features["Feature"],
        top_features["Mean Absolute SHAP Value"]
    )

    plt.title("CyberSense AI - SHAP Feature Importance")
    plt.xlabel("Mean Absolute SHAP Value")
    plt.ylabel("Network Features")

    plt.tight_layout()

    chart_path = OUTPUT_DIR / "shap_feature_importance.png"

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # 10. Display results
    print("\n===== TOP 10 IMPORTANT FEATURES =====")
    print(importance.head(10).to_string(index=False))

    print("\nSHAP analysis completed successfully!")
    print("CSV:", csv_path)
    print("Chart:", chart_path)


if __name__ == "__main__":
    explain_model()
