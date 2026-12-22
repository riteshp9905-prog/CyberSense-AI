
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# =====================================
# PROJECT CONFIGURATION
# =====================================

print("\n===== CYBERSENSE AI =====")
print("RANDOM FOREST MODEL TRAINING & EVALUATION")


DATA_PATH = Path("data/processed/CICIDS2017_cleaned.csv")
OUTPUT_DIR = Path("models")
REPORT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)


# =====================================
# 1. LOAD DATASET
# =====================================

print("\n1. Loading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError("Cleaned dataset not found!")

df = pd.read_csv(DATA_PATH, low_memory=False)
df.columns = df.columns.str.strip()

if "Label" not in df.columns:
    raise ValueError("Label column not found!")

df["Label"] = df["Label"].astype(str).str.strip()

print("Dataset Shape:", df.shape)


# =====================================
# 2. SEPARATE FEATURES AND TARGET
# =====================================

print("\n2. Preparing features...")

X = df.drop(columns=["Label"])
y = df["Label"]

X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)

# Remove completely empty columns
X = X.dropna(axis=1, how="all")

# Remove constant columns
X = X.loc[:, X.nunique(dropna=True) > 1]

# Remove duplicate feature columns
X = X.T.drop_duplicates().T

print("Feature Shape:", X.shape)
print("Number of Classes:", y.nunique())

print("\nClass Distribution:")
print(y.value_counts())


# =====================================
# 3. REMOVE EXACT DUPLICATE ROWS
# =====================================

print("\n3. Removing exact duplicate rows...")

combined = X.copy()
combined["Label"] = y

before = len(combined)

combined = combined.drop_duplicates()

removed = before - len(combined)

print("Duplicate rows removed:", removed)

X = combined.drop(columns=["Label"])
y = combined["Label"]


# =====================================
# 4. TRAIN TEST SPLIT
# =====================================

print("\n4. Splitting dataset...")

class_counts = y.value_counts()

if class_counts.min() < 2:
    raise ValueError(
        "A class has fewer than 2 records. "
        "Stratified splitting is not possible."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# =====================================
# 5. BUILD RANDOM FOREST PIPELINE
# =====================================

print("\n5. Building Random Forest model...")

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    )
])


# =====================================
# 6. TRAIN MODEL
# =====================================

print("\n6. Training Random Forest...")

model.fit(X_train, y_train)

print("Model training completed!")


# =====================================
# 7. MODEL PREDICTIONS
# =====================================

print("\n7. Generating predictions...")

y_pred = model.predict(X_test)

print("Predictions completed!")


# =====================================
# 8. PERFORMANCE EVALUATION
# =====================================

print("\n===== MODEL PERFORMANCE EVALUATION =====")

accuracy = accuracy_score(y_test, y_pred)

macro_precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

weighted_recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


# Display metrics

print("\nOVERALL METRICS")

print(f"Accuracy:           {accuracy:.4f}")
print(f"Macro Precision:    {macro_precision:.4f}")
print(f"Macro Recall:       {macro_recall:.4f}")
print(f"Macro F1-Score:     {macro_f1:.4f}")

print(f"Weighted Precision: {weighted_precision:.4f}")
print(f"Weighted Recall:    {weighted_recall:.4f}")
print(f"Weighted F1-Score:  {weighted_f1:.4f}")


# =====================================
# 9. CLASSIFICATION REPORT
# =====================================

print("\n===== DETAILED CLASSIFICATION REPORT =====")

report_dict = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

report_df = pd.DataFrame(report_dict).transpose()

report_path = REPORT_DIR / "classification_report.csv"

report_df.to_csv(report_path)

print("\nClassification report saved:", report_path)


# =====================================
# 10. CONFUSION MATRIX
# =====================================

print("\n10. Generating confusion matrix...")

labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(16, 12))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("CyberSense AI - Random Forest Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()

cm_path = OUTPUT_DIR / "confusion_matrix.png"

plt.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Confusion matrix saved:", cm_path)


# =====================================
# 11. SAVE PERFORMANCE SUMMARY
# =====================================

performance = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1-Score",
        "Weighted Precision",
        "Weighted Recall",
        "Weighted F1-Score",
        "Training Records",
        "Testing Records",
        "Total Features",
        "Number of Classes",
        "Duplicate Rows Removed"
    ],

    "Value": [
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
        weighted_precision,
        weighted_recall,
        weighted_f1,
        len(X_train),
        len(X_test),
        X.shape[1],
        y.nunique(),
        removed
    ]
})

performance_path = REPORT_DIR / "model_performance.csv"

performance.to_csv(
    performance_path,
    index=False
)

print("Performance report saved:", performance_path)


# =====================================
# 12. SAVE TRAINED MODEL
# =====================================

print("\n12. Saving trained model...")

joblib.dump(
    model,
    OUTPUT_DIR / "random_forest_model.pkl"
)

joblib.dump(
    list(X.columns),
    OUTPUT_DIR / "feature_columns.pkl"
)

print("Model saved: models/random_forest_model.pkl")
print("Feature list saved: models/feature_columns.pkl")


# =====================================
# FINAL STATUS
# =====================================

print("\n===== CYBERSENSE AI =====")
print("TRAINING AND EVALUATION COMPLETED!")
print("\nGenerated Files:")
print("- models/random_forest_model.pkl")
print("- models/feature_columns.pkl")
print("- models/confusion_matrix.png")
print("- data/processed/classification_report.csv")
print("- data/processed/model_performance.csv")
