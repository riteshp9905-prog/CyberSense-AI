import pandas as pd
import numpy as np
from pathlib import Path

def validate_dataset(file):

    errors = []
    warnings = []

    # 1. Check file extension
    if not file.name.lower().endswith(".csv"):
        return False, ["Invalid file format. Please upload a CSV file."], []

    # 2. Read CSV
    try:
        df = pd.read_csv(file, low_memory=False)
    except Exception as e:
        return False, [f"Unable to read CSV file: {str(e)}"], []

    # 3. Check empty dataset
    if df.empty:
        return False, ["Uploaded CSV file is empty."], []

    # 4. Clean column names
    df.columns = df.columns.astype(str).str.strip()

    # 5. Check duplicate columns
    duplicate_columns = df.columns[df.columns.duplicated()].tolist()

    if duplicate_columns:
        errors.append(
            f"Duplicate columns found: {duplicate_columns}"
        )

    # 6. Check required ML features
    feature_path = Path("models/feature_columns.pkl")

    if not feature_path.exists():
        errors.append("Trained model feature file not found.")
        return False, errors, warnings

    import joblib
    required_features = joblib.load(feature_path)

    missing_features = [
        col for col in required_features
        if col not in df.columns
    ]

    if missing_features:
        errors.append(
            f"Missing required ML features: {missing_features}"
        )

    # 7. Check numeric feature values
    available_features = [
        col for col in required_features
        if col in df.columns
    ]

    for col in available_features:
        numeric_values = pd.to_numeric(
            df[col], errors="coerce"
        )

        invalid_count = (
            numeric_values.isna().sum()
            - df[col].isna().sum()
        )

        if invalid_count > 0:
            warnings.append(
                f"{col}: {invalid_count} invalid numeric values found."
            )

        if numeric_values.isna().sum() > 0:
            warnings.append(
                f"{col}: Missing values found."
            )

        if np.isinf(numeric_values).any():
            warnings.append(
                f"{col}: Infinite values found."
            )

    # 8. Check duplicate rows
    duplicate_rows = df.duplicated().sum()

    if duplicate_rows > 0:
        warnings.append(
            f"{duplicate_rows} duplicate rows found."
        )

    # Final result
    if errors:
        return False, errors, warnings

    return True, [], warnings