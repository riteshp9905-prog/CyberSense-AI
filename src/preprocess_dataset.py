
import pandas as pd
import numpy as np
from pathlib import Path

print("\n===== CYBERSENSE AI =====")
print("DATA PREPROCESSING STARTED")

# File paths
input_path = Path("data/raw/CICIDS2017.csv")
output_path = Path("data/processed/CICIDS2017_cleaned.csv")

if not input_path.exists():
    raise FileNotFoundError(f"Dataset not found: {input_path}")

# 1. Load dataset
df = pd.read_csv(input_path, low_memory=False)

print("\nOriginal Dataset Shape:", df.shape)

# 2. Clean column names
df.columns = df.columns.str.strip()

# 3. Remove exact duplicate columns
duplicate_columns = []

for i in range(len(df.columns)):
    for j in range(i + 1, len(df.columns)):
        if df.columns[i] == df.columns[j]:
            duplicate_columns.append(df.columns[j])
            break

if duplicate_columns:
    print("\nDuplicate column names:", duplicate_columns)
    df = df.loc[:, ~df.columns.duplicated()]

# Check duplicate-looking columns with suffixes
if "Fwd Header Length" in df.columns and "Fwd Header Length.1" in df.columns:
    same = df["Fwd Header Length"].equals(df["Fwd Header Length.1"])
    print("\nFwd Header Length columns identical:", same)

    if same:
        df.drop(columns=["Fwd Header Length.1"], inplace=True)
        print("Removed identical duplicate feature.")

# 4. Clean target labels
if "Label" not in df.columns:
    raise ValueError("Target column 'Label' not found!")

df["Label"] = df["Label"].astype("string").str.strip()

# Remove rows without target labels
before = len(df)
df = df.dropna(subset=["Label"])
print("\nRows removed due to missing labels:", before - len(df))

# 5. Convert feature columns to numeric
feature_columns = [col for col in df.columns if col != "Label"]

for col in feature_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 6. Replace infinite values
numeric_columns = df.select_dtypes(include=np.number).columns

infinite_count = np.isinf(df[numeric_columns]).sum().sum()
print("\nInfinite values found:", infinite_count)

df[numeric_columns] = df[numeric_columns].replace(
    [np.inf, -np.inf], np.nan
)

# 7. Handle missing values using median
missing_before = df[numeric_columns].isnull().sum().sum()
print("Missing numeric values before cleaning:", missing_before)

for col in numeric_columns:
    median_value = df[col].median()

    if pd.isna(median_value):
        df.drop(columns=[col], inplace=True)
    else:
        df[col] = df[col].fillna(median_value)

print("Missing numeric values after cleaning:",
      df.select_dtypes(include=np.number).isnull().sum().sum())

# 8. Check duplicate records (do not remove yet)
duplicate_count = df.duplicated().sum()
print("\nExact duplicate rows found:", duplicate_count)
print("Duplicate rows retained for further investigation.")

# 9. Final validation
print("\nCleaned Dataset Shape:", df.shape)

print("\nFinal Label Distribution:")
print(df["Label"].value_counts())

# 10. Save cleaned dataset
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print("\nCleaned dataset saved at:", output_path)
print("\n===== PREPROCESSING COMPLETED =====")
