
import pandas as pd
from pathlib import Path

file_path = Path("data/raw/CICIDS2017.csv")

print("\n===== CYBERSENSE AI =====")
print("DATASET INSPECTION")

if not file_path.exists():
    print("ERROR: Dataset file not found!")
else:
    df = pd.read_csv(file_path, low_memory=False)

    print("\n1. Dataset Shape:")
    print(df.shape)

    print("\n2. First 5 Records:")
    print(df.head())

    print("\n3. Column Names:")
    print(df.columns.tolist())

    print("\n4. Missing Values:")
    print(df.isnull().sum().sum())

    print("\n5. Data Types:")
    print(df.dtypes)

    print("\n6. Target / Label Distribution:")
    label_columns = [
        col for col in df.columns
        if col.strip().lower() in ["label", "class"]
    ]

    if label_columns:
        print(df[label_columns[0]].value_counts())
    else:
        print("Label column not identified.")

    print("\n===== INSPECTION COMPLETED =====")

