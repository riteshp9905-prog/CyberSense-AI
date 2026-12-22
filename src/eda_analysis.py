
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

print("\n===== CYBERSENSE AI - EDA =====")

# Load cleaned dataset
file_path = Path("data/processed/CICIDS2017_cleaned.csv")

if not file_path.exists():
    raise FileNotFoundError("Cleaned dataset not found. Run preprocessing first.")

df = pd.read_csv(file_path, low_memory=False)

output_dir = Path("data/processed/eda")
output_dir.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("\nDataset Shape:", df.shape)

# 1. Label Distribution
print("\n1. Attack Distribution:")
print(df["Label"].value_counts())

plt.figure(figsize=(12, 7))
order = df["Label"].value_counts().index

sns.countplot(data=df, y="Label", order=order)
plt.title("Network Traffic Attack Distribution")
plt.xlabel("Number of Records")
plt.ylabel("Attack Category")
plt.tight_layout()
plt.savefig(output_dir / "attack_distribution.png", dpi=300)
plt.show()
plt.close()

# 2. Normal vs Attack
df["Traffic Type"] = np.where(
    df["Label"].str.upper() == "BENIGN",
    "Normal",
    "Attack"
)

traffic_counts = df["Traffic Type"].value_counts()

print("\n2. Normal vs Attack:")
print(traffic_counts)

plt.figure(figsize=(7, 7))
plt.pie(
    traffic_counts.values,
    labels=traffic_counts.index,
    autopct="%1.1f%%",
    startangle=90
)
plt.title("Normal vs Attack Traffic")
plt.tight_layout()
plt.savefig(output_dir / "normal_vs_attack.png", dpi=300)
plt.show()
plt.close()

# 3. Feature Distribution
features = [
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s",
    "Flow Packets/s"
]

available_features = [f for f in features if f in df.columns]

for feature in available_features:
    plt.figure(figsize=(9, 5))
    sns.histplot(
        data=df,
        x=feature,
        hue="Traffic Type",
        bins=50,
        log_scale=(False, True),
        element="step",
        stat="count",
        common_norm=False
    )
    plt.title(f"Distribution of {feature}")
    plt.tight_layout()
    safe_name = feature.replace("/", "_").replace(" ", "_")
    plt.savefig(output_dir / f"{safe_name}.png", dpi=300)
    plt.close()

# 4. Correlation Heatmap
numeric_df = df.select_dtypes(include=np.number)

# Sample for faster correlation calculation
sample_df = numeric_df.sample(
    n=min(10000, len(numeric_df)),
    random_state=42
)

correlation = sample_df.corr()

plt.figure(figsize=(18, 14))
sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    xticklabels=True,
    yticklabels=True
)
plt.title("Network Traffic Feature Correlation")
plt.tight_layout()
plt.savefig(output_dir / "correlation_heatmap.png", dpi=300)
plt.close()

# 5. Summary
print("\n5. Numerical Feature Summary:")
print(df[available_features].describe().round(2))

print("\nEDA graphs saved in:", output_dir)
print("\n===== EDA COMPLETED SUCCESSFULLY =====")

