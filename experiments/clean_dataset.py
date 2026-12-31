
import pandas as pd
from pathlib import Path

# Input and output files
INPUT_FILE = Path("datasets/metrics.csv")
OUTPUT_FILE = Path("datasets/metrics_clean.csv")

# Load raw dataset
df = pd.read_csv(INPUT_FILE)

# Validate required columns
required_columns = [
    "timestamp",
    "experiment_mode",
    "payment_avg_latency",
    "order_avg_latency",
    "inventory_avg_latency",
    "payment_5xx_rate"
]

missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Remove only the transitional error sample:
# Error mode, high payment latency, but zero 5xx rate
transition_rows = (
    (df["experiment_mode"] == "error")
    & (df["payment_avg_latency"] > 1)
    & (df["payment_5xx_rate"] == 0)
)

print("Transition rows detected:")
print(df[transition_rows])

df_clean = df.loc[~transition_rows].copy()

# Check missing values
print("\nMissing values:")
print(df_clean.isnull().sum())

# Save cleaned dataset
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df_clean.to_csv(OUTPUT_FILE, index=False)

# Display dataset summary
print("\nSamples per experiment mode:")
print(df_clean["experiment_mode"].value_counts())

print("\nCleaned dataset shape:", df_clean.shape)
print("Saved to:", OUTPUT_FILE)
