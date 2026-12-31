
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
DATA_FILE = Path("datasets/metrics_clean.csv")
OUTPUT_DIR = Path("experiments/eda_results")

# Load dataset
df = pd.read_csv(DATA_FILE)

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Feature columns
metrics = [
    "payment_avg_latency",
    "order_avg_latency",
    "inventory_avg_latency",
    "payment_5xx_rate"
]

# Convert latency from seconds to milliseconds for easier interpretation
df["payment_latency_ms"] = df["payment_avg_latency"] * 1000
df["order_latency_ms"] = df["order_avg_latency"] * 1000
df["inventory_latency_ms"] = df["inventory_avg_latency"] * 1000

display_metrics = [
    "payment_latency_ms",
    "order_latency_ms",
    "inventory_latency_ms",
    "payment_5xx_rate"
]

# --------------------------------------------------
# 1. Dataset overview
# --------------------------------------------------

print("\n========== DATASET OVERVIEW ==========")
print("Total samples:", len(df))
print("\nSamples per mode:")
print(df["experiment_mode"].value_counts())

# --------------------------------------------------
# 2. Summary statistics
# --------------------------------------------------

print("\n========== SUMMARY STATISTICS ==========")

summary = df.groupby("experiment_mode")[display_metrics].agg(
    ["mean", "median", "std", "min", "max"]
)

print(summary)

summary.to_csv(OUTPUT_DIR / "summary_statistics.csv")

# --------------------------------------------------
# 3. Bar charts: Compare average metrics by mode
# --------------------------------------------------

for metric in display_metrics:

    averages = df.groupby("experiment_mode")[metric].mean()

    plt.figure(figsize=(8, 5))
    averages.plot(kind="bar")

    plt.title(f"Average {metric} by Fault Mode")
    plt.xlabel("Experiment Mode")
    plt.ylabel(metric)
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output_file = OUTPUT_DIR / f"{metric}_comparison.png"
    plt.savefig(output_file, dpi=300)
    plt.close()

    print("Saved graph:", output_file)

# --------------------------------------------------
# 4. Boxplots: Show variation in telemetry
# --------------------------------------------------

for metric in display_metrics:

    plt.figure(figsize=(8, 5))

    df.boxplot(
        column=metric,
        by="experiment_mode"
    )

    plt.title(f"Distribution of {metric}")
    plt.suptitle("")
    plt.xlabel("Experiment Mode")
    plt.ylabel(metric)

    plt.tight_layout()

    output_file = OUTPUT_DIR / f"{metric}_boxplot.png"
    plt.savefig(output_file, dpi=300)
    plt.close()

    print("Saved graph:", output_file)

# --------------------------------------------------
# 5. Correlation heatmap
# --------------------------------------------------

correlation = df[display_metrics].corr()

plt.figure(figsize=(8, 6))

plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(display_metrics)),
    display_metrics,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(display_metrics)),
    display_metrics
)

plt.title("Telemetry Feature Correlation")

for i in range(len(display_metrics)):
    for j in range(len(display_metrics)):
        plt.text(
            j,
            i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.tight_layout()

heatmap_file = OUTPUT_DIR / "correlation_heatmap.png"
plt.savefig(heatmap_file, dpi=300)
plt.close()

print("Saved graph:", heatmap_file)

# --------------------------------------------------
# 6. Finish
# --------------------------------------------------

print("\nEDA completed successfully.")
print("Results directory:", OUTPUT_DIR)
