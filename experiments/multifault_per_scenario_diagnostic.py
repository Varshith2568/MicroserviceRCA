
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

features = pd.read_csv(ROOT / "datasets/rca_features_v1.csv")
labels = pd.read_csv(ROOT / "datasets/rca_labels_v1.csv")

metadata = pd.read_csv(
    ROOT / "datasets/full_campaign_20261217_01/valid_trials.csv",
    usecols=["trial_id", "scenario_id"]
)

data = (
    features.merge(metadata, on="trial_id", validate="one_to_one")
    .merge(labels, on="trial_id", validate="one_to_one")
)

feature_groups = {
    "Inventory latency": [
        "inventory_avg_latency_s",
        "inventory_error_ratio",
        "inventory_error_count",
    ],
    "Payment latency": [
        "payment_avg_latency_s",
        "payment_error_ratio",
        "payment_error_count",
    ],
    "Inventory intermittent": [
        "inventory_error_ratio",
        "inventory_error_count",
        "inventory_avg_latency_s",
    ],
    "Payment intermittent": [
        "payment_error_ratio",
        "payment_error_count",
        "payment_avg_latency_s",
    ],
    "Order impact": [
        "order_avg_latency_s",
        "order_error_ratio",
        "order_error_count",
        "outcome_order_http_status_codes_502",
    ],
}

scenario_causes = {
    "EXP016": ["Inventory latency", "Payment latency"],
    "EXP017": ["Inventory intermittent", "Payment intermittent"],
    "EXP018": ["Inventory latency", "Payment intermittent"],
    "EXP019": ["Inventory intermittent", "Payment latency"],
}

rows = []

for scenario, causes in scenario_causes.items():

    subset = data[data["scenario_id"] == scenario]

    print("\n" + "=" * 65)
    print(f"SCENARIO: {scenario} | Causes: {', '.join(causes)}")
    print("=" * 65)

    print("Trials:", len(subset))

    for group, columns in feature_groups.items():

        print(f"\n{group}")

        for column in columns:

            if column not in subset.columns:
                continue

            median = subset[column].median()
            missing = int(subset[column].isna().sum())

            print(
                f"  {column}: median={median:.4f}, "
                f"missing={missing}"
                if pd.notna(median)
                else f"  {column}: median=NaN, missing={missing}"
            )

            rows.append({
                "scenario": scenario,
                "causes": ", ".join(causes),
                "feature_group": group,
                "feature": column,
                "median": median,
                "missing_count": missing,
            })

output = ROOT / "experiments/multifault_per_scenario_v1"
output.mkdir(parents=True, exist_ok=True)

pd.DataFrame(rows).to_csv(
    output / "per_scenario_telemetry.csv",
    index=False
)

print("\nSaved:", output)
