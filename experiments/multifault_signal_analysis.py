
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

# Compare single-fault and multi-fault examples for each cause.
comparisons = {
    "inventory_latency": {
        "label": "cause_inventory_latency",
        "single": ["EXP002", "EXP003", "EXP004"],
        "multi": ["EXP016", "EXP018"],
    },
    "payment_latency": {
        "label": "cause_payment_latency",
        "single": ["EXP005", "EXP006", "EXP007"],
        "multi": ["EXP016", "EXP019"],
    },
    "inventory_intermittent": {
        "label": "cause_inventory_intermittent_error",
        "single": ["EXP008", "EXP009", "EXP010"],
        "multi": ["EXP017", "EXP019"],
    },
    "payment_intermittent": {
        "label": "cause_payment_intermittent_error",
        "single": ["EXP011", "EXP012", "EXP013"],
        "multi": ["EXP017", "EXP018"],
    },
}

# Select useful numeric telemetry features.
selected_features = [
    "inventory_avg_latency_s",
    "inventory_error_ratio",
    "inventory_error_count",
    "payment_avg_latency_s",
    "payment_error_ratio",
    "payment_error_count",
    "order_avg_latency_s",
    "order_error_ratio",
    "order_error_count",
    "order_http_request_count",
    "payment_http_request_count",
    "inventory_http_request_count",
    "outcome_order_http_status_codes_502",
    "outcome_order_http_status_codes_503",
]

available_features = [
    col for col in selected_features if col in data.columns
]

results = []

for cause_name, config in comparisons.items():

    label = config["label"]

    single = data[
        data["scenario_id"].isin(config["single"])
        & (data[label] == 1)
    ]

    multi = data[
        data["scenario_id"].isin(config["multi"])
        & (data[label] == 1)
    ]

    print("\n" + "=" * 75)
    print("CAUSE:", cause_name)
    print("=" * 75)

    print("Single-fault trials:", len(single))
    print("Multi-fault trials:", len(multi))

    for feature in available_features:

        single_median = single[feature].median()
        multi_median = multi[feature].median()

        print(
            f"{feature:45s} "
            f"Single={single_median:.4f} "
            f"Multi={multi_median:.4f}"
            if pd.notna(single_median) and pd.notna(multi_median)
            else f"{feature:45s} Single={single_median} Multi={multi_median}"
        )

        results.append({
            "cause": cause_name,
            "feature": feature,
            "single_fault_median": single_median,
            "multi_fault_median": multi_median,
            "single_trials": len(single),
            "multi_trials": len(multi),
        })

output = ROOT / "experiments/multifault_signal_analysis_v1"
output.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(
    output / "signal_comparison.csv",
    index=False
)

print("\nSaved:", output)
