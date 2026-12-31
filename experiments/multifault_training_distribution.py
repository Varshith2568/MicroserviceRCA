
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

comparisons = {
    "EXP017": {
        "cause_payment_intermittent_error": [
            "payment_error_ratio",
            "payment_error_count",
            "payment_avg_latency_s",
            "order_error_ratio",
            "order_error_count",
            "order_avg_latency_s",
            "outcome_order_http_status_codes_502",
        ],
    },
    "EXP018": {
        "cause_inventory_latency": [
            "inventory_avg_latency_s",
            "inventory_error_ratio",
            "inventory_error_count",
            "payment_error_ratio",
            "payment_error_count",
            "payment_avg_latency_s",
            "order_error_ratio",
            "order_error_count",
            "order_avg_latency_s",
        ],
    },
    "EXP019": {
        "cause_payment_latency": [
            "payment_avg_latency_s",
            "payment_error_ratio",
            "payment_error_count",
            "inventory_error_ratio",
            "inventory_error_count",
            "inventory_avg_latency_s",
            "order_error_ratio",
            "order_error_count",
            "order_avg_latency_s",
        ],
    },
}

results = []

for scenario, cause_features in comparisons.items():

    train = data[data["scenario_id"] != scenario]
    test = data[data["scenario_id"] == scenario]

    print("\n" + "=" * 75)
    print("HELD-OUT SCENARIO:", scenario)
    print("=" * 75)

    for cause, columns in cause_features.items():

        train_positive = train[train[cause] == 1]
        test_positive = test[test[cause] == 1]

        print("\nROOT CAUSE:", cause)
        print("Training positive trials:", len(train_positive))
        print("Held-out positive trials:", len(test_positive))

        for column in columns:

            train_values = train_positive[column].dropna()
            test_values = test_positive[column].dropna()

            train_median = train_values.median()
            test_median = test_values.median()

            train_q25 = train_values.quantile(0.25)
            train_q75 = train_values.quantile(0.75)

            test_q25 = test_values.quantile(0.25)
            test_q75 = test_values.quantile(0.75)

            print(
                f"\n{column}"
                f"\n  Training median: {train_median:.4f}"
                f"\n  Training IQR: {train_q25:.4f} - {train_q75:.4f}"
                f"\n  Held-out median: {test_median:.4f}"
                f"\n  Held-out IQR: {test_q25:.4f} - {test_q75:.4f}"
            )

            results.append({
                "scenario": scenario,
                "cause": cause,
                "feature": column,
                "training_median": train_median,
                "training_q25": train_q25,
                "training_q75": train_q75,
                "heldout_median": test_median,
                "heldout_q25": test_q25,
                "heldout_q75": test_q75,
            })

output = ROOT / "experiments/multifault_training_distribution_v1"
output.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(
    output / "distribution_comparison.csv",
    index=False
)

print("\nSaved:", output)
