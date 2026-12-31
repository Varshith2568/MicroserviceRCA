
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.multioutput import MultiOutputClassifier

ROOT = Path(__file__).resolve().parents[1]

features = pd.read_csv(ROOT / "datasets/rca_features_v1.csv")
labels = pd.read_csv(ROOT / "datasets/rca_labels_v1.csv")

metadata = pd.read_csv(
    ROOT / "datasets/full_campaign_20261217_01/valid_trials.csv",
    usecols=["trial_id", "scenario_id"]
)

features = features.merge(
    metadata, on="trial_id", validate="one_to_one"
)

data = features.merge(
    labels, on="trial_id", validate="one_to_one"
)

scenarios = [
    "EXP003", "EXP006", "EXP009", "EXP012",
    "EXP016", "EXP017", "EXP018", "EXP019"
]

excluded = ["trial_id", "split", "scenario_id"]

global_features = [
    c for c in features.columns
    if c not in excluded
    and not c.startswith("quality_")
    and not c.startswith("available_quality_")
]

services = {
    "inventory": [
        "cause_inventory_error",
        "cause_inventory_intermittent_error",
        "cause_inventory_latency",
    ],
    "payment": [
        "cause_payment_error",
        "cause_payment_intermittent_error",
        "cause_payment_latency",
    ],
}

def get_local_features(service):
    return [
        c for c in global_features
        if c.startswith(f"{service}_")
        or c.startswith(
            f"outcome_order_downstream_outcomes_{service}_"
        )
    ]

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=int)
    predicted = np.asarray(predicted, dtype=int)

    tp = int(((actual == 1) & (predicted == 1)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    exact_match = np.all(actual == predicted, axis=1).mean()

    return {
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "exact_match": exact_match,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
    }

all_predictions = []
scenario_results = []

for scenario in scenarios:

    train = data["scenario_id"] != scenario
    test = data["scenario_id"] == scenario

    print("\nProcessing:", scenario)

    for service, causes in services.items():

        y_train = data.loc[train, causes].astype(int)
        y_test = data.loc[test, causes].astype(int)

        for variant, columns in [
            ("global", global_features),
            ("local", get_local_features(service)),
        ]:

            X_train = data.loc[train, columns]
            X_test = data.loc[test, columns]

            imputer = SimpleImputer(strategy="median")

            X_train = imputer.fit_transform(X_train)
            X_test = imputer.transform(X_test)

            model = MultiOutputClassifier(
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                )
            )

            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            actual = y_test.to_numpy()

            metrics = calculate_metrics(actual, predictions)

            scenario_results.append({
                "scenario": scenario,
                "service": service,
                "variant": variant,
                "test_trials": len(actual),
                **metrics,
            })

            test_rows = data.loc[test].reset_index(drop=True)

            for i, cause in enumerate(causes):

                for j in range(len(actual)):

                    all_predictions.append({
                        "trial_id": test_rows.loc[j, "trial_id"],
                        "scenario": scenario,
                        "root_cause_count": test_rows.loc[
                            j, "root_cause_count"
                        ],
                        "service": service,
                        "variant": variant,
                        "cause": cause,
                        "actual": int(actual[j, i]),
                        "predicted": int(predictions[j, i]),
                    })

scenario_df = pd.DataFrame(scenario_results)
pred_df = pd.DataFrame(all_predictions)

output = ROOT / "experiments/eight_scenario_aggregate_v1"
output.mkdir(parents=True, exist_ok=True)

scenario_df.to_csv(
    output / "scenario_metrics.csv", index=False
)

pred_df.to_csv(
    output / "out_of_scenario_predictions.csv", index=False
)

aggregate_results = []

for service in services:

    for variant in ["global", "local"]:

        subset = pred_df[
            (pred_df["service"] == service)
            & (pred_df["variant"] == variant)
        ]

        actual = subset["actual"].to_numpy()
        predicted = subset["predicted"].to_numpy()

        metrics = calculate_metrics(
            actual.reshape(-1, 1),
            predicted.reshape(-1, 1)
        )

        # Exact match must be calculated across all three causes
        # for each trial, not across individual cause rows.
        wide = subset.pivot(
            index="trial_id",
            columns="cause",
            values=["actual", "predicted"]
        )

        actual_matrix = wide["actual"].to_numpy()
        predicted_matrix = wide["predicted"].to_numpy()

        exact = np.all(
            actual_matrix == predicted_matrix, axis=1
        ).mean()

        aggregate_results.append({
            "service": service,
            "variant": variant,
            "trials": len(wide),
            **metrics,
            "exact_match": exact,
        })

        for group, condition in [
            ("single_fault", subset["root_cause_count"] == 1),
            ("multi_fault", subset["root_cause_count"] >= 2),
        ]:

            group_data = subset[condition]

            group_wide = group_data.pivot(
                index="trial_id",
                columns="cause",
                values=["actual", "predicted"]
            )

            if len(group_wide) == 0:
                continue

            group_actual = group_wide["actual"].to_numpy()
            group_predicted = group_wide["predicted"].to_numpy()

            group_metrics = calculate_metrics(
                group_actual.reshape(-1, 1),
                group_predicted.reshape(-1, 1)
            )

            group_exact = np.all(
                group_actual == group_predicted, axis=1
            ).mean()

            aggregate_results.append({
                "service": service,
                "variant": variant,
                "trials": len(group_wide),
                "evaluation_group": group,
                **group_metrics,
                "exact_match": group_exact,
            })

aggregate_df = pd.DataFrame(aggregate_results)

aggregate_df.to_csv(
    output / "aggregate_metrics.csv", index=False
)

print("\n" + "=" * 75)
print("AGGREGATE RESULTS")
print("=" * 75)

print(
    aggregate_df[
        [
            "service", "variant", "trials",
            "precision", "recall", "specificity",
            "f1", "exact_match"
        ]
    ].to_string(index=False)
)

print("\nSaved:", output)
