
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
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

def local_features(service):
    return [
        c for c in global_features
        if c.startswith(f"{service}_")
        or c.startswith(
            f"outcome_order_downstream_outcomes_{service}_"
        )
    ]

def train_and_predict(X_train, X_test, y_train):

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
    return model.predict(X_test)

results = []

for scenario in [
    "EXP003", "EXP006", "EXP009", "EXP012",
    "EXP016", "EXP017", "EXP018", "EXP019"
]:

    train = data["scenario_id"] != scenario
    test = data["scenario_id"] == scenario

    print("\n" + "=" * 70)
    print("HELD-OUT SCENARIO:", scenario)
    print("=" * 70)

    for service, causes in services.items():

        y_train = data.loc[train, causes].astype(int)
        y_test = data.loc[test, causes].astype(int)

        print(f"\nSERVICE: {service.upper()}")

        for variant, columns in [
            ("global", global_features),
            ("local", local_features(service)),
        ]:

            predictions = train_and_predict(
                data.loc[train, columns],
                data.loc[test, columns],
                y_train,
            )

            actual = y_test.to_numpy()

            exact = (
                predictions == actual
            ).all(axis=1).mean()

            micro = f1_score(
                actual,
                predictions,
                average="micro",
                zero_division=0,
            )

            print(
                f"{variant}: features={len(columns)}, "
                f"exact_match={exact:.4f}, "
                f"micro_F1={micro:.4f}"
            )

            for i, cause in enumerate(causes):

                tp = (
                    (actual[:, i] == 1)
                    & (predictions[:, i] == 1)
                ).sum()

                fn = (
                    (actual[:, i] == 1)
                    & (predictions[:, i] == 0)
                ).sum()

                recall = tp / (tp + fn) if tp + fn else 0

                results.append({
                    "scenario": scenario,
                    "service": service,
                    "variant": variant,
                    "cause": cause,
                    "recall": recall,
                    "exact_match": exact,
                    "micro_f1": micro,
                    "feature_count": len(columns),
                })

output = ROOT / "experiments/fair_service_comparison_v1"
output.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(
    output / "comparison.csv",
    index=False
)

print("\nSaved:", output)
