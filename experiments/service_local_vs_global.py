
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

causes = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]

excluded = ["trial_id", "split", "scenario_id"]

global_features = [
    c for c in features.columns
    if c not in excluded
    and not c.startswith("quality_")
    and not c.startswith("available_quality_")
]

def get_local_features(service):
    prefix = f"{service}_"
    downstream_prefix = (
        f"outcome_order_downstream_outcomes_{service}_"
    )

    return [
        c for c in global_features
        if c.startswith(prefix) or c.startswith(downstream_prefix)
    ]

def evaluate(X_train, X_test, y_train, y_test):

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

    return predictions

results = []

for scenario in ["EXP016", "EXP017", "EXP018", "EXP019"]:

    train = data["scenario_id"] != scenario
    test = data["scenario_id"] == scenario

    y_train = data.loc[train, causes].astype(int)
    y_test = data.loc[test, causes].astype(int)

    print("\n" + "=" * 70)
    print("HELD-OUT:", scenario)
    print("=" * 70)

    variants = {
        "global": global_features,
        "inventory_local": get_local_features("inventory"),
        "payment_local": get_local_features("payment"),
    }

    for variant, columns in variants.items():

        predictions = evaluate(
            data.loc[train, columns],
            data.loc[test, columns],
            y_train,
            y_test,
        )

        exact = (predictions == y_test.to_numpy()).all(axis=1).mean()

        micro = f1_score(
            y_test,
            predictions,
            average="micro",
            zero_division=0,
        )

        print(
            f"{variant}: features={len(columns)}, "
            f"exact_match={exact:.4f}, micro_F1={micro:.4f}"
        )

        for i, cause in enumerate(causes):

            actual = y_test[cause].to_numpy()
            predicted = predictions[:, i]

            tp = ((actual == 1) & (predicted == 1)).sum()
            fn = ((actual == 1) & (predicted == 0)).sum()

            recall = tp / (tp + fn) if tp + fn else 0

            results.append({
                "scenario": scenario,
                "variant": variant,
                "cause": cause,
                "recall": recall,
                "exact_match": exact,
                "micro_f1": micro,
                "feature_count": len(columns),
            })

output = ROOT / "experiments/service_local_vs_global_v1"
output.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(
    output / "comparison.csv",
    index=False
)

print("\nSaved:", output)
