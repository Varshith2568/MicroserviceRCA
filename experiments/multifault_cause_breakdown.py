
import pandas as pd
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

causes = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]

excluded = ["trial_id", "split", "scenario_id"]

predictors = [
    c for c in features.columns
    if c not in excluded
    and not c.startswith("quality_")
    and not c.startswith("available_quality_")
]

results = []

for scenario in ["EXP016", "EXP017", "EXP018", "EXP019"]:

    train = data["scenario_id"] != scenario
    test = data["scenario_id"] == scenario

    X_train = data.loc[train, predictors]
    X_test = data.loc[test, predictors]

    y_train = data.loc[train, causes].astype(int)
    y_test = data.loc[test, causes].astype(int)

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

    print(f"\n{'=' * 65}")
    print(f"HELD-OUT SCENARIO: {scenario}")
    print(f"{'=' * 65}")

    for i, cause in enumerate(causes):

        actual = y_test[cause].values
        predicted = predictions[:, i]

        tp = ((actual == 1) & (predicted == 1)).sum()
        fp = ((actual == 0) & (predicted == 1)).sum()
        fn = ((actual == 1) & (predicted == 0)).sum()

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        results.append({
            "scenario": scenario,
            "cause": cause,
            "actual_positives": int(actual.sum()),
            "predicted_positives": int(predicted.sum()),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

        print(
            f"{cause}: "
            f"Actual={actual.sum()}, "
            f"Predicted={predicted.sum()}, "
            f"TP={tp}, FP={fp}, FN={fn}, "
            f"Precision={precision:.3f}, "
            f"Recall={recall:.3f}, "
            f"F1={f1:.3f}"
        )

output = ROOT / "experiments/multifault_cause_breakdown_v1"
output.mkdir(parents=True, exist_ok=True)

result_df = pd.DataFrame(results)
result_df.to_csv(output / "cause_breakdown.csv", index=False)

print("\nSaved:", output)
