
import json
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, f1_score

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

    if any(y_train[c].sum() == 0 for c in causes):
        print(f"Skipping {scenario}: missing training class")
        continue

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

    exact = accuracy_score(y_test, predictions)
    micro_f1 = f1_score(
        y_test, predictions, average="micro", zero_division=0
    )

    results.append({
        "heldout_scenario": scenario,
        "test_trials": len(X_test),
        "exact_match_accuracy": exact,
        "micro_f1": micro_f1,
    })

result_df = pd.DataFrame(results)

print("\nMULTI-FAULT SCENARIO COMPARISON")
print(result_df.to_string(index=False))

OUTPUT = ROOT / "experiments/multifault_scenario_comparison_v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

result_df.to_csv(OUTPUT / "comparison.csv", index=False)

print("\nSaved:", OUTPUT)
