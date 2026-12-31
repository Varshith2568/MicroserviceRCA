
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score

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

cause = "cause_payment_latency"

excluded = ["trial_id", "split", "scenario_id"]

global_features = [
    c for c in features.columns
    if c not in excluded
    and not c.startswith("quality_")
    and not c.startswith("available_quality_")
]

local_features = [
    c for c in global_features
    if c.startswith("payment_")
    or c.startswith(
        "outcome_order_downstream_outcomes_payment_"
    )
]

scenarios = [
    "EXP003", "EXP006", "EXP009", "EXP012",
    "EXP016", "EXP017", "EXP018", "EXP019"
]

thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

def fit_model(train, test):

    X_train = train[local_features]
    X_test = test[local_features]

    y_train = train[cause].astype(int).to_numpy()

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    return model.predict_proba(X_test)[:, 1]

results = []

for outer_scenario in scenarios:

    outer_train = data[
        data["scenario_id"] != outer_scenario
    ].copy()

    outer_test = data[
        data["scenario_id"] == outer_scenario
    ].copy()

    # Generate inner out-of-scenario probabilities
    # using only the outer training data.
    inner_probabilities = []
    inner_actual = []

    inner_scenarios = outer_train["scenario_id"].unique()

    for inner_scenario in inner_scenarios:

        inner_train = outer_train[
            outer_train["scenario_id"] != inner_scenario
        ]

        inner_test = outer_train[
            outer_train["scenario_id"] == inner_scenario
        ]

        if inner_train[cause].nunique() < 2:
            continue

        probabilities = fit_model(
            inner_train, inner_test
        )

        inner_probabilities.extend(probabilities)
        inner_actual.extend(
            inner_test[cause].astype(int).to_numpy()
        )

    inner_probabilities = np.array(inner_probabilities)
    inner_actual = np.array(inner_actual)

    if len(np.unique(inner_actual)) < 2:
        print("Skipping:", outer_scenario,
              "- insufficient inner validation classes")
        continue

    # Select threshold using inner training-only predictions.
    scores = []

    for threshold in thresholds:

        predictions = (
            inner_probabilities >= threshold
        ).astype(int)

        score = f1_score(
            inner_actual,
            predictions,
            zero_division=0
        )

        scores.append(score)

    best_index = int(np.argmax(scores))
    selected_threshold = thresholds[best_index]

    # Train on all outer training data.
    outer_probabilities = fit_model(
        outer_train, outer_test
    )

    actual = outer_test[cause].astype(int).to_numpy()

    predictions = (
        outer_probabilities >= selected_threshold
    ).astype(int)

    tp = int(((actual == 1) & (predictions == 1)).sum())
    fp = int(((actual == 0) & (predictions == 1)).sum())
    fn = int(((actual == 1) & (predictions == 0)).sum())
    tn = int(((actual == 0) & (predictions == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    specificity = tn / (tn + fp) if tn + fp else np.nan

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    results.append({
        "heldout_scenario": outer_scenario,
        "selected_threshold": selected_threshold,
        "inner_validation_f1": scores[best_index],
        "actual_positives": int(actual.sum()),
        "predicted_positives": int(predictions.sum()),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    })

    print(
        f"\n{outer_scenario}: "
        f"threshold={selected_threshold:.2f}, "
        f"inner_F1={scores[best_index]:.4f}, "
        f"outer_F1={f1:.4f}, "
        f"TP={tp}, FP={fp}, FN={fn}, TN={tn}"
    )

output = ROOT / "experiments/payment_nested_threshold_v1"
output.mkdir(parents=True, exist_ok=True)

result_df = pd.DataFrame(results)

result_df.to_csv(
    output / "nested_threshold_results.csv",
    index=False
)

print("\nFINAL RESULTS")
print(result_df.to_string(index=False))
print("\nSaved:", output)
