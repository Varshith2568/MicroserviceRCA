
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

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

local_features = [
    c for c in global_features
    if c.startswith("payment_")
    or c.startswith(
        "outcome_order_downstream_outcomes_payment_"
    )
]

thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

all_results = []

for scenario in scenarios:

    train = data["scenario_id"] != scenario
    test = data["scenario_id"] == scenario

    X_train = data.loc[train, local_features]
    X_test = data.loc[test, local_features]

    y_train = data.loc[train, cause].astype(int).to_numpy()
    y_test = data.loc[test, cause].astype(int).to_numpy()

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

    probabilities = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 65)
    print("HELD-OUT SCENARIO:", scenario)
    print("Actual positives:", int(y_test.sum()))
    print("Probability range:",
          round(probabilities.min(), 4),
          "to",
          round(probabilities.max(), 4))
    print("=" * 65)

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tp = int(((y_test == 1) & (predictions == 1)).sum())
        fp = int(((y_test == 0) & (predictions == 1)).sum())
        fn = int(((y_test == 1) & (predictions == 0)).sum())
        tn = int(((y_test == 0) & (predictions == 0)).sum())

        recall = tp / (tp + fn) if tp + fn else 0
        specificity = tn / (tn + fp) if tn + fp else 0
        precision = tp / (tp + fp) if tp + fp else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        print(
            f"Threshold={threshold:.2f} | "
            f"TP={tp} FP={fp} FN={fn} TN={tn} | "
            f"Precision={precision:.3f} | "
            f"Recall={recall:.3f} | "
            f"Specificity={specificity:.3f} | "
            f"F1={f1:.3f}"
        )

        all_results.append({
            "scenario": scenario,
            "threshold": threshold,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
        })

output = ROOT / "experiments/payment_threshold_sensitivity_v1"
output.mkdir(parents=True, exist_ok=True)

pd.DataFrame(all_results).to_csv(
    output / "threshold_results.csv",
    index=False
)

print("\nSaved:", output)
