
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]

CAMPAIGN = ROOT / "datasets/full_campaign_20261217_01"
OUTPUT = ROOT / "experiments/payment_trainonly_nested_v1"

OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET = "cause_payment_latency"

# --------------------------------------------------
# 1. Load original campaign metadata and manifest
# --------------------------------------------------

features = pd.read_csv(ROOT / "datasets/rca_features_v1.csv")
labels = pd.read_csv(ROOT / "datasets/rca_labels_v1.csv")

metadata = pd.read_csv(
    CAMPAIGN / "valid_trials.csv",
    usecols=["trial_id", "run_id", "scenario_id"],
)

with open(CAMPAIGN / "manifest.json") as f:
    manifest = json.load(f)

run_splits = manifest["run_splits"]
run_ids = manifest["run_ids"]

# Convert run UUIDs into run numbers
uuid_to_run_number = {
    run_uuid: run_number
    for run_number, run_uuid in run_ids.items()
}

metadata["run_number"] = metadata["run_id"].map(
    uuid_to_run_number
)

metadata["campaign_split"] = metadata["run_number"].map(
    run_splits
)

if metadata["campaign_split"].isna().any():
    raise ValueError("Some run IDs are missing from manifest.")

data = features.merge(
    labels,
    on=["trial_id", "split"],
    validate="one_to_one",
)

data = data.merge(
    metadata,
    on="trial_id",
    validate="one_to_one",
)

if not (data["split"] == data["campaign_split"]).all():
    raise ValueError("Feature split does not match campaign manifest.")

train_data = data[data["campaign_split"] == "train"].copy()
test_data = data[data["campaign_split"] == "test"].copy()

if len(train_data) != 300 or len(test_data) != 100:
    raise ValueError(
        f"Unexpected split: train={len(train_data)}, "
        f"test={len(test_data)}"
    )

print("Training trials:", len(train_data))
print("Untouched test trials:", len(test_data))

# --------------------------------------------------
# 2. Reproduce Payment-local feature selection
# --------------------------------------------------

excluded = ["trial_id", "split", "scenario_id",
            "run_id", "campaign_split"]

global_features = [
    c for c in features.columns
    if c not in excluded
    and not c.startswith("quality_")
    and not c.startswith("available_quality_")
]

payment_features = [
    c for c in global_features
    if c.startswith("payment_")
    or c.startswith(
        "outcome_order_downstream_outcomes_payment_"
    )
]

if not payment_features:
    raise ValueError("No Payment-local features found.")

if TARGET in payment_features:
    raise ValueError("Target leakage detected.")

print("Payment-local feature count:", len(payment_features))
print("Target:", TARGET)

# --------------------------------------------------
# 3. Model probability helper
# --------------------------------------------------

def fit_predict_probability(train, validation):

    X_train = train[payment_features]
    X_validation = validation[payment_features]

    y_train = train[TARGET].astype(int)

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_validation = imputer.transform(X_validation)

    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    classes = list(model.classes_)

    if 1 not in classes:
        return np.zeros(len(validation))

    positive_index = classes.index(1)

    return model.predict_proba(X_validation)[:, positive_index]


# --------------------------------------------------
# 4. Inner scenario-held-out OOF predictions
#    ONLY within the original 300 training trials
# --------------------------------------------------

inner_probabilities = []
inner_actuals = []
inner_trial_ids = []

scenarios = sorted(train_data["scenario_id"].unique())

print("\nInner validation scenarios:", scenarios)

for scenario in scenarios:

    inner_train = train_data[
        train_data["scenario_id"] != scenario
    ].copy()

    inner_validation = train_data[
        train_data["scenario_id"] == scenario
    ].copy()

    if inner_train[TARGET].nunique() < 2:
        warnings.warn(
            f"Skipping {scenario}: inner training has one class."
        )
        continue

    probabilities = fit_predict_probability(
        inner_train,
        inner_validation,
    )

    inner_probabilities.extend(probabilities.tolist())
    inner_actuals.extend(
        inner_validation[TARGET].astype(int).tolist()
    )
    inner_trial_ids.extend(
        inner_validation["trial_id"].tolist()
    )

    print(
        f"{scenario}: "
        f"validation={len(inner_validation)}, "
        f"positive={int(inner_validation[TARGET].sum())}"
    )

y_inner = np.array(inner_actuals, dtype=int)
p_inner = np.array(inner_probabilities, dtype=float)

if len(y_inner) != len(train_data):
    raise ValueError(
        "Inner OOF predictions do not cover all training trials."
    )

# --------------------------------------------------
# 5. Select threshold using training OOF predictions
# --------------------------------------------------

threshold_results = []

for threshold in np.arange(0.05, 0.951, 0.01):

    predictions = (p_inner >= threshold).astype(int)

    score = f1_score(
        y_inner,
        predictions,
        zero_division=0,
    )

    threshold_results.append({
        "threshold": round(float(threshold), 2),
        "f1": float(score),
    })

# Highest threshold breaks F1 ties, favouring fewer
# positive predictions when F1 is identical.

best = max(
    threshold_results,
    key=lambda row: (row["f1"], row["threshold"]),
)

selected_threshold = best["threshold"]

print("\nSelected threshold:", selected_threshold)
print("Inner OOF F1:", round(best["f1"], 4))

pd.DataFrame(threshold_results).to_csv(
    OUTPUT / "inner_threshold_search.csv",
    index=False,
)

pd.DataFrame({
    "trial_id": inner_trial_ids,
    "actual": y_inner,
    "probability": p_inner,
}).to_csv(
    OUTPUT / "inner_oof_predictions.csv",
    index=False,
)

# --------------------------------------------------
# 6. Train final model on all 300 training trials
# --------------------------------------------------

final_probabilities = fit_predict_probability(
    train_data,
    test_data,
)

# --------------------------------------------------
# 7. Evaluate once on untouched 100 test trials
# --------------------------------------------------

y_test = test_data[TARGET].astype(int).to_numpy()

y_pred = (
    final_probabilities >= selected_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1],
).ravel()

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

specificity = (
    tn / (tn + fp)
    if tn + fp > 0 else None
)

results = {
    "experiment": "training_only_nested_threshold_validation",
    "training_trials": len(train_data),
    "test_trials": len(test_data),
    "payment_local_feature_count": len(payment_features),
    "selected_threshold": selected_threshold,
    "inner_oof_f1": best["f1"],
    "test_actual_positives": int(y_test.sum()),
    "test_predicted_positives": int(y_pred.sum()),
    "TP": int(tp),
    "FP": int(fp),
    "FN": int(fn),
    "TN": int(tn),
    "precision": float(precision),
    "recall": float(recall),
    "specificity": (
        float(specificity)
        if specificity is not None else None
    ),
    "f1": float(f1),
}

with open(OUTPUT / "final_test_metrics.json", "w") as f:
    json.dump(results, f, indent=2)

predictions = test_data[
    ["trial_id", "scenario_id", "run_id"]
].copy()

predictions["actual"] = y_test
predictions["probability"] = final_probabilities
predictions["predicted"] = y_pred

predictions.to_csv(
    OUTPUT / "final_test_predictions.csv",
    index=False,
)

print("\n" + "=" * 65)
print("FINAL UNTOUCHED TEST RESULTS")
print("=" * 65)

for key, value in results.items():
    print(f"{key}: {value}")

print("\nSaved results to:", OUTPUT)
