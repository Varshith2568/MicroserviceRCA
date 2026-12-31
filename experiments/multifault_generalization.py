
import json
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    hamming_loss,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = ROOT / "datasets/rca_features_v1.csv"
LABEL_FILE = ROOT / "datasets/rca_labels_v1.csv"
TRIAL_FILE = (
    ROOT / "datasets/full_campaign_20261217_01/valid_trials.csv"
)

OUTPUT_DIR = ROOT / "experiments/multifault_generalization_v1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_SCENARIO = "EXP019"

CAUSE_COLUMNS = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]

# Load datasets
features = pd.read_csv(FEATURE_FILE)
labels = pd.read_csv(LABEL_FILE)

trial_metadata = pd.read_csv(
    TRIAL_FILE,
    usecols=["trial_id", "scenario_id"]
)

features = features.merge(
    trial_metadata,
    on="trial_id",
    how="left",
    validate="one_to_one"
)

if features["scenario_id"].isna().any():
    raise ValueError("Missing scenario IDs detected.")

data = features.merge(
    labels[["trial_id", "root_cause_count"] + CAUSE_COLUMNS],
    on="trial_id",
    validate="one_to_one"
)

# Exclude metadata and quality indicators from predictors.
excluded_columns = [
    "trial_id",
    "split",
    "scenario_id",
    "root_cause_count",
]

predictor_columns = [
    c for c in features.columns
    if c not in excluded_columns
    and not c.startswith("quality_")
    and not c.startswith("available_quality_")
]

# Hold out the entire EXP019 scenario.
train_mask = data["scenario_id"] != TEST_SCENARIO
test_mask = data["scenario_id"] == TEST_SCENARIO

X_train = data.loc[train_mask, predictor_columns]
X_test = data.loc[test_mask, predictor_columns]

y_train = data.loc[train_mask, CAUSE_COLUMNS].astype(int)
y_test = data.loc[test_mask, CAUSE_COLUMNS].astype(int)

if len(X_test) == 0:
    raise ValueError("No test trials found.")

if any(y_train[c].sum() == 0 for c in CAUSE_COLUMNS):
    raise ValueError("A cause class is missing from training.")

assert not (
    set(data.loc[train_mask, "scenario_id"])
    & set(data.loc[test_mask, "scenario_id"])
)

print("Training trials:", len(X_train))
print("Testing trials:", len(X_test))
print("Training scenarios:",
      sorted(data.loc[train_mask, "scenario_id"].unique()))
print("Testing scenario:", TEST_SCENARIO)
print("Training cause supports:", y_train.sum().to_dict())

# Impute using training data only.
imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

# Train multi-output Random Forest.
model = MultiOutputClassifier(
    RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
)

model.fit(X_train_imputed, y_train)

predictions = model.predict(X_test_imputed)

y_pred = pd.DataFrame(
    predictions,
    columns=CAUSE_COLUMNS,
    index=y_test.index,
)

# Calculate evaluation metrics.
metrics = {
    "train_trials": int(len(X_train)),
    "test_trials": int(len(X_test)),
    "test_scenario": TEST_SCENARIO,
    "micro_precision": float(
        precision_score(y_test, y_pred, average="micro", zero_division=0)
    ),
    "micro_recall": float(
        recall_score(y_test, y_pred, average="micro", zero_division=0)
    ),
    "micro_f1": float(
        f1_score(y_test, y_pred, average="micro", zero_division=0)
    ),
    "macro_f1": float(
        f1_score(y_test, y_pred, average="macro", zero_division=0)
    ),
    "exact_match_accuracy": float(
        accuracy_score(y_test, y_pred)
    ),
    "hamming_loss": float(
        hamming_loss(y_test, y_pred)
    ),
    "per_cause_report": classification_report(
        y_test,
        y_pred,
        target_names=CAUSE_COLUMNS,
        output_dict=True,
        zero_division=0,
    ),
}

# Save individual predictions.
prediction_output = data.loc[
    test_mask, ["trial_id", "scenario_id"]
].copy()

for cause in CAUSE_COLUMNS:
    prediction_output[f"actual_{cause}"] = y_test[cause].values
    prediction_output[f"predicted_{cause}"] = y_pred[cause].values

prediction_output.to_csv(
    OUTPUT_DIR / "predictions.csv",
    index=False,
)

with open(OUTPUT_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nMULTI-FAULT GENERALIZATION RESULTS")
print(json.dumps(metrics, indent=4))

print("\nResults saved in:", OUTPUT_DIR)
