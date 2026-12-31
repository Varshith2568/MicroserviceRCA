
import json
import sys
import requests
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "rca-engine"))
from inference import RootCausePredictor

# Load features
features = pd.read_csv(
    ROOT / "datasets/rca_features_v1.csv"
)

# Load campaign information
trials = pd.read_csv(
    ROOT / "datasets/full_campaign_20261217_01/valid_trials.csv",
    usecols=["trial_id", "run_id"]
)

with open(
    ROOT / "datasets/full_campaign_20261217_01/manifest.json"
) as f:
    manifest = json.load(f)

uuid_to_run = {
    run_uuid: run_number
    for run_number, run_uuid in manifest["run_ids"].items()
}

trials["run_number"] = trials["run_id"].map(uuid_to_run)
trials["campaign_split"] = trials["run_number"].map(
    manifest["run_splits"]
)

# Select original held-out test records
test_ids = set(
    trials.loc[
        trials["campaign_split"] == "test",
        "trial_id"
    ]
)

test = features[
    features["trial_id"].isin(test_ids)
].sort_values("trial_id").reset_index(drop=True)

# Load actual labels
labels = pd.read_csv(
    ROOT / "datasets/rca_labels_v1.csv"
)

positive_ids = set(
    labels.loc[
        labels["root_cause_count"] > 0,
        "trial_id"
    ]
)

test = test[
    test["trial_id"].isin(positive_ids)
].reset_index(drop=True)

# Select one fault-positive record
sample = test.iloc[0]

# Initialize predictor to obtain feature schema
predictor = RootCausePredictor()

# Prepare telemetry
telemetry = {}

for column in predictor.feature_columns:
    value = sample[column]
    telemetry[column] = (
        float(value) if pd.notna(value) else None
    )

# Call RCA API
response = requests.post(
    "http://127.0.0.1:8004/predict",
    json={"telemetry": telemetry},
    timeout=30
)

print("HTTP status:", response.status_code)
print("Trial ID:", sample["trial_id"])

response.raise_for_status()

# THIS IS WHERE result IS CREATED
result = response.json()

print("\nAPI response:")
print(json.dumps(result, indent=2))

# Compare against actual injected causes
actual_labels = labels[
    labels["trial_id"] == sample["trial_id"]
].iloc[0]

actual_causes = [
    cause for cause in predictor.causes
    if actual_labels[cause] == 1
]

predicted_causes = result["detected_causes"]

print("\nActual injected root causes:")
for cause in actual_causes:
    print(cause)

print("\nPredicted root causes:")
for cause in predicted_causes:
    print(cause)

print("\nGround-truth comparison:")
print("Exact match:", set(actual_causes) == set(predicted_causes))
