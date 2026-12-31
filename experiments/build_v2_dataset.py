import json
from pathlib import Path

import joblib
import pandas as pd

from importlib.machinery import SourceFileLoader

ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_FEATURES = ROOT / "datasets/rca_features_v1.csv"
ORIGINAL_LABELS = ROOT / "datasets/rca_labels_v1.csv"

EXTENSION_FILE = (
    ROOT / "datasets/extension_train_20261220_01/checkpoint.jsonl"
)

OUTPUT_DIR = ROOT / "datasets/model_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

BUNDLE_PATH = ROOT / "rca-engine/artifacts/six_cause_model_bundle.joblib"

CAUSES = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]

builder = SourceFileLoader(
    "live_feature_builder",
    str(ROOT / "rca-engine/live_feature_builder.py")
).load_module()

bundle = joblib.load(BUNDLE_PATH)
feature_columns = bundle["feature_columns"]

original_features = pd.read_csv(ORIGINAL_FEATURES)
original_labels = pd.read_csv(ORIGINAL_LABELS)

original_train = original_features[
    original_features["split"] == "train"
].copy()

original_train = original_train[["trial_id"] + feature_columns]

original_train_labels = original_labels[
    original_labels["trial_id"].isin(original_train["trial_id"])
].copy()

if len(original_train) != 300:
    raise ValueError("Original training count is not 300.")

if len(original_train_labels) != 300:
    raise ValueError("Original training label count is not 300.")

extension_records = [
    json.loads(line)
    for line in EXTENSION_FILE.read_text().splitlines()
    if line.strip()
]

extension_records = [
    r for r in extension_records if r.get("is_valid") is True
]

if len(extension_records) != 9:
    raise ValueError(
        f"Expected 9 valid extension records, got {len(extension_records)}"
    )

extension_feature_rows = []
extension_label_rows = []

for record in extension_records:
    feature_row = builder.build_feature_row(
        record["telemetry"],
        record["request_outcomes"],
        feature_columns,
    )

    if list(feature_row.columns) != feature_columns:
        raise ValueError("Extension feature order mismatch.")

    extension_feature_rows.append({
        "trial_id": record["trial_id"],
        **feature_row.iloc[0].to_dict(),
    })

    labels = {cause: 0 for cause in CAUSES}

    for injected in record["injected_causes"]:
        cause = (
            f"cause_{injected['service']}_{injected['fault_type']}"
        )

        if cause not in labels:
            raise ValueError(f"Unknown cause: {cause}")

        labels[cause] = 1

    extension_label_rows.append({
        "trial_id": record["trial_id"],
        **labels,
    })

extension_features = pd.DataFrame(extension_feature_rows)
extension_labels = pd.DataFrame(extension_label_rows)

v2_features = pd.concat(
    [original_train, extension_features],
    ignore_index=True,
)

v2_labels = pd.concat(
    [
        original_train_labels[["trial_id"] + CAUSES],
        extension_labels,
    ],
    ignore_index=True,
)

if len(v2_features) != 309 or len(v2_labels) != 309:
    raise ValueError("V2 dataset must contain exactly 309 records.")

if v2_features["trial_id"].duplicated().any():
    raise ValueError("Duplicate V2 feature trial IDs.")

if v2_labels["trial_id"].duplicated().any():
    raise ValueError("Duplicate V2 label trial IDs.")

if list(v2_features.columns) != ["trial_id"] + feature_columns:
    raise ValueError("V2 feature schema mismatch.")

if set(v2_features["trial_id"]) != set(v2_labels["trial_id"]):
    raise ValueError("Feature/label trial IDs do not match.")

v2_features.to_csv(
    OUTPUT_DIR / "features_train.csv",
    index=False,
)

v2_labels.to_csv(
    OUTPUT_DIR / "labels_train.csv",
    index=False,
)

summary = {
    "dataset": "Model V2 training dataset",
    "original_training_trials": 300,
    "extension_training_trials": 9,
    "total_training_trials": 309,
    "feature_count": len(feature_columns),
    "causes": CAUSES,
    "positive_counts": {
        cause: int(v2_labels[cause].sum())
        for cause in CAUSES
    },
    "test_data_used": False,
    "v1_files_modified": False,
}

(OUTPUT_DIR / "dataset_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("V2 DATASET CREATED")
print("Training records:", len(v2_features))
print("Predictors:", len(feature_columns))
print("Feature/label alignment: verified")
print("Test data used: False")
print("\nPositive counts:")

for cause, count in summary["positive_counts"].items():
    print(cause, count)

print("\nOutput:", OUTPUT_DIR)
