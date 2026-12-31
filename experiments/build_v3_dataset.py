import json
from pathlib import Path
from importlib.machinery import SourceFileLoader

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

V2_DIR = ROOT / "datasets/model_v2"
CAMPAIGN_DIR = ROOT / "datasets/combined_fault_training_20261222_01"
OUTPUT_DIR = ROOT / "datasets/model_v3"

CAUSES = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]

EXPECTED_NEW_CAUSES = {
    "cause_inventory_latency",
    "cause_payment_error",
}

def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT_DIR}")

    manifest = json.loads((CAMPAIGN_DIR / "manifest.json").read_text())
    if manifest.get("complete") is not True:
        raise ValueError("Campaign manifest is not marked complete.")
    if manifest.get("valid_trials") != 15:
        raise ValueError("Campaign manifest does not report 15 valid trials.")

    v2_features = pd.read_csv(V2_DIR / "features_train.csv")
    v2_labels = pd.read_csv(V2_DIR / "labels_train.csv")

    if len(v2_features) != 309 or len(v2_labels) != 309:
        raise ValueError("V2 must contain exactly 309 feature and label rows.")
    if not v2_features["trial_id"].equals(v2_labels["trial_id"]):
        raise ValueError("V2 feature/label trial ID alignment failed.")

    feature_columns = [c for c in v2_features.columns if c != "trial_id"]
    if len(feature_columns) != 174:
        raise ValueError("Expected exactly 174 V2 predictors.")
    if list(v2_labels.columns) != ["trial_id"] + CAUSES:
        raise ValueError("V2 label schema does not match expected causes.")

    checkpoint = CAMPAIGN_DIR / "checkpoint.jsonl"
    records = [
        json.loads(line)
        for line in checkpoint.read_text().splitlines()
        if line.strip()
    ]
    records = [r for r in records if r.get("is_valid") is True]

    if len(records) != 15:
        raise ValueError(f"Expected 15 valid campaign records, got {len(records)}.")

    new_ids = [r["trial_id"] for r in records]
    if len(set(new_ids)) != 15:
        raise ValueError("Duplicate trial IDs in campaign.")

    old_ids = set(v2_features["trial_id"])
    if old_ids.intersection(new_ids):
        raise ValueError("Campaign trial IDs overlap with V2.")

    builder = SourceFileLoader(
        "live_feature_builder",
        str(ROOT / "rca-engine/live_feature_builder.py"),
    ).load_module()

    feature_rows = []
    label_rows = []
    reset_verified_values = []

    for record in records:
        injected = {
            f"cause_{item['service']}_{item['fault_type']}"
            for item in record["injected_causes"]
        }

        if injected != EXPECTED_NEW_CAUSES:
            raise ValueError(
                f"Unexpected injected causes in {record['trial_id']}: {injected}"
            )

        if record.get("telemetry_quality", {}).get("complete") is not True:
            raise ValueError(
                f"Incomplete telemetry in {record['trial_id']}"
            )

        feature_row = builder.build_feature_row(
            record["telemetry"],
            record["request_outcomes"],
            feature_columns,
        )

        if list(feature_row.columns) != feature_columns:
            raise ValueError(
                f"Feature schema mismatch in {record['trial_id']}"
            )

        values = feature_row.iloc[0].to_dict()
        for column, value in values.items():
            values[column] = pd.to_numeric(
                pd.Series([value]), errors="coerce"
            ).iloc[0]

        if pd.Series(values).isna().any():
            raise ValueError(
                f"Missing or non-numeric feature in {record['trial_id']}"
            )

        feature_rows.append({
            "trial_id": record["trial_id"],
            **values,
        })

        labels = {cause: 0 for cause in CAUSES}
        for cause in injected:
            labels[cause] = 1

        label_rows.append({
            "trial_id": record["trial_id"],
            **labels,
        })

        reset_verified_values.append(record.get("reset_verified"))

    new_features = pd.DataFrame(feature_rows)
    new_labels = pd.DataFrame(label_rows)

    features_v3 = pd.concat(
        [v2_features, new_features],
        ignore_index=True,
    )
    labels_v3 = pd.concat(
        [v2_labels, new_labels],
        ignore_index=True,
    )

    if len(features_v3) != 324 or len(labels_v3) != 324:
        raise ValueError("V3 must contain exactly 324 records.")

    if not features_v3["trial_id"].is_unique:
        raise ValueError("V3 feature trial IDs are not unique.")
    if not labels_v3["trial_id"].is_unique:
        raise ValueError("V3 label trial IDs are not unique.")
    if not features_v3["trial_id"].equals(labels_v3["trial_id"]):
        raise ValueError("V3 feature/label alignment failed.")
    if list(features_v3.columns) != ["trial_id"] + feature_columns:
        raise ValueError("V3 feature schema mismatch.")
    if list(labels_v3.columns) != ["trial_id"] + CAUSES:
        raise ValueError("V3 label schema mismatch.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    features_v3.to_csv(OUTPUT_DIR / "features_train.csv", index=False)
    labels_v3.to_csv(OUTPUT_DIR / "labels_train.csv", index=False)

    summary = {
        "dataset": "MicroserviceRCA V3 candidate training dataset",
        "original_v2_training_trials": 309,
        "combined_fault_campaign_trials": 15,
        "total_training_trials": 324,
        "feature_count": len(feature_columns),
        "causes": CAUSES,
        "positive_counts": {
            cause: int(labels_v3[cause].sum())
            for cause in CAUSES
        },
        "new_campaign_id": manifest.get("campaign_id"),
        "new_campaign_scenario_counts": {
            str(k): int(v)
            for k, v in manifest.get("scenario_counts", {}).items()
        },
        "new_campaign_reset_verified_count": sum(
            value is True for value in reset_verified_values
        ),
        "new_campaign_reset_unverified_count": sum(
            value is None for value in reset_verified_values
        ),
        "test_data_used": False,
        "v1_files_modified": False,
        "v2_files_modified": False,
        "status": "candidate_dataset_not_yet_trained",
    }

    (OUTPUT_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("V3 DATASET CREATED")
    print("Training records:", len(features_v3))
    print("Predictors:", len(feature_columns))
    print("Feature/label alignment: verified")
    print("Test data used: False")
    print("V2 files modified: False")
    print("Reset verified:", summary["new_campaign_reset_verified_count"])
    print("Reset unverified:", summary["new_campaign_reset_unverified_count"])
    print("Positive counts:")
    for cause, count in summary["positive_counts"].items():
        print(f"  {cause}: {count}")
    print("Output:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
