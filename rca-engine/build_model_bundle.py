
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]

CAMPAIGN = ROOT / "datasets/full_campaign_20261217_01"

EXPERIMENT = ROOT / "experiments/six_cause_stratified_v1"

OUTPUT = ROOT / "rca-engine/artifacts"
OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

CAUSES = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]


def main():

    # 1. Load features, labels and campaign metadata
    features = pd.read_csv(
        ROOT / "datasets/rca_features_v1.csv"
    )

    labels = pd.read_csv(
        ROOT / "datasets/rca_labels_v1.csv"
    )

    trials = pd.read_csv(
        CAMPAIGN / "valid_trials.csv",
        usecols=["trial_id", "run_id", "scenario_id"],
    )

    with open(CAMPAIGN / "manifest.json") as f:
        manifest = json.load(f)

    uuid_to_run = {
        run_uuid: run_number
        for run_number, run_uuid in manifest["run_ids"].items()
    }

    trials["run_number"] = trials["run_id"].map(uuid_to_run)

    trials["campaign_split"] = trials["run_number"].map(
        manifest["run_splits"]
    )

    if trials["campaign_split"].isna().any():
        raise ValueError("Campaign split mapping failed.")

    data = features.merge(
        labels[["trial_id"] + CAUSES],
        on="trial_id",
        validate="one_to_one",
    )

    data = data.merge(
        trials[["trial_id", "campaign_split"]],
        on="trial_id",
        validate="one_to_one",
    )

    if not (data["split"] == data["campaign_split"]).all():
        raise ValueError("Feature split mismatch.")

    train = data[data["campaign_split"] == "train"].copy()

    if len(train) != 300:
        raise ValueError(f"Expected 300 training trials, got {len(train)}")

    # 2. Reproduce operational feature selection
    excluded = {
        "trial_id",
        "split",
        "campaign_split",
    }

    feature_columns = [
        c for c in features.columns
        if c not in excluded
        and not c.startswith("quality_")
        and not c.startswith("available_quality_")
    ]

    train[feature_columns] = train[feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    # 3. Load thresholds selected using training-only OOF predictions
    with open(EXPERIMENT / "final_test_metrics.json") as f:
        calibration = json.load(f)

    thresholds = calibration["selected_thresholds"]

    if set(thresholds) != set(CAUSES):
        raise ValueError("Six calibrated thresholds are required.")

    # 4. Train six final classifiers on the original 300 training trials
    models = {}

    for cause in CAUSES:

        print(f"\nTraining final classifier: {cause}")

        y = train[cause].astype(int)

        if y.nunique() != 2:
            raise ValueError(f"Both classes are required for {cause}")

        imputer = SimpleImputer(strategy="median")

        X_train = imputer.fit_transform(train[feature_columns])

        model = RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        model.fit(X_train, y)

        models[cause] = {
            "model": model,
            "imputer": imputer,
            "threshold": float(thresholds[cause]),
        }

        print("  Threshold:", thresholds[cause])
        print("  Training positives:", int(y.sum()))
        print("  Classifier trained.")

    # 5. Create reusable model bundle
    bundle = {
        "model_name": "MicroserviceRCA_SixCause_RF",
        "model_version": "1.0",
        "random_state": RANDOM_STATE,
        "feature_columns": feature_columns,
        "causes": CAUSES,
        "models": models,
    }

    model_path = OUTPUT / "six_cause_model_bundle.joblib"

    joblib.dump(bundle, model_path)

    # 6. Save human-readable metadata
    metadata = {
        "model_name": bundle["model_name"],
        "model_version": bundle["model_version"],
        "training_trials": len(train),
        "predictor_count": len(feature_columns),
        "root_cause_count": len(CAUSES),
        "training_method": "RandomForestClassifier",
        "calibration_method": "Stratified 5-fold OOF",
        "thresholds": thresholds,
        "artifact": model_path.name,
        "evaluation_note": (
            "Thresholds selected using training-only OOF predictions. "
            "Original test set results are experimental results, "
            "not unseen-scenario validation."
        ),
    }

    with open(OUTPUT / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 60)
    print("MODEL BUNDLE CREATED")
    print("=" * 60)
    print("Model:", model_path)
    print("Metadata:", OUTPUT / "model_metadata.json")
    print("Models saved:", len(models))
    print("Features:", len(feature_columns))


if __name__ == "__main__":
    main()
