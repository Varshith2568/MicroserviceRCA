import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "datasets/model_v3"
OUTPUT_DIR = ROOT / "experiments/six_cause_v3"
ARTIFACT_DIR = ROOT / "rca-engine/artifacts/model_v3"

CAUSES = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]

CHECKPOINTS = [
    ROOT / "datasets/full_campaign_20261217_01/checkpoint.jsonl",
    ROOT / "datasets/extension_train_20261220_01/checkpoint.jsonl",
    ROOT / "datasets/combined_fault_training_20261222_01/checkpoint.jsonl",
]

V2_BUNDLE_PATH = (
    ROOT / "rca-engine/artifacts/model_v2/six_cause_model_bundle_v2.joblib"
)

RANDOM_STATE = 42
MAX_FOLDS = 5
N_ESTIMATORS = 400
MIN_SAMPLES_LEAF = 2

def load_scenario_mapping():
    mapping = {}

    for path in CHECKPOINTS:
        if not path.exists():
            raise FileNotFoundError(path)

        for line in path.read_text().splitlines():
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("is_valid") is not True:
                continue

            trial_id = record["trial_id"]
            scenario_id = record["scenario_id"]

            if trial_id in mapping and mapping[trial_id] != scenario_id:
                raise ValueError(
                    f"Conflicting scenario mapping for {trial_id}"
                )

            mapping[trial_id] = scenario_id

    return mapping


def fit_probability(train_idx, validation_idx, X, y):
    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X.iloc[train_idx])
    X_validation = imputer.transform(X.iloc[validation_idx])

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train, y.iloc[train_idx])

    positive_index = list(model.classes_).index(1)

    return model.predict_proba(X_validation)[:, positive_index]


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT_DIR}")

    if ARTIFACT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {ARTIFACT_DIR}")

    features = pd.read_csv(DATA_DIR / "features_train.csv")
    labels = pd.read_csv(DATA_DIR / "labels_train.csv")

    if len(features) != 324 or len(labels) != 324:
        raise ValueError("Expected exactly 324 V3 records.")

    if not features["trial_id"].equals(labels["trial_id"]):
        raise ValueError("Feature/label alignment failed.")

    if not features["trial_id"].is_unique:
        raise ValueError("Duplicate feature trial IDs.")

    if not labels["trial_id"].is_unique:
        raise ValueError("Duplicate label trial IDs.")

    feature_columns = [
        column for column in features.columns
        if column != "trial_id"
    ]

    if len(feature_columns) != 174:
        raise ValueError("Expected 174 predictors.")

    if list(labels.columns) != ["trial_id"] + CAUSES:
        raise ValueError("Unexpected label schema.")

    X = features[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    y_all = labels[CAUSES].astype(int)

    scenario_mapping = load_scenario_mapping()
    groups = features["trial_id"].map(scenario_mapping)

    if groups.isna().any():
        missing = features.loc[groups.isna(), "trial_id"].tolist()
        raise ValueError(
            f"Missing scenario mappings for {len(missing)} trials: {missing[:5]}"
        )

    if groups.nunique() != 30:
        raise ValueError(
            f"Expected 30 scenario groups, found {groups.nunique()}."
        )

    v2_bundle = joblib.load(V2_BUNDLE_PATH)
    v2_thresholds = v2_bundle["thresholds"]

    selected_thresholds = {}
    calibration_metadata = {}
    all_oof = []
    all_search = []
    all_fold_assignments = []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=False)

    for cause in CAUSES:
        print(f"\nCalibrating {cause}")

        y = y_all[cause]
        positive_groups = groups[y == 1].nunique()

        if positive_groups < 2:
            threshold = float(v2_thresholds[cause])
            selected_thresholds[cause] = threshold

            calibration_metadata[cause] = {
                "method": "inherited_v2_threshold",
                "threshold": threshold,
                "positive_trials": int(y.sum()),
                "positive_scenario_groups": int(positive_groups),
                "reason": (
                    "Grouped calibration impossible: all positive "
                    "trials belong to one scenario."
                ),
            }

            print("  Positive scenario groups:", positive_groups)
            print("  Retaining V2 threshold:", threshold)
            continue

        n_splits = min(MAX_FOLDS, positive_groups)

        cv = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        oof = np.full(len(y), np.nan)
        fold_count = np.zeros(len(y), dtype=int)

        for fold, (train_idx, validation_idx) in enumerate(
            cv.split(X, y, groups), start=1
        ):
            train_y = y.iloc[train_idx]
            validation_y = y.iloc[validation_idx]

            if train_y.nunique() != 2 or validation_y.nunique() != 2:
                raise ValueError(
                    f"{cause}: fold {fold} does not contain both classes."
                )

            overlap = (
                set(groups.iloc[train_idx])
                & set(groups.iloc[validation_idx])
            )

            if overlap:
                raise ValueError(
                    f"{cause}: scenario leakage in fold {fold}: {overlap}"
                )

            probabilities = fit_probability(
                train_idx, validation_idx, X, y
            )

            oof[validation_idx] = probabilities
            fold_count[validation_idx] += 1

            print(
                f"  Fold {fold}: train={len(train_idx)}, "
                f"validation={len(validation_idx)}, "
                f"train positives={int(train_y.sum())}, "
                f"validation positives={int(validation_y.sum())}"
            )

            for idx in validation_idx:
                all_fold_assignments.append({
                    "trial_id": features.iloc[idx]["trial_id"],
                    "cause": cause,
                    "fold": fold,
                    "scenario_id": groups.iloc[idx],
                })

        if not np.all(fold_count == 1):
            raise ValueError(
                f"{cause}: every record must receive exactly one OOF prediction."
            )

        if np.isnan(oof).any():
            raise ValueError(f"{cause}: missing OOF predictions.")

        search = []

        for threshold in np.arange(0.05, 0.951, 0.01):
            predictions = (oof >= threshold).astype(int)

            search.append({
                "threshold": round(float(threshold), 2),
                "f1": float(
                    f1_score(y, predictions, zero_division=0)
                ),
            })

        best = max(
            search,
            key=lambda item: (item["f1"], item["threshold"])
        )

        selected_thresholds[cause] = best["threshold"]

        calibration_metadata[cause] = {
            "method": "stratified_group_k_fold",
            "folds": n_splits,
            "threshold": best["threshold"],
            "grouped_oof_f1": best["f1"],
            "positive_trials": int(y.sum()),
            "positive_scenario_groups": int(positive_groups),
        }

        print("  Selected threshold:", best["threshold"])
        print("  Grouped OOF F1:", round(best["f1"], 4))

        for trial_id, actual, probability in zip(
            features["trial_id"], y, oof
        ):
            all_oof.append({
                "trial_id": trial_id,
                "cause": cause,
                "actual": int(actual),
                "probability": float(probability),
            })

        for row in search:
            all_search.append({
                "cause": cause,
                **row,
            })

    pd.DataFrame(all_oof).to_csv(
        OUTPUT_DIR / "grouped_oof_predictions.csv",
        index=False,
    )

    pd.DataFrame(all_search).to_csv(
        OUTPUT_DIR / "threshold_search.csv",
        index=False,
    )

    pd.DataFrame(all_fold_assignments).to_csv(
        OUTPUT_DIR / "fold_assignments.csv",
        index=False,
    )

    models = {}

    for cause in CAUSES:
        print(f"\nTraining final model: {cause}")

        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X)

        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        model.fit(X_train, y_all[cause])

        models[cause] = {
            "model": model,
            "imputer": imputer,
            "threshold": selected_thresholds[cause],
        }

    bundle = {
        "model_name": "MicroserviceRCA_SixCause_RF_V3",
        "feature_columns": feature_columns,
        "causes": CAUSES,
        "models": models,
        "training_trials": 324,
        "scenario_groups": int(groups.nunique()),
        "thresholds": selected_thresholds,
        "calibration_metadata": calibration_metadata,
        "random_state": RANDOM_STATE,
        "n_estimators": N_ESTIMATORS,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "validation_method": "cause_specific_stratified_group_k_fold",
        "test_data_used_for_training_or_calibration": False,
    }

    joblib.dump(
        bundle,
        ARTIFACT_DIR / "six_cause_model_bundle_v3.joblib",
    )

    metadata = {
        "model": bundle["model_name"],
        "training_trials": 324,
        "features": 174,
        "scenario_groups": int(groups.nunique()),
        "thresholds": selected_thresholds,
        "calibration": calibration_metadata,
        "test_data_used_for_training_or_calibration": False,
        "v1_artifacts_modified": False,
        "v2_artifacts_modified": False,
        "inventory_error_limitation": (
            "Only one positive scenario group; V2 threshold retained."
        ),
        "reset_verification_limitation": (
            "The 15 COMB campaign records have reset_verified=None."
        ),
        "generalization_warning": (
            "Grouped OOF metrics are internal validation estimates, "
            "not independent external test performance."
        ),
    }

    (ARTIFACT_DIR / "model_metadata_v3.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print("\nV3 TRAINING COMPLETED")
    print("Training records:", len(features))
    print("Features:", len(feature_columns))
    print("Scenario groups:", groups.nunique())
    print("Thresholds:", selected_thresholds)
    print("Model:", ARTIFACT_DIR / "six_cause_model_bundle_v3.joblib")


if __name__ == "__main__":
    main()
