import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "datasets/model_v2"
OUTPUT_DIR = ROOT / "experiments/six_cause_v2"
ARTIFACT_DIR = ROOT / "rca-engine/artifacts/model_v2"

CAUSES = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]

RANDOM_STATE = 42
N_SPLITS = 5

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=False)


def fit_probability(train, validation, cause, feature_columns):
    y_train = train[cause].astype(int)

    if y_train.nunique() < 2:
        raise ValueError(f"{cause}: training fold has one class.")

    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(train[feature_columns])
    X_validation = imputer.transform(validation[feature_columns])

    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    positive_index = list(model.classes_).index(1)

    return model.predict_proba(X_validation)[:, positive_index]


def calibrate_cause(train, cause, feature_columns):
    y = train[cause].astype(int).to_numpy()

    if min(np.bincount(y)) < N_SPLITS:
        raise ValueError(f"{cause}: insufficient samples for calibration.")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof = np.zeros(len(train))

    for fold, (train_idx, validation_idx) in enumerate(
        cv.split(train, y), start=1
    ):
        oof[validation_idx] = fit_probability(
            train.iloc[train_idx],
            train.iloc[validation_idx],
            cause,
            feature_columns,
        )

        print(
            f"  Fold {fold}: train={len(train_idx)}, "
            f"validation={len(validation_idx)}"
        )

    search = []

    for threshold in np.arange(0.05, 0.951, 0.01):
        predictions = (oof >= threshold).astype(int)

        search.append({
            "threshold": round(float(threshold), 2),
            "f1": float(f1_score(y, predictions, zero_division=0)),
        })

    best = max(search, key=lambda x: (x["f1"], x["threshold"]))

    return oof, best, search


def main():
    features = pd.read_csv(DATA_DIR / "features_train.csv")
    labels = pd.read_csv(DATA_DIR / "labels_train.csv")

    if len(features) != 309 or len(labels) != 309:
        raise ValueError("Expected 309 training records.")

    if not features.trial_id.equals(labels.trial_id):
        raise ValueError("Feature/label ID alignment failed.")

    feature_columns = [
        c for c in features.columns if c != "trial_id"
    ]

    if len(feature_columns) != 174:
        raise ValueError("Expected exactly 174 predictors.")

    train = features.merge(
        labels,
        on="trial_id",
        validate="one_to_one",
    )

    train[feature_columns] = train[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    selected_thresholds = {}
    all_oof = []
    all_search = []

    for cause in CAUSES:
        print(f"\nCalibrating {cause}")

        probabilities, best, search = calibrate_cause(
            train, cause, feature_columns
        )

        selected_thresholds[cause] = best["threshold"]

        print("  Positive examples:", int(train[cause].sum()))
        print("  Selected threshold:", best["threshold"])
        print("  OOF F1:", round(best["f1"], 4))

        for trial_id, actual, probability in zip(
            train.trial_id, train[cause], probabilities
        ):
            all_oof.append({
                "trial_id": trial_id,
                "cause": cause,
                "actual": int(actual),
                "probability": float(probability),
            })

        for row in search:
            all_search.append({"cause": cause, **row})

    pd.DataFrame(all_oof).to_csv(
        OUTPUT_DIR / "inner_oof_predictions.csv", index=False
    )

    pd.DataFrame(all_search).to_csv(
        OUTPUT_DIR / "threshold_search.csv", index=False
    )

    models = {}

    for cause in CAUSES:
        print(f"\nTraining final model: {cause}")

        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(train[feature_columns])

        model = RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        model.fit(X_train, train[cause].astype(int))

        models[cause] = {
            "model": model,
            "imputer": imputer,
            "threshold": selected_thresholds[cause],
        }

    bundle = {
        "model_name": "MicroserviceRCA_SixCause_RF_V2",
        "feature_columns": feature_columns,
        "causes": CAUSES,
        "models": models,
        "training_trials": 309,
        "extension_training_trials": 9,
        "thresholds": selected_thresholds,
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
    }

    joblib.dump(
        bundle,
        ARTIFACT_DIR / "six_cause_model_bundle_v2.joblib",
    )

    metadata = {
        "model": bundle["model_name"],
        "training_trials": 309,
        "features": 174,
        "thresholds": selected_thresholds,
        "test_data_used_for_training": False,
        "v1_artifacts_modified": False,
    }

    (ARTIFACT_DIR / "model_metadata_v2.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print("\nV2 TRAINING COMPLETED")
    print("Training records:", len(train))
    print("Features:", len(feature_columns))
    print("Thresholds:", selected_thresholds)
    print("Model:", ARTIFACT_DIR / "six_cause_model_bundle_v2.joblib")


if __name__ == "__main__":
    main()
