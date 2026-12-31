
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "datasets/full_campaign_20261217_01"
OUTPUT = ROOT / "experiments/six_cause_stratified_v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

CAUSES = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]


def load_data():
    features = pd.read_csv(ROOT / "datasets/rca_features_v1.csv")
    labels = pd.read_csv(ROOT / "datasets/rca_labels_v1.csv")

    metadata = pd.read_csv(
        CAMPAIGN / "valid_trials.csv",
        usecols=["trial_id", "run_id", "scenario_id"],
    )

    with open(CAMPAIGN / "manifest.json") as f:
        manifest = json.load(f)

    uuid_to_run = {
        run_uuid: run_number
        for run_number, run_uuid in manifest["run_ids"].items()
    }

    metadata["run_number"] = metadata["run_id"].map(uuid_to_run)
    metadata["campaign_split"] = metadata["run_number"].map(
        manifest["run_splits"]
    )

    if metadata["campaign_split"].isna().any():
        raise ValueError("Missing run split in campaign manifest.")

    data = features.merge(
        labels[["trial_id"] + CAUSES],
        on="trial_id",
        validate="one_to_one",
    ).merge(
        metadata,
        on="trial_id",
        validate="one_to_one",
    )

    if not (data["split"] == data["campaign_split"]).all():
        raise ValueError("Split mismatch.")

    train = data[data["campaign_split"] == "train"].copy()
    test = data[data["campaign_split"] == "test"].copy()

    if len(train) != 300 or len(test) != 100:
        raise ValueError("Expected 300 training and 100 test trials.")

    excluded = {
        "trial_id", "split", "run_id", "run_number",
        "scenario_id", "campaign_split",
    }

    feature_columns = [
        c for c in features.columns
        if c not in excluded
        and not c.startswith("quality_")
        and not c.startswith("available_quality_")
    ]

    train[feature_columns] = train[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    test[feature_columns] = test[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    return train, test, feature_columns


def fit_probability(train, validation, cause, feature_columns):
    y_train = train[cause].astype(int)

    if y_train.nunique() == 1:
        return np.full(len(validation), float(y_train.iloc[0]))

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
        raise ValueError(
            f"{cause} does not have enough samples for {N_SPLITS} folds."
        )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_probabilities = np.zeros(len(train))

    for fold, (train_idx, validation_idx) in enumerate(
        cv.split(train, y), start=1
    ):
        fold_train = train.iloc[train_idx]
        fold_validation = train.iloc[validation_idx]

        oof_probabilities[validation_idx] = fit_probability(
            fold_train,
            fold_validation,
            cause,
            feature_columns,
        )

        print(
            f"  Fold {fold}: train={len(train_idx)}, "
            f"validation={len(validation_idx)}"
        )

    threshold_rows = []

    for threshold in np.arange(0.05, 0.951, 0.01):
        predictions = (
            oof_probabilities >= threshold
        ).astype(int)

        threshold_rows.append({
            "threshold": round(float(threshold), 2),
            "f1": float(
                f1_score(y, predictions, zero_division=0)
            ),
        })

    best = max(
        threshold_rows,
        key=lambda row: (row["f1"], row["threshold"]),
    )

    return oof_probabilities, best, threshold_rows


def main():
    train, test, feature_columns = load_data()

    print("Training trials:", len(train))
    print("Untouched test trials:", len(test))
    print("Predictors:", len(feature_columns))
    print("Calibration: independent stratified 5-fold per cause")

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

        for row in search:
            all_search.append({
                "cause": cause,
                **row,
            })

        for trial_id, actual, probability in zip(
            train["trial_id"], train[cause], probabilities
        ):
            all_oof.append({
                "trial_id": trial_id,
                "cause": cause,
                "actual": int(actual),
                "probability": float(probability),
            })

    pd.DataFrame(all_oof).to_csv(
        OUTPUT / "inner_oof_predictions.csv",
        index=False,
    )

    pd.DataFrame(all_search).to_csv(
        OUTPUT / "threshold_search.csv",
        index=False,
    )

    # Final models trained on all 300 training trials.
    probability_columns = []

    for cause in CAUSES:
        probability_columns.append(
            fit_probability(train, test, cause, feature_columns)
        )

    probabilities = np.column_stack(probability_columns)

    thresholds = np.array([
        selected_thresholds[cause] for cause in CAUSES
    ])

    y_test = test[CAUSES].astype(int).to_numpy()
    y_pred = (probabilities >= thresholds).astype(int)

    per_cause = {}

    for j, cause in enumerate(CAUSES):
        actual = y_test[:, j]
        predicted = y_pred[:, j]

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        per_cause[cause] = {
            "threshold": float(thresholds[j]),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "precision": float(
                precision_score(actual, predicted, zero_division=0)
            ),
            "recall": float(
                recall_score(actual, predicted, zero_division=0)
            ),
            "f1": float(
                f1_score(actual, predicted, zero_division=0)
            ),
        }

    results = {
        "experiment": "six_cause_stratified_five_fold_calibration",
        "training_trials": len(train),
        "test_trials": len(test),
        "predictor_count": len(feature_columns),
        "selected_thresholds": selected_thresholds,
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
        "exact_match": float(accuracy_score(y_test, y_pred)),
        "hamming_loss": float(hamming_loss(y_test, y_pred)),
        "per_cause": per_cause,
    }

    with open(OUTPUT / "final_test_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    predictions = test[
        ["trial_id", "scenario_id", "run_id"]
    ].copy()

    for j, cause in enumerate(CAUSES):
        predictions[f"actual_{cause}"] = y_test[:, j]
        predictions[f"probability_{cause}"] = probabilities[:, j]
        predictions[f"predicted_{cause}"] = y_pred[:, j]

    predictions.to_csv(
        OUTPUT / "final_test_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("STRATIFIED CALIBRATION — FINAL TEST RESULTS")
    print("=" * 60)

    for key, value in results.items():
        if key != "per_cause":
            print(f"{key}: {value}")

    print("\nPER-CAUSE RESULTS")

    for cause, metrics in per_cause.items():
        print(cause, metrics)

    print("\nSaved results to:", OUTPUT)


if __name__ == "__main__":
    main()
