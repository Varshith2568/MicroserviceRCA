
import json
import warnings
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

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "datasets/full_campaign_20261217_01"
OUTPUT = ROOT / "experiments/six_cause_nested_v1"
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
        raise ValueError("Missing campaign split in manifest mapping.")

    data = features.merge(
        labels[["trial_id"] + CAUSES],
        on="trial_id",
        validate="one_to_one",
    )

    data = data.merge(
        metadata,
        on="trial_id",
        validate="one_to_one",
    )

    if not (data["split"] == data["campaign_split"]).all():
        raise ValueError("Feature split does not match campaign manifest.")

    train = data[data["campaign_split"] == "train"].copy()
    test = data[data["campaign_split"] == "test"].copy()

    if len(train) != 300 or len(test) != 100:
        raise ValueError(
            f"Unexpected split: train={len(train)}, test={len(test)}"
        )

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

    X = data[feature_columns].apply(pd.to_numeric, errors="coerce")

    data[feature_columns] = X

    return data, train, test, feature_columns


def fit_predict_probability(train, validation, cause, feature_columns):
    X_train = train[feature_columns]
    X_validation = validation[feature_columns]

    y_train = train[cause].astype(int)

    # Handle a fold where only one class exists.
    if y_train.nunique() == 1:
        return np.full(len(validation), float(y_train.iloc[0]))

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train)
    X_validation = imputer.transform(X_validation)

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


def select_threshold(actual, probabilities):
    results = []

    for threshold in np.arange(0.05, 0.951, 0.01):
        predictions = (probabilities >= threshold).astype(int)

        score = f1_score(
            actual,
            predictions,
            zero_division=0,
        )

        results.append({
            "threshold": round(float(threshold), 2),
            "f1": float(score),
        })

    best = max(
        results,
        key=lambda row: (row["f1"], row["threshold"]),
    )

    return best, results


def main():
    data, train_data, test_data, feature_columns = load_data()

    print("Training trials:", len(train_data))
    print("Untouched test trials:", len(test_data))
    print("Operational predictors:", len(feature_columns))
    print("Root-cause labels:", len(CAUSES))

    scenarios = sorted(train_data["scenario_id"].unique())
    print("Inner validation scenarios:", len(scenarios))

    all_thresholds = []
    all_oof = []
    selected_thresholds = {}

    # --------------------------------------------------
    # 1. Scenario-held-out OOF and threshold calibration
    #    Uses ONLY the original 300 training trials.
    # --------------------------------------------------

    for cause in CAUSES:
        print(f"\nCalibrating: {cause}")

        probabilities = []
        actuals = []
        trial_ids = []

        for scenario in scenarios:
            inner_train = train_data[
                train_data["scenario_id"] != scenario
            ]

            inner_validation = train_data[
                train_data["scenario_id"] == scenario
            ]

            p = fit_predict_probability(
                inner_train,
                inner_validation,
                cause,
                feature_columns,
            )

            probabilities.extend(p.tolist())
            actuals.extend(
                inner_validation[cause].astype(int).tolist()
            )
            trial_ids.extend(inner_validation["trial_id"].tolist())

        y_inner = np.asarray(actuals, dtype=int)
        p_inner = np.asarray(probabilities, dtype=float)

        if len(y_inner) != len(train_data):
            raise ValueError(
                f"OOF coverage incomplete for {cause}"
            )

        best, search_results = select_threshold(y_inner, p_inner)

        selected_thresholds[cause] = best["threshold"]

        print("  OOF positives:", int(y_inner.sum()))
        print("  Selected threshold:", best["threshold"])
        print("  Inner OOF F1:", round(best["f1"], 4))

        for row in search_results:
            all_thresholds.append({
                "cause": cause,
                **row,
            })

        for trial_id, actual, probability in zip(
            trial_ids, y_inner, p_inner
        ):
            all_oof.append({
                "trial_id": trial_id,
                "cause": cause,
                "actual": int(actual),
                "probability": float(probability),
            })

    pd.DataFrame(all_thresholds).to_csv(
        OUTPUT / "inner_threshold_search.csv",
        index=False,
    )

    pd.DataFrame(all_oof).to_csv(
        OUTPUT / "inner_oof_predictions.csv",
        index=False,
    )

    # --------------------------------------------------
    # 2. Fit each final cause model on all 300 trials
    # --------------------------------------------------

    final_probabilities = []

    for cause in CAUSES:
        p = fit_predict_probability(
            train_data,
            test_data,
            cause,
            feature_columns,
        )
        final_probabilities.append(p)

    probability_matrix = np.column_stack(final_probabilities)

    threshold_vector = np.array([
        selected_thresholds[cause] for cause in CAUSES
    ])

    # --------------------------------------------------
    # 3. Evaluate once on untouched 100 test trials
    # --------------------------------------------------

    y_test = test_data[CAUSES].astype(int).to_numpy()

    y_pred = (
        probability_matrix >= threshold_vector
    ).astype(int)

    per_cause = {}

    for index, cause in enumerate(CAUSES):
        actual = y_test[:, index]
        predicted = y_pred[:, index]

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1],
        ).ravel()

        per_cause[cause] = {
            "threshold": float(threshold_vector[index]),
            "actual_positives": int(actual.sum()),
            "predicted_positives": int(predicted.sum()),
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
            "specificity": float(tn / (tn + fp))
            if tn + fp else None,
        }

    results = {
        "experiment": "six_cause_training_only_nested_threshold",
        "training_trials": len(train_data),
        "test_trials": len(test_data),
        "predictor_count": len(feature_columns),
        "labels": CAUSES,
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

    predictions = test_data[
        ["trial_id", "scenario_id", "run_id"]
    ].copy()

    for index, cause in enumerate(CAUSES):
        predictions[f"actual_{cause}"] = y_test[:, index]
        predictions[f"probability_{cause}"] = probability_matrix[:, index]
        predictions[f"predicted_{cause}"] = y_pred[:, index]

    predictions.to_csv(
        OUTPUT / "final_test_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("FINAL SIX-CAUSE TEST RESULTS")
    print("=" * 65)

    for key, value in results.items():
        if key != "per_cause":
            print(f"{key}: {value}")

    print("\nPER-CAUSE RESULTS")

    for cause, metrics in per_cause.items():
        print(
            f"{cause}: "
            f"threshold={metrics['threshold']:.2f}, "
            f"precision={metrics['precision']:.3f}, "
            f"recall={metrics['recall']:.3f}, "
            f"F1={metrics['f1']:.3f}, "
            f"TP={metrics['TP']}, FP={metrics['FP']}, "
            f"FN={metrics['FN']}, TN={metrics['TN']}"
        )

    print("\nSaved results to:", OUTPUT)


if __name__ == "__main__":
    main()
