import json
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    hamming_loss,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
OUTPUT = ROOT / "experiments" / "baseline_v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def main():
    # 1. Load datasets
    X_df = pd.read_csv(DATA / "rca_features_v1.csv")
    Y_df = pd.read_csv(DATA / "rca_labels_v1.csv")

    if not X_df["trial_id"].equals(Y_df["trial_id"]):
        raise ValueError("Feature and label IDs do not match")

    if not X_df["split"].equals(Y_df["split"]):
        raise ValueError("Train/test splits do not match")

    labels = sorted(
        c for c in Y_df.columns if c.startswith("cause_")
    )

    # 2. Separate metadata from predictors
    metadata = X_df[["trial_id", "split"]].copy()

    X_df = X_df.drop(columns=["trial_id", "split"])

    # Primary model excludes telemetry-quality metadata
    operational_cols = [
        c for c in X_df.columns
        if not c.startswith("quality_")
        and not c.startswith("available_quality_")
    ]

    X_operational = X_df[operational_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    # Ablation model includes quality metadata
    X_with_quality = X_df.apply(
        pd.to_numeric, errors="coerce"
    )

    Y = Y_df[labels].astype(int)

    train = metadata["split"].eq("train").to_numpy()
    test = metadata["split"].eq("test").to_numpy()

    y_train = Y.to_numpy()[train]
    y_test = Y.to_numpy()[test]

    print("Training records:", train.sum())
    print("Testing records:", test.sum())
    print("Predictor count:", len(operational_cols))
    print("Root-cause labels:", len(labels))

    # 3. Majority baseline: always predict no cause
    majority = np.zeros_like(y_test)

    majority_metrics = {
        "micro_f1": float(f1_score(
            y_test, majority, average="micro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_test, majority, average="macro", zero_division=0
        )),
        "exact_match": float(accuracy_score(y_test, majority)),
        "hamming_loss": float(hamming_loss(y_test, majority))
    }

    print("\n===== MAJORITY BASELINE =====")
    print(json.dumps(majority_metrics, indent=2))

    def train_variant(name, X):
        X_train = X.to_numpy()[train]
        X_test = X.to_numpy()[test]

        # Fit imputer only on training data
        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        model = MultiOutputClassifier(
            RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        probabilities = np.column_stack([
            estimator.predict_proba(X_test)[:, list(estimator.classes_).index(1)]
            for estimator in model.estimators_
        ])

        metrics = {
            "micro_precision": float(precision_score(
                y_test, predictions, average="micro", zero_division=0
            )),
            "micro_recall": float(recall_score(
                y_test, predictions, average="micro", zero_division=0
            )),
            "micro_f1": float(f1_score(
                y_test, predictions, average="micro", zero_division=0
            )),
            "macro_f1": float(f1_score(
                y_test, predictions, average="macro", zero_division=0
            )),
            "exact_match": float(accuracy_score(y_test, predictions)),
            "hamming_loss": float(hamming_loss(y_test, predictions)),
            "per_cause": classification_report(
                y_test,
                predictions,
                target_names=labels,
                output_dict=True,
                zero_division=0
            )
        }

        # Top-1 and Top-3 hit rates
        top1, top3 = [], []

        for actual, scores in zip(y_test, probabilities):
            actual_set = {
                labels[i] for i, v in enumerate(actual) if v == 1
            }
            ranking = np.argsort(scores)[::-1]

            if actual_set:
                top1.append(labels[ranking[0]] in actual_set)
                top3.append(
                    bool(actual_set.intersection(
                        labels[i] for i in ranking[:3]
                    ))
                )

        metrics["top1_hit_rate"] = float(np.mean(top1))
        metrics["top3_hit_rate"] = float(np.mean(top3))

        # Save metrics
        with (OUTPUT / f"{name}_metrics.json").open("w") as f:
            json.dump(metrics, f, indent=2)

        # Save test predictions
        prediction_rows = []

        for i in range(len(predictions)):
            row = {
                "trial_id": metadata.loc[test, "trial_id"].iloc[i]
            }

            for j, label in enumerate(labels):
                row[f"actual_{label}"] = int(y_test[i, j])
                row[f"predicted_{label}"] = int(predictions[i, j])
                row[f"probability_{label}"] = float(probabilities[i, j])

            prediction_rows.append(row)

        with (OUTPUT / f"{name}_predictions.csv").open(
            "w", newline=""
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=prediction_rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(prediction_rows)

        print(f"\n===== {name.upper()} =====")

        for key, value in metrics.items():
            if key != "per_cause":
                print(f"{key}: {value}")

        print("\nPer-cause results:")

        for label in labels:
            r = metrics["per_cause"][label]
            print(
                f"{label}: precision={r['precision']:.3f}, "
                f"recall={r['recall']:.3f}, "
                f"F1={r['f1-score']:.3f}, "
                f"support={r['support']}"
            )

        return metrics

    # 4. Train and compare two variants
    operational = train_variant(
        "operational_only", X_operational
    )

    quality = train_variant(
        "with_quality_indicators", X_with_quality
    )

    # 5. Save comparison
    comparison = {
        "majority_baseline": majority_metrics,
        "operational_only": {
            k: v for k, v in operational.items()
            if k != "per_cause"
        },
        "with_quality_indicators": {
            k: v for k, v in quality.items()
            if k != "per_cause"
        }
    }

    with (OUTPUT / "comparison.json").open("w") as f:
        json.dump(comparison, f, indent=2)

    print("\nBASELINE TRAINING COMPLETED")
    print("Results saved in:", OUTPUT)


if __name__ == "__main__":
    main()
