import json
from pathlib import Path
from importlib.machinery import SourceFileLoader

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = ROOT / "datasets/unseen_pilot_20261222_01/checkpoint.jsonl"
OUTPUT_DIR = ROOT / "experiments/unseen_pilot_v1_v2_v3_evaluation"

BUNDLE_PATHS = {
    "V1": ROOT / "rca-engine/artifacts/six_cause_model_bundle.joblib",
    "V2": ROOT / "rca-engine/artifacts/model_v2/six_cause_model_bundle_v2.joblib",
    "V3": ROOT / "rca-engine/artifacts/model_v3/six_cause_model_bundle_v3.joblib",
}

CAUSES = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]

FAULT_TO_CAUSE = {
    ("inventory", "error"): "cause_inventory_error",
    ("inventory", "intermittent_error"): "cause_inventory_intermittent_error",
    ("inventory", "latency"): "cause_inventory_latency",
    ("payment", "error"): "cause_payment_error",
    ("payment", "intermittent_error"): "cause_payment_intermittent_error",
    ("payment", "latency"): "cause_payment_latency",
}

def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT_DIR}")

    records = [
        json.loads(line)
        for line in TEST_FILE.read_text().splitlines()
        if line.strip()
    ]
    records = [r for r in records if r.get("is_valid") is True]

    if len(records) != 1:
        raise ValueError(f"Expected exactly 1 valid pilot record, got {len(records)}")

    record = records[0]

    bundles = {
        name: joblib.load(path)
        for name, path in BUNDLE_PATHS.items()
    }

    reference_features = bundles["V1"]["feature_columns"]
    reference_causes = bundles["V1"]["causes"]

    for name, bundle in bundles.items():
        if bundle["feature_columns"] != reference_features:
            raise ValueError(f"{name} feature schema/order mismatch")
        if bundle["causes"] != reference_causes:
            raise ValueError(f"{name} cause order mismatch")
        if set(bundle["models"]) != set(CAUSES):
            raise ValueError(f"{name} model causes mismatch")

    if len(reference_features) != 174:
        raise ValueError("Expected 174 features")

    builder = SourceFileLoader(
        "live_feature_builder",
        str(ROOT / "rca-engine/live_feature_builder.py"),
    ).load_module()

    X = builder.build_feature_row(
        record["telemetry"],
        record["request_outcomes"],
        reference_features,
    )

    if list(X.columns) != reference_features:
        raise ValueError("Generated feature order does not match model schema")

    truth = {cause: 0 for cause in CAUSES}

    for fault in record.get("injected_causes", []):
        key = (fault.get("service"), fault.get("fault_type"))
        if key not in FAULT_TO_CAUSE:
            raise ValueError(f"Unsupported injected fault: {fault}")
        truth[FAULT_TO_CAUSE[key]] = 1

    y_true = np.array([[truth[cause] for cause in CAUSES]], dtype=int)
    results = {}
    prediction_rows = []

    for name, bundle in bundles.items():
        row = {
            "model": name,
            "trial_id": record["trial_id"],
            "scenario_id": record["scenario_id"],
        }
        predictions = []

        for cause in CAUSES:
            components = bundle["models"][cause]
            model = components["model"]
            imputer = components["imputer"]
            threshold = float(components["threshold"])

            transformed = imputer.transform(X)
            positive_index = list(model.classes_).index(1)
            probability = float(
                model.predict_proba(transformed)[0][positive_index]
            )
            predicted = int(probability >= threshold)
            actual = truth[cause]
            predictions.append(predicted)

            row[f"{cause}_truth"] = actual
            row[f"{cause}_probability"] = probability
            row[f"{cause}_threshold"] = threshold
            row[f"{cause}_predicted"] = predicted

        y_pred = np.array([predictions], dtype=int)

        expected = {c for c in CAUSES if truth[c] == 1}
        predicted_set = {c for c in CAUSES if predictions[CAUSES.index(c)] == 1}

        row["expected_causes"] = sorted(expected)
        row["predicted_causes"] = sorted(predicted_set)
        row["exact_match"] = int(expected == predicted_set)
        prediction_rows.append(row)

        results[name] = {
            "exact_match_accuracy": float(accuracy_score(y_true, y_pred)),
            "micro_precision": float(
                precision_score(y_true, y_pred, average="micro", zero_division=0)
            ),
            "micro_recall": float(
                recall_score(y_true, y_pred, average="micro", zero_division=0)
            ),
            "micro_f1": float(
                f1_score(y_true, y_pred, average="micro", zero_division=0)
            ),
            "total_TP": int(((y_true == 1) & (y_pred == 1)).sum()),
            "total_FP": int(((y_true == 0) & (y_pred == 1)).sum()),
            "total_FN": int(((y_true == 1) & (y_pred == 0)).sum()),
            "per_cause": {
                cause: {
                    "truth": truth[cause],
                    "predicted": int(y_pred[0, i]),
                    "probability": prediction_rows[-1][f"{cause}_probability"],
                    "threshold": prediction_rows[-1][f"{cause}_threshold"],
                }
                for i, cause in enumerate(CAUSES)
            },
        }

    comparison = {
        "test_trials": 1,
        "scenario_id": record["scenario_id"],
        "trial_id": record["trial_id"],
        "expected_causes": [c for c in CAUSES if truth[c] == 1],
        "feature_count": len(reference_features),
        "same_test_record_for_all_models": True,
        "test_trial_id_in_v3_training": False,
        "test_scenario_in_v3_training": False,
        "results": results,
        "evaluation_warning": (
            "Single-trial preliminary pilot only. Results do not establish "
            "generalization or statistically reliable performance."
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(prediction_rows).to_csv(
        OUTPUT_DIR / "three_model_predictions.csv",
        index=False,
    )
    (OUTPUT_DIR / "comparison_summary.json").write_text(
        json.dumps(comparison, indent=2)
    )

    print("\n========== V1 vs V2 vs V3 UNSEEN PILOT ==========")
    print("Scenario:", record["scenario_id"])
    print("Expected causes:", comparison["expected_causes"])

    for name, metrics in results.items():
        print(f"\n{name}")
        print("Predicted causes:", [
            c for c in CAUSES if metrics["per_cause"][c]["predicted"] == 1
        ])
        print("Exact match:", metrics["exact_match_accuracy"])
        print("Micro F1:", metrics["micro_f1"])
        print("TP / FP / FN:", metrics["total_TP"], metrics["total_FP"], metrics["total_FN"])

    print("\nPer-cause probabilities, thresholds and predictions:")
    for row in prediction_rows:
        print("\n", row["model"])
        for cause in CAUSES:
            print(
                cause,
                "| truth:", row[f"{cause}_truth"],
                "| probability:", round(row[f"{cause}_probability"], 4),
                "| threshold:", row[f"{cause}_threshold"],
                "| prediction:", row[f"{cause}_predicted"],
            )

    print("\nSaved:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
