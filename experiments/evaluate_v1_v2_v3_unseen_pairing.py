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
TEST_FILE = ROOT / "datasets/unseen_pairing_evaluation_20261222_01/checkpoint.jsonl"
OUTPUT_DIR = ROOT / "experiments/unseen_pairing_v1_v2_v3_evaluation"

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


def metrics_for(y_true, y_pred):
    return {
        "exact_match_accuracy": float(accuracy_score(y_true, y_pred)),
        "micro_precision": float(precision_score(
            y_true, y_pred, average="micro", zero_division=0
        )),
        "micro_recall": float(recall_score(
            y_true, y_pred, average="micro", zero_division=0
        )),
        "micro_f1": float(f1_score(
            y_true, y_pred, average="micro", zero_division=0
        )),
        "macro_precision": float(precision_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "total_TP": int(((y_true == 1) & (y_pred == 1)).sum()),
        "total_FP": int(((y_true == 0) & (y_pred == 1)).sum()),
        "total_FN": int(((y_true == 1) & (y_pred == 0)).sum()),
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

    if len(records) != 15:
        raise ValueError(f"Expected 15 valid test records, got {len(records)}")

    if len({r["trial_id"] for r in records}) != 15:
        raise ValueError("Duplicate trial IDs detected")

    expected_scenarios = {"UNSEEN-02", "UNSEEN-03", "UNSEEN-04"}
    scenario_counts = pd.Series([r["scenario_id"] for r in records]).value_counts().to_dict()
    if set(scenario_counts) != expected_scenarios or any(v != 5 for v in scenario_counts.values()):
        raise ValueError(f"Unexpected scenario distribution: {scenario_counts}")

    bundles = {name: joblib.load(path) for name, path in BUNDLE_PATHS.items()}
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
        raise ValueError(f"Expected 174 features, got {len(reference_features)}")

    builder = SourceFileLoader(
        "live_feature_builder",
        str(ROOT / "rca-engine/live_feature_builder.py"),
    ).load_module()

    truths = []
    prediction_rows = []
    per_model_predictions = {name: [] for name in bundles}

    for record in records:
        truth = {cause: 0 for cause in CAUSES}

        for fault in record.get("injected_causes", []):
            key = (fault.get("service"), fault.get("fault_type"))
            if key not in FAULT_TO_CAUSE:
                raise ValueError(f"Unsupported injected fault: {fault}")
            truth[FAULT_TO_CAUSE[key]] = 1

        if truth["cause_inventory_intermittent_error"] != 1 or truth["cause_payment_error"] != 1:
            raise ValueError(f"Unexpected ground-truth labels in {record['trial_id']}: {truth}")

        truths.append([truth[cause] for cause in CAUSES])

        X = builder.build_feature_row(
            record["telemetry"],
            record["request_outcomes"],
            reference_features,
        )

        if list(X.columns) != reference_features:
            raise ValueError("Generated feature order does not match model schema")

        for name, bundle in bundles.items():
            row = {
                "model": name,
                "trial_id": record["trial_id"],
                "scenario_id": record["scenario_id"],
                "repetition": record["repetition"],
                "reset_verified": record.get("reset_verified"),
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

            expected_set = {c for c in CAUSES if truth[c] == 1}
            predicted_set = {
                c for i, c in enumerate(CAUSES) if predictions[i] == 1
            }
            row["expected_causes"] = sorted(expected_set)
            row["predicted_causes"] = sorted(predicted_set)
            row["exact_match"] = int(expected_set == predicted_set)

            prediction_rows.append(row)
            per_model_predictions[name].append(predictions)

    y_true = np.asarray(truths, dtype=int)
    results = {}

    for name in bundles:
        y_pred = np.asarray(per_model_predictions[name], dtype=int)
        summary = metrics_for(y_true, y_pred)

        summary["per_cause"] = {}
        for i, cause in enumerate(CAUSES):
            yt = y_true[:, i]
            yp = y_pred[:, i]
            summary["per_cause"][cause] = {
                "precision": float(precision_score(yt, yp, zero_division=0)),
                "recall": float(recall_score(yt, yp, zero_division=0)),
                "f1": float(f1_score(yt, yp, zero_division=0)),
                "support": int(yt.sum()),
                "predicted_positive": int(yp.sum()),
                "TP": int(((yt == 1) & (yp == 1)).sum()),
                "FP": int(((yt == 0) & (yp == 1)).sum()),
                "FN": int(((yt == 1) & (yp == 0)).sum()),
            }

        summary["by_scenario"] = {}
        for scenario in sorted(expected_scenarios):
            indices = [
                i for i, record in enumerate(records)
                if record["scenario_id"] == scenario
            ]
            summary["by_scenario"][scenario] = metrics_for(
                y_true[indices], y_pred[indices]
            )

        results[name] = summary

    comparison = {
        "evaluation_name": "UNSEEN pairing evaluation",
        "test_trials": len(records),
        "scenario_counts": scenario_counts,
        "scenario_ids": sorted(expected_scenarios),
        "fault_pairing": [
            "inventory intermittent_error",
            "payment error",
        ],
        "expected_causes": [
            "cause_inventory_intermittent_error",
            "cause_payment_error",
        ],
        "feature_count": len(reference_features),
        "same_test_records_for_all_models": True,
        "models_retrained": False,
        "thresholds_recalibrated": False,
        "reset_verified_count": sum(r.get("reset_verified") is True for r in records),
        "reset_verification_missing_count": sum(r.get("reset_verified") is None for r in records),
        "results": results,
        "evaluation_warning": (
            "Preliminary held-out evaluation of one new fault pairing at three "
            "severity levels, with five repetitions per level. This does not "
            "establish broad fault-combination generalization. Reset verification "
            "was null in all campaign records."
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(prediction_rows).to_csv(
        OUTPUT_DIR / "three_model_predictions.csv", index=False
    )
    (OUTPUT_DIR / "comparison_summary.json").write_text(
        json.dumps(comparison, indent=2)
    )

    print("\n========== V1 vs V2 vs V3 UNSEEN PAIRING ==========")
    print("Trials:", len(records))
    print("Scenario counts:", scenario_counts)
    print("Expected causes:", comparison["expected_causes"])
    print("Feature count:", len(reference_features))

    for name, summary in results.items():
        print(f"\n{name}")
        for key in [
            "exact_match_accuracy", "micro_precision", "micro_recall",
            "micro_f1", "macro_f1", "total_TP", "total_FP", "total_FN"
        ]:
            print(f"{key}: {summary[key]}")

        print("Per-cause:")
        for cause, values in summary["per_cause"].items():
            print(
                cause,
                "| precision:", round(values["precision"], 4),
                "| recall:", round(values["recall"], 4),
                "| F1:", round(values["f1"], 4),
                "| TP/FP/FN:", values["TP"], values["FP"], values["FN"],
            )

        print("By severity:")
        for scenario, values in summary["by_scenario"].items():
            print(
                scenario,
                "| exact match:", round(values["exact_match_accuracy"], 4),
                "| micro F1:", round(values["micro_f1"], 4),
                "| TP/FP/FN:", values["total_TP"], values["total_FP"], values["total_FN"],
            )

    print("\nSaved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
