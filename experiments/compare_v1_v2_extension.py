import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from importlib.machinery import SourceFileLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]

TEST_FILE = ROOT / "datasets/extension_test_20261220_01/checkpoint.jsonl"

V1_BUNDLE = ROOT / "rca-engine/artifacts/six_cause_model_bundle.joblib"
V2_BUNDLE = ROOT / "rca-engine/artifacts/model_v2/six_cause_model_bundle_v2.joblib"

OUTPUT_DIR = ROOT / "experiments/extension_v1_v2_comparison"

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

builder = SourceFileLoader(
    "live_feature_builder",
    str(ROOT / "rca-engine/live_feature_builder.py"),
).load_module()


def load_records():
    records = [
        json.loads(line)
        for line in TEST_FILE.read_text().splitlines()
        if line.strip()
    ]

    records = [r for r in records if r.get("is_valid") is True]

    if len(records) != 6:
        raise ValueError(f"Expected 6 valid test records, got {len(records)}")

    ids = [r["trial_id"] for r in records]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate test trial IDs.")

    return records


def ground_truth(record):
    labels = {cause: 0 for cause in CAUSES}

    for fault in record.get("injected_causes", []):
        key = (fault.get("service"), fault.get("fault_type"))

        if key not in FAULT_TO_CAUSE:
            raise ValueError(f"Unsupported injected fault: {fault}")

        labels[FAULT_TO_CAUSE[key]] = 1

    return labels


def predict_bundle(bundle, X):
    predictions = {}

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

        predictions[cause] = {
            "probability": probability,
            "threshold": threshold,
            "predicted": int(probability >= threshold),
        }

    return predictions


def calculate_metrics(y_true, y_pred):
    per_cause = {}

    for j, cause in enumerate(CAUSES):
        actual = y_true[:, j]
        predicted = y_pred[:, j]

        per_cause[cause] = {
            "support": int(actual.sum()),
            "TP": int(((actual == 1) & (predicted == 1)).sum()),
            "FP": int(((actual == 0) & (predicted == 1)).sum()),
            "FN": int(((actual == 1) & (predicted == 0)).sum()),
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

    return {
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
        "total_TP": sum(x["TP"] for x in per_cause.values()),
        "total_FP": sum(x["FP"] for x in per_cause.values()),
        "total_FN": sum(x["FN"] for x in per_cause.values()),
        "per_cause": per_cause,
    }


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    records = load_records()

    v1 = joblib.load(V1_BUNDLE)
    v2 = joblib.load(V2_BUNDLE)

    if v1["feature_columns"] != v2["feature_columns"]:
        raise ValueError("V1/V2 feature schemas differ.")

    feature_columns = v1["feature_columns"]

    if len(feature_columns) != 174:
        raise ValueError("Expected 174 model features.")

    v1_rows = []
    v2_rows = []
    y_true_rows = []

    for record in records:
        X = builder.build_feature_row(
            record["telemetry"],
            record["request_outcomes"],
            feature_columns,
        )

        truth = ground_truth(record)
        y_true_rows.append([truth[c] for c in CAUSES])

        common = {
            "trial_id": record["trial_id"],
            "scenario_id": record["scenario_id"],
            "repetition": record.get("repetition"),
        }

        for bundle, output_rows in [(v1, v1_rows), (v2, v2_rows)]:
            prediction = predict_bundle(bundle, X)

            row = dict(common)

            for cause in CAUSES:
                item = prediction[cause]
                row[f"{cause}_truth"] = truth[cause]
                row[f"{cause}_probability"] = item["probability"]
                row[f"{cause}_threshold"] = item["threshold"]
                row[f"{cause}_predicted"] = item["predicted"]

            expected = {c for c in CAUSES if truth[c] == 1}
            predicted = {
                c for c in CAUSES
                if prediction[c]["predicted"] == 1
            }

            row["expected_causes"] = sorted(expected)
            row["predicted_causes"] = sorted(predicted)
            row["exact_match"] = int(expected == predicted)

            output_rows.append(row)

    y_true = np.asarray(y_true_rows, dtype=int)

    results = {}

    for name, rows in [("V1", v1_rows), ("V2", v2_rows)]:
        df = pd.DataFrame(rows)
        y_pred = df[
            [f"{cause}_predicted" for cause in CAUSES]
        ].to_numpy(dtype=int)

        metrics = calculate_metrics(y_true, y_pred)
        results[name] = metrics

        df.to_csv(
            OUTPUT_DIR / f"{name.lower()}_predictions.csv",
            index=False,
        )

        (OUTPUT_DIR / f"{name.lower()}_metrics.json").write_text(
            json.dumps(metrics, indent=2)
        )

    comparison = {
        "test_trials": len(records),
        "feature_count": len(feature_columns),
        "test_data_used_for_training": False,
        "same_test_records_for_both_models": True,
        "V1": results["V1"],
        "V2": results["V2"],
        "delta_V2_minus_V1": {
            key: results["V2"][key] - results["V1"][key]
            for key in [
                "exact_match_accuracy",
                "micro_precision",
                "micro_recall",
                "micro_f1",
            ]
        },
        "evaluation_note": (
            "Both models were evaluated on the same six valid extension "
            "test trials. The training and test campaigns share scenario "
            "definitions. Results do not establish unseen-scenario "
            "generalization."
        ),
    }

    (OUTPUT_DIR / "comparison_summary.json").write_text(
        json.dumps(comparison, indent=2)
    )

    print("\n========== V1 vs V2 EXTENSION TEST ==========")
    print("Test trials:", len(records))
    print("Features:", len(feature_columns))

    for name in ["V1", "V2"]:
        m = results[name]
        print(f"\n{name}")
        print("Exact match:", round(m["exact_match_accuracy"], 4))
        print("Micro precision:", round(m["micro_precision"], 4))
        print("Micro recall:", round(m["micro_recall"], 4))
        print("Micro F1:", round(m["micro_f1"], 4))
        print("TP / FP / FN:", m["total_TP"], m["total_FP"], m["total_FN"])

    print("\nV2 minus V1:")
    for key, value in comparison["delta_V2_minus_V1"].items():
        print(key, round(value, 4))

    print("\nPer-cause comparison:")
    for cause in CAUSES:
        a = results["V1"]["per_cause"][cause]
        b = results["V2"]["per_cause"][cause]
        print(
            cause,
            f"V1 F1={a['f1']:.4f}, V2 F1={b['f1']:.4f}",
            f"V1 TP/FP/FN={a['TP']}/{a['FP']}/{a['FN']}",
            f"V2 TP/FP/FN={b['TP']}/{b['FP']}/{b['FN']}",
        )

    print("\nSaved comparison:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
