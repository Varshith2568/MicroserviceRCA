from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rca-engine"))

from inference import RootCausePredictor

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


def load_records(path):
    records = []

    with path.open() as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            record = json.loads(line)

            if record.get("is_valid") is not True:
                continue

            if not record.get("trial_id"):
                raise ValueError(f"Missing trial_id on line {line_number}")

            if not isinstance(record.get("telemetry"), dict):
                raise ValueError(f"Missing telemetry on line {line_number}")

            if not isinstance(record.get("request_outcomes"), dict):
                raise ValueError(
                    f"Missing request_outcomes on line {line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError(f"No valid records found in {path}")

    trial_ids = [r["trial_id"] for r in records]
    if len(trial_ids) != len(set(trial_ids)):
        raise ValueError("Duplicate trial IDs found.")

    return records


def ground_truth(record):
    labels = {cause: 0 for cause in CAUSES}

    for fault in record.get("injected_causes", []):
        key = (fault.get("service"), fault.get("fault_type"))

        if key not in FAULT_TO_CAUSE:
            raise ValueError(f"Unsupported injected fault: {fault}")

        labels[FAULT_TO_CAUSE[key]] = 1

    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", required=True)
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = ROOT / input_path

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")

    records = load_records(input_path)
    predictor = RootCausePredictor()

    rows = []
    prediction_records = []

    for record in records:
        truth = ground_truth(record)

        prediction = predictor.predict(
            telemetry=record["telemetry"],
            request_outcomes=record["request_outcomes"],
        )

        predicted = set(prediction["detected_causes"])
        expected = {cause for cause, value in truth.items() if value}

        row = {
            "trial_id": record["trial_id"],
            "scenario_id": record["scenario_id"],
            "scenario_name": record["scenario_name"],
            "repetition": record.get("repetition"),
            "split": args.split,
            "expected_causes": sorted(expected),
            "predicted_causes": sorted(predicted),
            "exact_match": int(predicted == expected),
            "true_positives": len(predicted & expected),
            "false_positives": len(predicted - expected),
            "false_negatives": len(expected - predicted),
        }

        for cause in CAUSES:
            item = prediction["cause_predictions"][cause]
            row[f"{cause}_truth"] = truth[cause]
            row[f"{cause}_probability"] = item["probability"]
            row[f"{cause}_threshold"] = item["threshold"]
            row[f"{cause}_predicted"] = int(item["detected"])

        rows.append(row)

        prediction_records.append({
            "trial_id": record["trial_id"],
            "scenario_id": record["scenario_id"],
            "expected_causes": sorted(expected),
            "prediction": prediction,
        })

    df = pd.DataFrame(rows)
    metrics = {}

    for cause in CAUSES:
        y_true = df[f"{cause}_truth"].astype(int)
        y_pred = df[f"{cause}_predicted"].astype(int)

        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        metrics[cause] = {
            "support": int(y_true.sum()),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    total_tp = sum(m["true_positives"] for m in metrics.values())
    total_fp = sum(m["false_positives"] for m in metrics.values())
    total_fn = sum(m["false_negatives"] for m in metrics.values())

    micro_precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0.0
    )
    micro_recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0.0
    )
    micro_f1 = (
        2 * micro_precision * micro_recall /
        (micro_precision + micro_recall)
        if micro_precision + micro_recall else 0.0
    )

    summary = {
        "model_name": predictor.model_name,
        "split": args.split,
        "input_file": str(input_path),
        "trial_count": len(records),
        "exact_match_accuracy": float(df["exact_match"].mean()),
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "total_true_positives": total_tp,
        "total_false_positives": total_fp,
        "total_false_negatives": total_fn,
        "per_cause": metrics,
        "scenarios": rows,
        "evaluation_note": (
            "Offline replay of captured valid trials using the existing "
            "model bundle and its unchanged thresholds. Repeated trials "
            "are supported. Training and testing campaigns contain the "
            "same scenario definitions; this is not unseen-scenario "
            "generalization."
        ),
    }

    output_dir.mkdir(parents=True)
    df.to_csv(output_dir / "scenario_predictions.csv", index=False)

    (output_dir / "predictions.json").write_text(
        json.dumps(prediction_records, indent=2)
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n========== EXTENSION EVALUATION ==========")
    print("Split:", args.split)
    print("Trials:", len(records))
    print(f"Exact-match accuracy: {summary['exact_match_accuracy']:.4f}")
    print(f"Micro precision:      {micro_precision:.4f}")
    print(f"Micro recall:         {micro_recall:.4f}")
    print(f"Micro F1:             {micro_f1:.4f}")

    print("\nPer-cause metrics:")
    print(pd.DataFrame(metrics).T.to_string())

    print("\nTrial predictions:")
    print(df[
        ["trial_id", "scenario_id", "expected_causes",
         "predicted_causes", "exact_match"]
    ].to_string(index=False))

    print("\nSaved results to:", output_dir)


if __name__ == "__main__":
    main()
