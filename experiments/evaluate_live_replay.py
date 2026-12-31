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


def load_records(path: Path):
    records = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}")

        if not record.get("scenario_id"):
            continue
        if record.get("status") != "passed":
            raise ValueError(
                f"{record.get('scenario_id')} did not pass collector validation."
            )

        evidence = record.get("raw_evidence")
        if not isinstance(evidence, dict):
            raise ValueError(f"Missing raw_evidence in {record['scenario_id']}")

        if evidence.get("is_valid") is not True:
            raise ValueError(f"Invalid trial evidence: {record['scenario_id']}")

        if not isinstance(evidence.get("telemetry"), dict):
            raise ValueError(f"Missing telemetry: {record['scenario_id']}")

        if not isinstance(evidence.get("request_outcomes"), dict):
            raise ValueError(f"Missing request outcomes: {record['scenario_id']}")

        records.append(record)

    if not records:
        raise ValueError(f"No valid scenario records found in {path}")

    ids = [r["scenario_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate scenario IDs found in input.")

    return records


def ground_truth(evidence):
    labels = {cause: 0 for cause in CAUSES}

    for fault in evidence.get("injected_causes", []):
        key = (fault.get("service"), fault.get("fault_type"))
        if key not in FAULT_TO_CAUSE:
            raise ValueError(f"Unsupported injected fault: {fault}")
        labels[FAULT_TO_CAUSE[key]] = 1

    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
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
        evidence = record["raw_evidence"]
        truth = ground_truth(evidence)

        prediction = predictor.predict(
            telemetry=evidence["telemetry"],
            request_outcomes=evidence["request_outcomes"],
        )

        predicted = set(prediction["detected_causes"])
        expected = {cause for cause, value in truth.items() if value}

        row = {
            "scenario_id": record["scenario_id"],
            "scenario_name": record["scenario_name"],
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
            "scenario_id": record["scenario_id"],
            "trial_id": record.get("trial_id"),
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
        support = int(y_true.sum())

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        metrics[cause] = {
            "support": support,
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

    micro_precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0
    micro_recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall else 0
    )

    summary = {
        "model_name": predictor.model_name,
        "input_file": str(input_path),
        "scenario_count": len(records),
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
            "Offline replay of captured live telemetry. This evaluates "
            "model predictions on these captured scenarios; it is not "
            "an independent or statistically repeated test."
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

    print("\n========== OFFLINE LIVE-REPLAY EVALUATION ==========")
    print("Scenarios:", len(records))
    print(f"Exact-match accuracy: {summary['exact_match_accuracy']:.4f}")
    print(f"Micro precision:      {micro_precision:.4f}")
    print(f"Micro recall:         {micro_recall:.4f}")
    print(f"Micro F1:             {micro_f1:.4f}")
    print("\nPer-cause metrics:")
    print(pd.DataFrame(metrics).T.to_string())
    print("\nScenario predictions:")
    print(df[
        ["scenario_id", "expected_causes", "predicted_causes", "exact_match"]
    ].to_string(index=False))
    print("\nSaved results to:", output_dir)


if __name__ == "__main__":
    main()
