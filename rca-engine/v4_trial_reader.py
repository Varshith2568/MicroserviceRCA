import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    ROOT
    / "datasets"
    / "v4_full_campaign_20261222_01"
    / "checkpoint.jsonl"
)

FAULT_TO_CAUSE = {
    ("inventory", "error"): "cause_inventory_error",
    ("inventory", "intermittent_error"): "cause_inventory_intermittent_error",
    ("inventory", "latency"): "cause_inventory_latency",
    ("payment", "error"): "cause_payment_error",
    ("payment", "intermittent_error"): "cause_payment_intermittent_error",
    ("payment", "latency"): "cause_payment_latency",
}


def load_latest_valid_trial():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError("V4 campaign checkpoint not found.")

    latest = None

    with CHECKPOINT_PATH.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # Ignore a possibly incomplete line while the collector writes.
                continue

            if not isinstance(record, dict) or record.get("is_valid") is not True:
                continue

            required = ("telemetry", "request_outcomes", "telemetry_quality")
            if any(not isinstance(record.get(key), dict) for key in required):
                continue

            timestamp = record.get("measurement_end_utc")
            if not isinstance(timestamp, str):
                continue

            if latest is None or timestamp > latest["measurement_end_utc"]:
                latest = record

    if latest is None:
        raise LookupError("No valid V4 trial is available.")

    return {
        "trial": {
            "trial_id": latest.get("trial_id"),
            "trial_order": latest.get("trial_order"),
            "campaign_id": latest.get("campaign_id"),
            "scenario_id": latest.get("scenario_id"),
            "scenario_name": latest.get("scenario_name"),
            "measurement_start_utc": latest.get("measurement_start_utc"),
            "measurement_end_utc": latest.get("measurement_end_utc"),
            "injected_causes": latest.get("injected_causes", []),
            "is_valid": latest.get("is_valid"),
        },
        "payload": {
            "telemetry": latest["telemetry"],
            "request_outcomes": latest["request_outcomes"],
            "telemetry_quality": latest["telemetry_quality"],
        },
    }


def evaluate_against_injected_causes(predictions, injected_causes):
    expected = set()
    unknown = []

    for item in injected_causes:
        if not isinstance(item, dict):
            continue

        key = (item.get("service"), item.get("fault_type"))
        cause = FAULT_TO_CAUSE.get(key)

        if cause is None:
            unknown.append({
                "service": key[0],
                "fault_type": key[1],
            })
        else:
            expected.add(cause)

    predicted = set(predictions.get("detected_causes", []))

    if unknown:
        exact_match = None
    else:
        exact_match = predicted == expected

    return {
        "expected_causes": sorted(expected),
        "predicted_causes": sorted(predicted),
        "unknown_injected_causes": unknown,
        "insufficient_evidence_causes": sorted(predictions.get("insufficient_evidence_causes", [])),
        "abstained_expected_causes": sorted(expected & set(predictions.get("insufficient_evidence_causes", []))),
        "true_positives": sorted(expected & predicted),
        "false_positives": sorted(predicted - expected),
        "false_negatives": sorted(expected - predicted),
        "exact_match": exact_match,  # detected-set match, separate from decision completeness
        "complete_decision_exact_match": None if exact_match is None else exact_match and not predictions.get("insufficient_evidence_causes", []),
        "ground_truth_source": "V4 injected_causes",
    }
