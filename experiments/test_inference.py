import json
import pandas as pd

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rca-engine"))

from inference import RootCausePredictor


features = pd.read_csv(
    ROOT / "datasets/rca_features_v1.csv"
)

trials = pd.read_csv(
    ROOT / "datasets/full_campaign_20261217_01/valid_trials.csv",
    usecols=["trial_id", "run_id"]
)

with open(
    ROOT / "datasets/full_campaign_20261217_01/manifest.json"
) as f:
    manifest = json.load(f)

uuid_to_run = {
    run_uuid: run_number
    for run_number, run_uuid in manifest["run_ids"].items()
}

trials["run_number"] = trials["run_id"].map(uuid_to_run)

trials["campaign_split"] = trials["run_number"].map(
    manifest["run_splits"]
)

test_ids = set(
    trials.loc[
        trials["campaign_split"] == "test",
        "trial_id"
    ]
)

test = features[
    features["trial_id"].isin(test_ids)
].copy()

test = test.sort_values("trial_id").reset_index(drop=True)

reference = pd.read_csv(
    ROOT / "experiments/six_cause_stratified_v1/final_test_predictions.csv"
)

reference = reference.set_index("trial_id").loc[
    test["trial_id"]
]

predictor = RootCausePredictor()


# Test the first held-out record.
sample = test.iloc[0]

# Extract the original nested telemetry structure.
telemetry = {}

for service in ("order", "payment", "inventory"):
    telemetry[service] = {
        metric: sample.get(f"telemetry_{service}_{metric}")
        for metric in (
            "request_count",
            "http_request_count",
            "avg_latency_s",
            "error_count",
            "error_ratio",
        )
    }

# Extract request outcomes from the feature columns.
request_outcomes = {
    "order": {
        "attempted": sample.get("outcome_order_attempted"),
        "responses_received": sample.get(
            "outcome_order_responses_received"
        ),
        "client_timeouts": sample.get(
            "outcome_order_client_timeouts"
        ),
        "client_errors": sample.get(
            "outcome_order_client_errors"
        ),
        "http_2xx": sample.get("outcome_order_http_2xx"),
        "http_3xx": sample.get("outcome_order_http_3xx"),
        "http_4xx": sample.get("outcome_order_http_4xx"),
        "http_5xx": sample.get("outcome_order_http_5xx"),
        "other_status": sample.get("outcome_order_other_status"),
        "http_status_codes": {},
        "downstream_outcomes": {},
    }
}

result = predictor.predict(
    telemetry,
    request_outcomes
)

print("Trial ID:", sample["trial_id"])
print("\nDetected causes:")

for cause in predictor.causes:

    actual_prediction = int(
        reference.loc[
            sample["trial_id"],
            f"predicted_{cause}"
        ]
    )

    module_prediction = int(
        result["cause_predictions"][cause]["detected"]
    )

    print(
        cause,
        "| Module:", module_prediction,
        "| Reference:", actual_prediction,
        "| Match:", module_prediction == actual_prediction
    )