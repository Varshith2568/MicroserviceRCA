
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

features = pd.read_csv(ROOT / "datasets/rca_features_v1.csv")
labels = pd.read_csv(ROOT / "datasets/rca_labels_v1.csv")

metadata = pd.read_csv(
    ROOT / "datasets/full_campaign_20261217_01/valid_trials.csv",
    usecols=["trial_id", "scenario_id"]
)

df = features.merge(
    metadata,
    on="trial_id",
    validate="one_to_one"
).merge(
    labels[[
        "trial_id",
        "cause_payment_latency",
        "cause_inventory_intermittent_error",
    ]],
    on="trial_id",
    validate="one_to_one"
)

payment_latency = df[df["cause_payment_latency"] == 1]

columns = [
    "payment_avg_latency_s",
    "order_avg_latency_s",
    "order_error_count",
    "order_error_ratio",
    "outcome_order_http_5xx",
    "outcome_order_http_status_codes_502",
    "payment_request_count",
]

print("\nPAYMENT LATENCY TRAINING DISTRIBUTION")

training = payment_latency[
    payment_latency["scenario_id"] != "EXP019"
]

testing = payment_latency[
    payment_latency["scenario_id"] == "EXP019"
]

for name, group in [
    ("TRAINING PAYMENT LATENCY", training),
    ("EXP019 PAYMENT LATENCY", testing),
]:
    print(f"\n{name}: {len(group)} trials")
    print(group[columns].describe().round(4).to_string())

print("\nTRAINING PAYMENT LATENCY WITH INVENTORY INTERMITTENT ERROR")

overlap = training[
    training["cause_inventory_intermittent_error"] == 1
]

print("Trials:", len(overlap))

print(
    overlap[columns].describe().round(4).to_string()
)
