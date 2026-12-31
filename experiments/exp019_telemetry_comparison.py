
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
    metadata, on="trial_id", validate="one_to_one"
).merge(
    labels[["trial_id", "cause_payment_latency"]],
    on="trial_id", validate="one_to_one"
)

# Compare training examples with Payment latency against EXP019.
training = df[
    (df["scenario_id"] != "EXP019")
    & (df["cause_payment_latency"] == 1)
]

testing = df[df["scenario_id"] == "EXP019"]

columns = [
    "payment_avg_latency_s",
    "payment_error_count",
    "payment_error_ratio",
    "payment_http_request_count",
    "payment_request_count",
    "order_avg_latency_s",
    "order_error_count",
    "order_error_ratio",
    "order_http_request_count",
    "order_request_count",
    "outcome_order_http_2xx",
    "outcome_order_http_5xx",
    "outcome_order_http_status_codes_502",
    "outcome_order_downstream_outcomes_payment_http_5xx",
    "outcome_order_downstream_outcomes_payment_http_status_codes_503",
    "outcome_order_downstream_outcomes_inventory_http_5xx",
    "outcome_order_downstream_outcomes_inventory_http_status_codes_503",
]

columns = [c for c in columns if c in df.columns]

print("TRAINING PAYMENT-LATENCY EXAMPLES:", len(training))
print("EXP019 EXAMPLES:", len(testing))

comparison = pd.DataFrame({
    "training_median": training[columns].median(),
    "EXP019_median": testing[columns].median(),
    "training_mean": training[columns].mean(),
    "EXP019_mean": testing[columns].mean(),
})

print("\nTELEMETRY COMPARISON")
print(comparison.round(4).to_string())

print("\nMISSING VALUES IN EXP019")
print(testing[columns].isna().sum().to_string())
