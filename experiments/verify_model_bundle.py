
import json
import joblib
import numpy as np
import pandas as pd

ROOT = "."

bundle = joblib.load(
    f"{ROOT}/rca-engine/artifacts/six_cause_model_bundle.joblib"
)

features = pd.read_csv(
    f"{ROOT}/datasets/rca_features_v1.csv"
)

trials = pd.read_csv(
    f"{ROOT}/datasets/full_campaign_20261217_01/valid_trials.csv",
    usecols=["trial_id", "run_id", "scenario_id"]
)

with open(
    f"{ROOT}/datasets/full_campaign_20261217_01/manifest.json"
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
    trials.loc[trials["campaign_split"] == "test", "trial_id"]
)

test = features[features["trial_id"].isin(test_ids)].copy()

test = test.set_index("trial_id").loc[
    sorted(test_ids)
].reset_index()

reference = pd.read_csv(
    "experiments/six_cause_stratified_v1/final_test_predictions.csv"
)

reference = reference.set_index("trial_id").loc[
    test["trial_id"]
].reset_index()

print("Loaded model:", bundle["model_name"])
print("Number of causes:", len(bundle["causes"]))
print("Number of features:", len(bundle["feature_columns"]))

all_passed = True

for cause in bundle["causes"]:

    item = bundle["models"][cause]

    X = test[bundle["feature_columns"]].apply(
        pd.to_numeric,
        errors="coerce"
    )

    X_transformed = item["imputer"].transform(X)

    model = item["model"]

    positive_index = list(model.classes_).index(1)

    probabilities = model.predict_proba(
        X_transformed
    )[:, positive_index]

    predictions = (
        probabilities >= item["threshold"]
    ).astype(int)

    expected_probabilities = reference[
        f"probability_{cause}"
    ].to_numpy()

    expected_predictions = reference[
        f"predicted_{cause}"
    ].to_numpy()

    probability_match = np.allclose(
        probabilities,
        expected_probabilities,
        atol=1e-10
    )

    prediction_match = np.array_equal(
        predictions,
        expected_predictions
    )

    passed = probability_match and prediction_match
    all_passed = all_passed and passed

    print(f"\n{cause}")
    print("Probability match:", probability_match)
    print("Prediction match:", prediction_match)
    print("Status:", "PASS" if passed else "FAIL")

print("\nFINAL VERIFICATION:",
      "PASS" if all_passed else "FAIL")
