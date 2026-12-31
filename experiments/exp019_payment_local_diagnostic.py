
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]

features = pd.read_csv(ROOT / "datasets/rca_features_v1.csv")
labels = pd.read_csv(ROOT / "datasets/rca_labels_v1.csv")

metadata = pd.read_csv(
    ROOT / "datasets/full_campaign_20261217_01/valid_trials.csv",
    usecols=["trial_id", "scenario_id"]
)

features = features.merge(metadata, on="trial_id")
data = features.merge(labels, on="trial_id")

cause = "cause_payment_latency"

excluded = ["trial_id", "split", "scenario_id"]

global_features = [
    c for c in features.columns
    if c not in excluded
    and not c.startswith("quality_")
    and not c.startswith("available_quality_")
]

local_features = [
    c for c in global_features
    if c.startswith("payment_")
    or c.startswith("outcome_order_downstream_outcomes_payment_")
]

train = data["scenario_id"] != "EXP019"
test = data["scenario_id"] == "EXP019"

X_train = data.loc[train, local_features]
X_test = data.loc[test, local_features]

y_train = data.loc[train, cause].astype(int)
y_test = data.loc[test, cause].astype(int)

imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

model = RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]
predictions = model.predict(X_test)

print("\nEXP019 PAYMENT LATENCY")
print("Actual positives:", int(y_test.sum()))
print("Predicted positives:", int(predictions.sum()))
print("Mean probability:", round(probabilities.mean(), 4))
print("Minimum probability:", round(probabilities.min(), 4))
print("Maximum probability:", round(probabilities.max(), 4))
print("Probabilities:", np.round(probabilities, 4))

importance = pd.DataFrame({
    "feature": local_features,
    "importance": model.feature_importances_,
}).sort_values("importance", ascending=False)

print("\nTOP 15 LOCAL FEATURES")
print(importance.head(15).to_string(index=False))

output = ROOT / "experiments/exp019_payment_local_diagnostic_v1"
output.mkdir(parents=True, exist_ok=True)

importance.to_csv(output / "feature_importance.csv", index=False)

pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": predictions,
    "probability": probabilities,
}).to_csv(output / "predictions.csv", index=False)

print("\nSaved:", output)
