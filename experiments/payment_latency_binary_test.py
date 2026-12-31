
import json
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]

features = pd.read_csv(ROOT / "datasets/rca_features_v1.csv")
labels = pd.read_csv(ROOT / "datasets/rca_labels_v1.csv")

metadata = pd.read_csv(
    ROOT / "datasets/full_campaign_20261217_01/valid_trials.csv",
    usecols=["trial_id", "scenario_id"]
)

features = features.merge(
    metadata,
    on="trial_id",
    validate="one_to_one"
)

data = features.merge(
    labels[["trial_id", "cause_payment_latency"]],
    on="trial_id",
    validate="one_to_one"
)

excluded = ["trial_id", "split", "scenario_id"]

predictors = [
    c for c in features.columns
    if c not in excluded
    and not c.startswith("quality_")
    and not c.startswith("available_quality_")
]

train = data["scenario_id"] != "EXP019"
test = data["scenario_id"] == "EXP019"

X_train = data.loc[train, predictors]
X_test = data.loc[test, predictors]

y_train = data.loc[train, "cause_payment_latency"].astype(int)
y_test = data.loc[test, "cause_payment_latency"].astype(int)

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

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]

print("\nPAYMENT LATENCY BINARY TEST")
print("Actual positive trials:", int(y_test.sum()))
print("Predicted positive trials:", int(predictions.sum()))

print("\nPrecision:", precision_score(y_test, predictions, zero_division=0))
print("Recall:", recall_score(y_test, predictions, zero_division=0))
print("F1:", f1_score(y_test, predictions, zero_division=0))
print("Accuracy:", accuracy_score(y_test, predictions))

print("\nProbability range:")
print("Minimum:", probabilities.min())
print("Maximum:", probabilities.max())
print("Mean:", probabilities.mean())

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))
