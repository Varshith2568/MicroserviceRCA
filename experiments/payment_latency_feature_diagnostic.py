
import pandas as pd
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

features = features.merge(
    metadata, on="trial_id", validate="one_to_one"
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

# Same training/testing split as the previous experiment.
train = data["scenario_id"] != "EXP019"
test = data["scenario_id"] == "EXP019"

# Training examples where Payment latency is present.
positive_train = train & (data["cause_payment_latency"] == 1)

X_train = data.loc[train, predictors]
y_train = data.loc[train, "cause_payment_latency"].astype(int)

X_test = data.loc[test, predictors]

imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train)
X_test_imp = imputer.transform(X_test)

model = RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train_imp, y_train)

importance = pd.Series(
    model.feature_importances_,
    index=predictors
).sort_values(ascending=False)

print("\nTOP 15 PAYMENT LATENCY FEATURES")
print(importance.head(15).to_string())

# Compare telemetry values in training positives and EXP019.
top_features = importance.head(15).index

comparison = pd.DataFrame({
    "training_payment_latency_median":
        data.loc[positive_train, top_features].median(),
    "EXP019_median":
        data.loc[test, top_features].median(),
})

comparison["absolute_difference"] = (
    comparison["training_payment_latency_median"]
    - comparison["EXP019_median"]
).abs()

print("\nFEATURE COMPARISON")
print(comparison.sort_values(
    "absolute_difference", ascending=False
).to_string())

print("\nTraining Payment latency trials:", positive_train.sum())
print("EXP019 test trials:", test.sum())
