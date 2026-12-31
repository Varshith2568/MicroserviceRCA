
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.multioutput import MultiOutputClassifier

ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = ROOT / "datasets/rca_features_v1.csv"
LABEL_FILE = ROOT / "datasets/rca_labels_v1.csv"
TRIAL_FILE = (
    ROOT / "datasets/full_campaign_20261217_01/valid_trials.csv"
)

TEST_SCENARIO = "EXP019"

CAUSE_COLUMNS = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]

features = pd.read_csv(FEATURE_FILE)
labels = pd.read_csv(LABEL_FILE)

metadata = pd.read_csv(
    TRIAL_FILE,
    usecols=["trial_id", "scenario_id"]
)

features = features.merge(
    metadata,
    on="trial_id",
    how="left",
    validate="one_to_one"
)

data = features.merge(
    labels[["trial_id"] + CAUSE_COLUMNS],
    on="trial_id",
    validate="one_to_one"
)

excluded = [
    "trial_id",
    "split",
    "scenario_id",
]

predictors = [
    c for c in features.columns
    if c not in excluded
    and not c.startswith("quality_")
    and not c.startswith("available_quality_")
]

train = data["scenario_id"] != TEST_SCENARIO
test = data["scenario_id"] == TEST_SCENARIO

X_train = data.loc[train, predictors]
X_test = data.loc[test, predictors]

y_train = data.loc[train, CAUSE_COLUMNS].astype(int)
y_test = data.loc[test, CAUSE_COLUMNS].astype(int)

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

model = MultiOutputClassifier(
    RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
)

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)

print("\nEXP019 PROBABILITY DIAGNOSTIC")

for index, cause in enumerate(CAUSE_COLUMNS):

    # Probability of class 1 for this output.
    classes = model.estimators_[index].classes_
    positive_index = list(classes).index(1)

    positive_probabilities = probabilities[index][:, positive_index]

    print(f"\n{cause}")
    print("Actual positive trials:", int(y_test[cause].sum()))
    print(
        "Average predicted probability:",
        round(float(positive_probabilities.mean()), 4)
    )
    print(
        "Minimum probability:",
        round(float(positive_probabilities.min()), 4)
    )
    print(
        "Maximum probability:",
        round(float(positive_probabilities.max()), 4)
    )
    print(
        "Predictions above 0.5:",
        int((positive_probabilities >= 0.5).sum())
    )
    print(
        "Predictions above 0.3:",
        int((positive_probabilities >= 0.3).sum())
    )
