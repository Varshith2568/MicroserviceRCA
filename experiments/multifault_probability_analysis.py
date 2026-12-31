
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.multioutput import MultiOutputClassifier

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
    labels, on="trial_id", validate="one_to_one"
)

causes = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]

excluded = ["trial_id", "split", "scenario_id"]

predictors = [
    c for c in features.columns
    if c not in excluded
    and not c.startswith("quality_")
    and not c.startswith("available_quality_")
]

results = []

for scenario in ["EXP016", "EXP017", "EXP018", "EXP019"]:

    train = data["scenario_id"] != scenario
    test = data["scenario_id"] == scenario

    X_train = data.loc[train, predictors]
    X_test = data.loc[test, predictors]

    y_train = data.loc[train, causes].astype(int)
    y_test = data.loc[test, causes].astype(int)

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

    print("\n" + "=" * 75)
    print("HELD-OUT SCENARIO:", scenario)
    print("=" * 75)

    for i, cause in enumerate(causes):

        estimator = model.estimators_[i]
        probabilities = estimator.predict_proba(X_test)

        class_one_index = list(estimator.classes_).index(1)
        positive_probabilities = probabilities[:, class_one_index]

        actual = y_test[cause].to_numpy()
        positive_scores = positive_probabilities[actual == 1]
        negative_scores = positive_probabilities[actual == 0]

        predicted_count = int((positive_probabilities >= 0.5).sum())

        if len(positive_scores):
            pos_mean = positive_scores.mean()
            pos_min = positive_scores.min()
            pos_max = positive_scores.max()
            above_30 = int((positive_scores >= 0.3).sum())
            above_50 = int((positive_scores >= 0.5).sum())
        else:
            pos_mean = pos_min = pos_max = np.nan
            above_30 = above_50 = 0

        neg_mean = (
            negative_scores.mean() if len(negative_scores) else np.nan
        )

        print(f"\n{cause}")
        print("Actual positives:", int(actual.sum()))
        print("Predicted positives at 0.5:", predicted_count)
        print("Mean probability on actual positives:", round(pos_mean, 4) if pd.notna(pos_mean) else "N/A")
        print("Min / Max positive probability:", round(pos_min, 4) if pd.notna(pos_min) else "N/A", "/", round(pos_max, 4) if pd.notna(pos_max) else "N/A")
        print("Actual positives scoring >= 0.3:", above_30)
        print("Actual positives scoring >= 0.5:", above_50)
        print("Mean probability on actual negatives:", round(neg_mean, 4) if pd.notna(neg_mean) else "N/A")

        results.append({
            "scenario": scenario,
            "cause": cause,
            "actual_positives": int(actual.sum()),
            "predicted_positives_at_0.5": predicted_count,
            "positive_probability_mean": pos_mean,
            "positive_probability_min": pos_min,
            "positive_probability_max": pos_max,
            "positive_count_at_0.3": above_30,
            "positive_count_at_0.5": above_50,
            "negative_probability_mean": neg_mean,
        })

output = ROOT / "experiments/multifault_probability_analysis_v1"
output.mkdir(parents=True, exist_ok=True)

pd.DataFrame(results).to_csv(
    output / "probability_analysis.csv",
    index=False
)

print("\nSaved:", output)

