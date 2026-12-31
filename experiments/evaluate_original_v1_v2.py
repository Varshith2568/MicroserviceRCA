import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments/original_v1_v2_comparison"

CAUSES = [
    "cause_inventory_error",
    "cause_inventory_intermittent_error",
    "cause_inventory_latency",
    "cause_payment_error",
    "cause_payment_intermittent_error",
    "cause_payment_latency",
]

def predict(bundle, X):
    result = []

    for cause in CAUSES:
        item = bundle["models"][cause]
        transformed = item["imputer"].transform(X)
        model = item["model"]
        positive_index = list(model.classes_).index(1)

        probabilities = model.predict_proba(transformed)[:, positive_index]
        result.append((probabilities >= item["threshold"]).astype(int))

    return np.column_stack(result)


def metrics(y, pred):
    return {
        "exact_match": float(accuracy_score(y, pred)),
        "micro_precision": float(
            precision_score(y, pred, average="micro", zero_division=0)
        ),
        "micro_recall": float(
            recall_score(y, pred, average="micro", zero_division=0)
        ),
        "micro_f1": float(
            f1_score(y, pred, average="micro", zero_division=0)
        ),
        "per_cause": {
            cause: {
                "support": int(y[:, i].sum()),
                "TP": int(((y[:, i] == 1) & (pred[:, i] == 1)).sum()),
                "FP": int(((y[:, i] == 0) & (pred[:, i] == 1)).sum()),
                "FN": int(((y[:, i] == 1) & (pred[:, i] == 0)).sum()),
                "precision": float(
                    precision_score(y[:, i], pred[:, i], zero_division=0)
                ),
                "recall": float(
                    recall_score(y[:, i], pred[:, i], zero_division=0)
                ),
                "f1": float(
                    f1_score(y[:, i], pred[:, i], zero_division=0)
                ),
            }
            for i, cause in enumerate(CAUSES)
        },
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")

    features = pd.read_csv(ROOT / "datasets/rca_features_v1.csv")
    labels = pd.read_csv(ROOT / "datasets/rca_labels_v1.csv")

    test = features[features["split"] == "test"].copy()

    if len(test) != 100:
        raise ValueError(f"Expected 100 test records, got {len(test)}")

    test = test.merge(
        labels[["trial_id"] + CAUSES],
        on="trial_id",
        validate="one_to_one",
    )

    v1 = joblib.load(
        ROOT / "rca-engine/artifacts/six_cause_model_bundle.joblib"
    )
    v2 = joblib.load(
        ROOT / "rca-engine/artifacts/model_v2/six_cause_model_bundle_v2.joblib"
    )

    columns = v1["feature_columns"]

    if columns != v2["feature_columns"]:
        raise ValueError("V1 and V2 feature schemas differ.")

    X = test[columns].apply(pd.to_numeric, errors="coerce")
    y = test[CAUSES].to_numpy(dtype=int)

    p1 = predict(v1, X)
    p2 = predict(v2, X)

    results = {
        "test_trials": len(test),
        "features": len(columns),
        "V1": metrics(y, p1),
        "V2": metrics(y, p2),
        "note": "Original 100-trial test set; excluded from V1 and V2 training and calibration."
    }

    OUTPUT.mkdir(parents=True)

    (OUTPUT / "summary.json").write_text(
        json.dumps(results, indent=2)
    )

    print("\n===== ORIGINAL 100-TRIAL TEST: V1 vs V2 =====")

    for name in ["V1", "V2"]:
        m = results[name]
        print(f"\n{name}")
        print("Exact match:", round(m["exact_match"], 4))
        print("Micro precision:", round(m["micro_precision"], 4))
        print("Micro recall:", round(m["micro_recall"], 4))
        print("Micro F1:", round(m["micro_f1"], 4))

    print("\nPer-cause comparison:")
    for cause in CAUSES:
        a = results["V1"]["per_cause"][cause]
        b = results["V2"]["per_cause"][cause]
        print(
            cause,
            f"V1 F1={a['f1']:.4f}, V2 F1={b['f1']:.4f}",
            f"V1 TP/FP/FN={a['TP']}/{a['FP']}/{a['FN']}",
            f"V2 TP/FP/FN={b['TP']}/{b['FP']}/{b['FN']}",
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
