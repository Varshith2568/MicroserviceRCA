
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

path = (
    ROOT / "experiments/eight_scenario_aggregate_v1"
    / "out_of_scenario_predictions.csv"
)

data = pd.read_csv(path)

payment = data[
    (data["service"] == "payment")
    & (data["variant"] == "local")
]

for group, subset in [
    ("ALL", payment),
    ("SINGLE-FAULT", payment[payment["root_cause_count"] == 1]),
    ("MULTI-FAULT", payment[payment["root_cause_count"] >= 2]),
]:

    print("\n" + "=" * 70)
    print("PAYMENT:", group)
    print("=" * 70)

    for cause, rows in subset.groupby("cause"):

        actual = rows["actual"]
        predicted = rows["predicted"]

        tp = ((actual == 1) & (predicted == 1)).sum()
        fp = ((actual == 0) & (predicted == 1)).sum()
        fn = ((actual == 1) & (predicted == 0)).sum()
        tn = ((actual == 0) & (predicted == 0)).sum()

        recall = tp / (tp + fn) if tp + fn else 0
        specificity = tn / (tn + fp) if tn + fp else 0

        print(
            f"\n{cause}"
            f"\n  Actual positives: {int(actual.sum())}"
            f"\n  Predicted positives: {int(predicted.sum())}"
            f"\n  TP={tp}, FP={fp}, FN={fn}, TN={tn}"
            f"\n  Recall={recall:.4f}"
            f"\n  Specificity={specificity:.4f}"
        )

print("\nDiagnostic completed.")
