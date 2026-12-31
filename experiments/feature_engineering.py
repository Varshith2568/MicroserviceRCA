import csv
import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_DIR = ROOT / "datasets" / "full_campaign_20261217_01"
SOURCE_FILE = CAMPAIGN_DIR / "valid_trials.csv"
MANIFEST_FILE = CAMPAIGN_DIR / "manifest.json"

FEATURE_FILE = ROOT / "datasets" / "rca_features_v1.csv"
LABEL_FILE = ROOT / "datasets" / "rca_labels_v1.csv"
DICTIONARY_FILE = ROOT / "docs" / "data_dictionary.md"


def load_json(value):
    return json.loads(value) if value else {}


def safe_name(value):
    return re.sub(
        r"[^a-zA-Z0-9_]+", "_", str(value)
    ).strip("_").lower()


def flatten_numeric(data, prefix=""):
    result = {}
    if not isinstance(data, dict):
        return result

    for key, value in data.items():
        name = f"{prefix}_{safe_name(key)}" if prefix else safe_name(key)

        if isinstance(value, dict):
            result.update(flatten_numeric(value, name))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            result[name] = value

    return result


def add_http_status_zeros(data, prefix=""):
    """
    Add zero for absent HTTP status codes only when the
    enclosing HTTP outcome was observed.

    Does not convert unavailable service telemetry to zero.
    """
    result = {}

    if not isinstance(data, dict):
        return result

    for key, value in data.items():
        name = f"{prefix}_{safe_name(key)}" if prefix else safe_name(key)

        if isinstance(value, dict):
            result.update(add_http_status_zeros(value, name))

            if key == "http_status_codes":
                parent = data
                observed = (
                    parent.get("responses_received", 0) is not None
                    and parent.get("attempted", 0) is not None
                )

                if observed:
                    status_prefix = name
                    for code in ("200", "201", "202", "204",
                                 "301", "302", "400", "401",
                                 "403", "404", "429", "500",
                                 "502", "503", "504"):
                        feature_name = f"{status_prefix}_{code}"
                        result.setdefault(feature_name, 0)

        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            result[name] = value

    return result


def main():
    with SOURCE_FILE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))

    run_ids = manifest["run_ids"]
    run_splits = manifest["run_splits"]

    run_id_to_split = {
        run_id: run_splits[run_number]
        for run_number, run_id in run_ids.items()
    }

    if len(rows) != 400:
        raise ValueError(f"Expected 400 rows, got {len(rows)}")

    if len({r["trial_id"] for r in rows}) != 400:
        raise ValueError("Duplicate trial IDs")

    feature_records = []
    label_records = []
    feature_columns = set()
    label_columns = set()
    split_counts = Counter()

    for row in rows:
        trial_id = row["trial_id"]
        split = run_id_to_split.get(row["run_id"])

        if split not in ("train", "test"):
            raise ValueError(f"Invalid split for {trial_id}: {split}")

        split_counts[split] += 1

        telemetry = load_json(row["telemetry"])
        outcomes = load_json(row["request_outcomes"])
        causes = load_json(row["injected_causes"])
        quality = load_json(row["telemetry_quality"])

        features = {}

        # Service telemetry: preserve unavailable values.
        for service, metrics in telemetry.items():
            features.update(flatten_numeric(metrics, service))

        # Client-observed request outcomes.
        features.update(flatten_numeric(outcomes, "outcome"))

        # Add zero counts for absent HTTP status codes only
        # where the corresponding HTTP outcome was observed.
        features.update(add_http_status_zeros(outcomes, "outcome"))

        # Explicit service reachability indicators.
        reachability = quality.get("service_reachability", {})

        for service in ("order", "payment", "inventory"):
            state = reachability.get(service)
            if state is not None:
                features[f"quality_{service}_reached"] = int(
                    state == "reached"
                )

        impairment = quality.get("impairment_condition")
        impairment_kind = (
            impairment.get("kind", "unknown")
            if isinstance(impairment, dict)
            else "none"
        )

        # Quality indicators are explicit predictors.
        # Evaluate separately from the service-only RCA model.
        features["quality_metric_masked"] = int(
            impairment_kind == "mask_metric_family"
        )
        features["quality_stale_snapshot"] = int(
            impairment_kind == "stale_snapshot"
        )

        feature_records.append({
            "trial_id": trial_id,
            "split": split,
            "features": features
        })

        feature_columns.update(features.keys())

        # Ground-truth labels remain in a separate file.
        labels = {
            "trial_id": trial_id,
            "split": split,
            "has_injected_fault": int(bool(causes)),
            "root_cause_count": len(causes),
            "telemetry_impaired": int(impairment_kind != "none"),
            "impairment_mask_metric_family": int(
                impairment_kind == "mask_metric_family"
            ),
            "impairment_stale_snapshot": int(
                impairment_kind == "stale_snapshot"
            )
        }

        for cause in causes:
            service = safe_name(cause.get("service", "unknown"))
            fault_type = safe_name(cause.get("fault_type", "unknown"))
            labels[f"cause_{service}_{fault_type}"] = 1

        label_records.append(labels)
        label_columns.update(labels.keys())

    if split_counts != {"train": 300, "test": 100}:
        raise ValueError(f"Unexpected split counts: {split_counts}")

    feature_columns = sorted(feature_columns)
    label_columns = sorted(label_columns)

    final_feature_columns = (
        ["trial_id", "split"]
        + feature_columns
        + [f"available_{name}" for name in feature_columns]
    )

    output_features = []

    for record in feature_records:
        output = {
            "trial_id": record["trial_id"],
            "split": record["split"]
        }

        for name in feature_columns:
            value = record["features"].get(name)

            # Missing remains blank; zero remains zero.
            output[name] = "" if value is None else value
            output[f"available_{name}"] = int(value is not None)

        output_features.append(output)

    output_labels = []

    for record in label_records:
        output_labels.append({
            name: record.get(name, 0)
            for name in label_columns
        })

    ROOT.joinpath("datasets").mkdir(exist_ok=True)
    ROOT.joinpath("docs").mkdir(exist_ok=True)

    with FEATURE_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=final_feature_columns)
        writer.writeheader()
        writer.writerows(output_features)

    with LABEL_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=label_columns)
        writer.writeheader()
        writer.writerows(output_labels)

    dictionary = [
        "# RCA Dataset Data Dictionary",
        "",
        "## Source",
        "- 400 valid campaign records.",
        "- Original campaign files are not modified.",
        "- Train/test assignment comes from the campaign manifest.",
        "",
        "## Predictor dataset",
        "- trial_id: joining identifier; never a model input.",
        "- split: data partition; never a model input.",
        "- Numeric service telemetry and client-observed outcomes.",
        "- Absent HTTP status codes are zero only when the",
        "  corresponding HTTP outcome was observed.",
        "- Unavailable telemetry remains blank.",
        "- available_* indicates whether each predictor exists.",
        "- quality_* indicators describe telemetry quality/reachability.",
        "- Compare models with and without quality indicators.",
        "",
        "## Label dataset",
        "- has_injected_fault: whether a fault was injected.",
        "- root_cause_count: number of injected causes.",
        "- cause_*: multi-label service/fault indicators.",
        "- telemetry_impaired: whether telemetry was impaired.",
        "- impairment_*: impairment-type labels.",
        "",
        "## Leakage precautions",
        "- Never use labels as predictors.",
        "- Never use trial_id or split as predictors.",
        "- Fit imputation and preprocessing on training data only.",
        "- Keep the test partition locked during model development.",
        "",
        "## Known limitations",
        "- Stale telemetry values remain observed but may not",
        "  represent current service behaviour.",
        "- Run-based split has one held-out test run.",
        "- Campaign reset independence was not verified.",
        ""
    ]

    DICTIONARY_FILE.write_text(
        "\n".join(dictionary), encoding="utf-8"
    )

    print("FEATURE ENGINEERING COMPLETED")
    print("Records:", len(output_features))
    print("Train/test:", dict(split_counts))
    print("Predictor count:", len(feature_columns))
    print("Feature CSV columns:", len(final_feature_columns))
    print("Label CSV columns:", len(label_columns))
    print("Fault cause entries:", sum(
        int(r.get("root_cause_count", 0))
        for r in output_labels
    ))
    print("Files regenerated:")
    print(FEATURE_FILE)
    print(LABEL_FILE)
    print(DICTIONARY_FILE)


if __name__ == "__main__":
    main()
