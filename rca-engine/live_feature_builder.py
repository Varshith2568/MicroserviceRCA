
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "rca-engine" / "artifacts" / "model_v2" / "six_cause_model_bundle_v2.joblib"

HTTP_STATUS_CODES = (
    "200", "201", "202", "204",
    "301", "302", "400", "401",
    "403", "404", "429", "500",
    "502", "503", "504",
)


def safe_name(value: Any) -> str:
    return re.sub(
        r"[^a-zA-Z0-9_]+", "_", str(value)
    ).strip("_").lower()


def flatten_numeric(data: dict, prefix: str = "") -> dict:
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


def add_http_status_zeros(data: dict, prefix: str = "") -> dict:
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
                    for code in HTTP_STATUS_CODES:
                        result.setdefault(f"{name}_{code}", 0)

        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            result[name] = value

    return result


def build_feature_row(
    telemetry: dict,
    request_outcomes: dict,
    feature_columns: list[str],
) -> pd.DataFrame:

    features = {}

    # 1. Flatten service telemetry.
    for service, metrics in telemetry.items():

        # No requests means telemetry is not applicable.
        if (
            isinstance(metrics, dict)
            and metrics.get("request_count") == 0
        ):
            metrics = {
                metric: None for metric in metrics
            }

        features.update(flatten_numeric(metrics, service))

    # 2. Flatten client-observed request outcomes.
    features.update(flatten_numeric(request_outcomes, "outcome"))

    # 3. Add zero counts for absent HTTP status codes
    #    only when the corresponding outcome was observed.
    features.update(
        add_http_status_zeros(request_outcomes, "outcome")
    )

    # 4. Separate original predictors from availability indicators.
    base_columns = [
        name for name in feature_columns
        if not name.startswith("available_")
    ]

    expected_available = {
        f"available_{name}" for name in base_columns
    }

    actual_available = {
        name for name in feature_columns
        if name.startswith("available_")
    }

    if expected_available != actual_available:
        raise ValueError(
            "Model bundle has an inconsistent availability schema."
        )

    # 5. Reject unexpected features, but allow missing expected features.
    #    Missing expected features remain None, matching training behavior.
    unexpected = sorted(set(features) - set(base_columns))

    if unexpected:
        raise ValueError(
            f"Unexpected original features: {unexpected}"
        )

    # 6. Construct original features and availability indicators.
    values = {}

    for name in base_columns:
        value = features.get(name)

        values[name] = value
        values[f"available_{name}"] = int(value is not None)

    # 7. Restore the exact model feature order.
    return pd.DataFrame(
        [{name: values[name] for name in feature_columns}],
        columns=feature_columns,
    )


def load_model_bundle():
    return joblib.load(MODEL_PATH)


def predict(telemetry: dict, request_outcomes: dict) -> dict:
    bundle = load_model_bundle()

    X = build_feature_row(
        telemetry,
        request_outcomes,
        bundle["feature_columns"],
    )

    predictions = {}

    for cause, components in bundle["models"].items():
        model = components["model"]
        imputer = components["imputer"]
        threshold = components["threshold"]

        transformed = imputer.transform(X)

        probability = float(
            model.predict_proba(transformed)[0][1]
        )

        predictions[cause] = {
            "probability": probability,
            "threshold": float(threshold),
            "predicted": probability >= threshold,
        }

    return predictions
