from typing import Any

def extract_service_metrics(telemetry: dict) -> dict:

    service_metrics = {}

    for service, metrics in telemetry.items():

        if not isinstance(metrics, dict):
            continue

        service_metrics[service] = {}

        for metric, value in metrics.items():

            if isinstance(value, (int, float)) and not isinstance(value, bool):
                service_metrics[service][metric] = value

    return service_metrics


def extract_prediction_summary(predictions: dict) -> dict:

    cause_predictions = predictions.get("cause_predictions", {})

    if not isinstance(cause_predictions, dict):
        raise ValueError("Invalid cause_predictions structure.")

    summary = {}

    for cause, result in cause_predictions.items():

        summary[cause] = {
            "probability": result["probability"],
            "threshold": result["threshold"],
            "detected": result["detected"],
            "decision": result.get("decision", "detected" if result["detected"] else "not_detected"),
            "evidence": result.get("evidence"),
        }

    return {
        "model_name": predictions.get("model_name"),
        "detected_causes": predictions.get("detected_causes", []),
        "cause_predictions": summary,
        "evidence_status": predictions.get("evidence_status"),
        "insufficient_evidence_causes": predictions.get("insufficient_evidence_causes", []),
    }


def extract_quality_summary(telemetry_quality: dict) -> dict:

    return {
        "complete": telemetry_quality.get("complete"),
        "missing_metrics": telemetry_quality.get("missing_metrics", []),
        "scrape_coverage_ratio": telemetry_quality.get(
            "scrape_coverage_ratio"
        ),
        "service_reachability": telemetry_quality.get(
            "service_reachability", {}
        ),
        "target_up_by_service": telemetry_quality.get(
            "target_up_by_service", {}
        ),
        "sample_age_by_service": telemetry_quality.get(
            "sample_age_by_service", {}
        ),
    }


def summarize_single_outcome(outcome: dict) -> dict:

    if not isinstance(outcome, dict):
        return {}

    fields = [
        "attempted",
        "responses_received",
        "http_2xx",
        "http_3xx",
        "http_4xx",
        "http_5xx",
        "other_status",
        "client_errors",
        "client_timeouts",
    ]

    summary = {}

    for field in fields:
        value = outcome.get(field)

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            summary[field] = value

    status_codes = outcome.get("http_status_codes")

    if isinstance(status_codes, dict):
        summary["http_status_codes"] = {
            str(code): count
            for code, count in status_codes.items()
            if isinstance(count, (int, float))
            and not isinstance(count, bool)
        }

    return summary   

def extract_request_summary(request_outcomes: dict) -> dict:

    summary = {}

    for service, outcome in request_outcomes.items():

        if not isinstance(outcome, dict):
            continue

        service_summary = summarize_single_outcome(outcome)

        downstream = outcome.get("downstream_outcomes")

        if isinstance(downstream, dict):

            service_summary["downstream_outcomes"] = {}

            for downstream_service, downstream_outcome in downstream.items():

                service_summary["downstream_outcomes"][downstream_service] = (
                    summarize_single_outcome(downstream_outcome)
                )

        summary[service] = service_summary

    return summary 


def build_evidence(
    telemetry: dict,
    request_outcomes: dict,
    predictions: dict,
    telemetry_quality: dict | None = None,
) -> dict:

    if not isinstance(telemetry, dict):
        raise TypeError("Telemetry must be a dictionary.")

    if not isinstance(request_outcomes, dict):
        raise TypeError("Request outcomes must be a dictionary.")

    if not isinstance(predictions, dict):
        raise TypeError("Predictions must be a dictionary.")

    if telemetry_quality is not None and not isinstance(telemetry_quality, dict):
        raise TypeError("Telemetry quality must be a dictionary.")

    return {
        "telemetry": telemetry,
        "service_metrics": extract_service_metrics(telemetry),
        "request_outcomes": extract_request_summary(request_outcomes),
        "predictions": extract_prediction_summary(predictions),
        "telemetry_quality": extract_quality_summary(telemetry_quality or {}),
    }