"""Conservative, observation-only RCA decision gate.

No ground truth, injector configuration, health-mode flags or model probabilities
are used to decide whether evidence is available. A service that was never
observed cannot be declared healthy. This gate does not calibrate confidence.
"""
from copy import deepcopy
from math import isfinite

SERVICES = ("inventory", "payment")
FAULTS = ("error", "intermittent_error", "latency")


def _number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isfinite(value) and value >= 0:
            return value
    return None


def _dict(value):
    return value if isinstance(value, dict) else {}


def assess_evidence(telemetry, request_outcomes):
    """Return per-label coverage and a reason, using actual observed outcomes."""
    downstream = _dict(_dict(_dict(request_outcomes).get("order")).get("downstream_outcomes"))
    results = {}
    for service in SERVICES:
        outcome = _dict(downstream.get(service))
        metrics = _dict(_dict(telemetry).get(service))
        attempted = _number(outcome.get("attempted"))
        responses = _number(outcome.get("responses_received"))
        errors = _number(outcome.get("http_5xx"))
        timeouts = _number(outcome.get("client_timeouts"))
        latency = _number(metrics.get("avg_latency_s"))
        valid_counts = (attempted is not None and responses is not None
                        and responses <= attempted
                        and (timeouts is None or responses + timeouts <= attempted))
        for fault in FAULTS:
            if not valid_counts:
                reason = "missing_or_inconsistent_outcome_counts"
            elif attempted == 0:
                reason = "no_downstream_attempts"
            elif fault == "latency":
                # An observed timeout is positive latency evidence even with no HTTP response.
                reason = None if (timeouts is not None and timeouts > 0) or (responses > 0 and latency is not None) else "no_latency_observation"
            elif responses == 0:
                reason = "no_http_responses"
            elif errors is None or errors > responses:
                reason = "missing_or_inconsistent_error_count"
            else:
                reason = None
            results[f"cause_{service}_{fault}"] = {
                "sufficient": reason is None, "reason": reason,
                "attempted": attempted, "responses_received": responses,
            }
    return results


def apply_evidence_policy(predictions, telemetry, request_outcomes):
    """Keep model scores for audit, suppress unsupported binary decisions."""
    result = deepcopy(predictions)
    coverage = assess_evidence(telemetry, request_outcomes)
    for cause, score in result["cause_predictions"].items():
        observed = coverage.get(cause, {"sufficient": False, "reason": "unsupported_cause"})
        score["raw_detected"] = bool(score["detected"])
        score["evidence"] = observed
        if not observed["sufficient"]:
            score["detected"] = False  # excluded from detected_causes, NOT a healthy decision
            score["decision"] = "insufficient_evidence"
        else:
            score["decision"] = "detected" if score["detected"] else "not_detected"
    result["detected_causes"] = [c for c, s in result["cause_predictions"].items() if s["decision"] == "detected"]
    result["insufficient_evidence_causes"] = [c for c, s in result["cause_predictions"].items() if s["decision"] == "insufficient_evidence"]
    result["evidence_status"] = "insufficient_evidence" if result["insufficient_evidence_causes"] else "observed"
    return result


def limited_explanation(predictions):
    """Deterministic explanation when some causes are unobservable."""
    detected = predictions["detected_causes"]
    unknown = predictions["insufficient_evidence_causes"]
    lines = ["### Observed model decisions",
             ", ".join(detected) if detected else "No supported cause crossed its detection threshold.",
             "### Insufficient evidence",
             *[f"- {c}: {predictions['cause_predictions'][c]['evidence']['reason'].replace('_', ' ')}." for c in unknown],
             "An unobservable cause is neither confirmed nor ruled out. Inspect downstream reachability and collect additional independent observations before deciding."]
    return "\n".join(lines)
