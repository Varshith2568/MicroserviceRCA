from pathlib import Path
import json


SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "trial-v2.schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text())
REQUIRED = set(SCHEMA["required"])


def validate_record(record):
    """Validate core trial invariants without third-party packages or data access."""
    errors = []
    missing = REQUIRED.difference(record)
    errors.extend(f"missing required field: {field}" for field in sorted(missing))
    if missing:
        return errors

    if record["schema_version"] != "trial-v2":
        errors.append("schema_version must be trial-v2")
    for field in ("campaign_id", "run_id", "trial_id", "scenario_id", "scenario_version"):
        if not isinstance(record[field], str) or not record[field].strip():
            errors.append(f"{field} must be a non-empty string")
    if not isinstance(record["repetition"], int) or record["repetition"] < 1:
        errors.append("repetition must be a positive integer")
    if not isinstance(record["injected_causes"], list):
        errors.append("injected_causes must be a list")
    else:
        for index, cause in enumerate(record["injected_causes"]):
            if not isinstance(cause, dict) or not cause.get("service") or not cause.get("fault_type"):
                errors.append(f"injected_causes[{index}] must include service and fault_type")
    if not isinstance(record["is_valid"], bool):
        errors.append("is_valid must be boolean")
    if not isinstance(record["exclusion_reasons"], list):
        errors.append("exclusion_reasons must be a list")
    elif record["is_valid"] is False and not record["exclusion_reasons"]:
        errors.append("invalid trial requires at least one exclusion reason")
    if not isinstance(record["telemetry_quality"], dict):
        errors.append("telemetry_quality must be an object")
    elif not isinstance(record["telemetry_quality"].get("complete"), bool):
        errors.append("telemetry_quality.complete must be boolean")
    return errors
