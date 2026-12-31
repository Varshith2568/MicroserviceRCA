import json
import unittest
from pathlib import Path

from validation import validate_record


ROOT = Path(__file__).resolve().parents[1]


def valid_synthetic_record():
    return {
        "schema_version": "trial-v2",
        "campaign_id": "synthetic-campaign",
        "run_id": "synthetic-run",
        "trial_id": "synthetic-trial",
        "scenario_id": "BASE-01",
        "scenario_version": "scenario-matrix-v1",
        "scenario_name": "synthetic baseline",
        "repetition": 1,
        "trial_order": 1,
        "trial_start_utc": "2026-01-01T00:00:00Z",
        "warmup_start_utc": None,
        "measurement_start_utc": "2026-01-01T00:01:00Z",
        "measurement_end_utc": "2026-01-01T00:02:00Z",
        "collection_end_utc": None,
        "injected_causes": [],
        "fault_parameters": {},
        "expected_service_reachability": {
            "order": {"state": "reached", "min_requests": 10},
            "inventory": {"state": "reached", "min_requests": 10},
            "payment": {"state": "reached", "min_requests": 10},
        },
        "expected_telemetry": {s: {"required_metrics": ["request_count", "http_request_count", "avg_latency_s", "error_count", "error_ratio"], "intentionally_impaired": []}
                               for s in ("order", "inventory", "payment")},
        "service_timeouts_s": {"order_to_inventory": 3, "order_to_payment": 3, "collector_client": 10},
        "expected_order_status_codes": {"allowed": [200], "required": [], "min_attempts": 10,
                                         "min_responses": 10, "max_client_timeout_fraction": 0.1},
        "expected_downstream_statuses": {"inventory": ["200"], "payment": ["200"]},
        "expected_service_status_classes": {"inventory": [2], "payment": [2]},
        "expected_service_failure_rates": {"inventory": 0, "payment": 0},
        "traffic": {"profile_id": "mock", "planned_duration_s": 60, "target_rate_rps": 1, "client_timeout_s": 2},
        "request_outcomes": {},
        "telemetry": {},
        "telemetry_quality": {"complete": True, "scrape_coverage_ratio": 1, "missing_metrics": [], "query_status": {}},
        "is_valid": True,
        "exclusion_reasons": [],
        "reset_verified": True,
        "seeds": {"scenario_order": 3, "fault": 4, "traffic": 5},
        "provenance": {},
        "environment": {"host_os": "synthetic"},
    }


class TrialSchemaTests(unittest.TestCase):
    def test_schema_document_is_valid_json(self):
        schema = json.loads((ROOT / "schemas/trial-v2.schema.json").read_text())
        self.assertEqual(schema["properties"]["schema_version"]["const"], "trial-v2")

    def test_scrape_coverage_schema_rejects_values_above_one(self):
        schema = json.loads((ROOT / "schemas/trial-v2.schema.json").read_text())
        coverage = schema["properties"]["telemetry_quality"]["properties"]["scrape_coverage_by_service"]
        self.assertEqual(coverage["additionalProperties"]["maximum"], 1)

    def test_synthetic_record_passes_contract_validator(self):
        errors = validate_record(valid_synthetic_record())
        self.assertEqual(errors, [])

    def test_missing_identifier_is_rejected(self):
        record = valid_synthetic_record()
        del record["trial_id"]
        self.assertIn("missing required field: trial_id", validate_record(record))

    def test_multiple_causes_are_supported(self):
        record = valid_synthetic_record()
        record["injected_causes"] = [
            {"service": "inventory", "fault_type": "latency"},
            {"service": "payment", "fault_type": "intermittent_error"},
        ]
        self.assertEqual(validate_record(record), [])

    def test_invalid_trial_requires_exclusion_reason(self):
        record = valid_synthetic_record()
        record["is_valid"] = False
        self.assertTrue(validate_record(record))


if __name__ == "__main__":
    unittest.main()
