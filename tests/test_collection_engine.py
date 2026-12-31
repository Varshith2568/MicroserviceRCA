import json
import tempfile
import unittest
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from experiments import collect_metrics as collector


def record_template():
    queries = collector.endpoint_queries(40)
    values = {}
    for service in ("order", "payment", "inventory"):
        for metric, value in (("request_count", 20.0), ("http_request_count", 20.0), ("avg_latency_s", 0.01),
                              ("error_count", 0.0), ("error_ratio", 0.0)):
            values[f"telemetry.{service}.{metric}"] = value
        values[f"quality.{service}.scrapes"] = 8.0
        values[f"quality.{service}.sample_age_s"] = 1.0
        values[f"quality.{service}.target_up"] = 1.0
    telemetry = {s: {m: values[f"telemetry.{s}.{m}"] for m in
                 ("request_count", "http_request_count", "avg_latency_s", "error_count", "error_ratio")}
                 for s in ("order", "payment", "inventory")}
    return {
        "provenance": {"measurement_end_epoch": 1000.0, "fault_configuration_verified": True},
        "telemetry": telemetry,
        "request_outcomes": {s: {"attempted": 20, "responses_received": 20, "client_timeouts": 0,
            "client_errors": 0, "http_2xx": 20, "http_3xx": 0, "http_4xx": 0,
            "http_5xx": 0, "other_status": 0} for s in ("order", "payment", "inventory")},
        "telemetry_quality": {"query_status": {name: "success" for name in queries},
                              "scrape_coverage_ratio": 1.0, "latest_sample_timestamp": 999.0,
                              "sample_age_by_service": {s: 1.0 for s in ("order", "payment", "inventory")},
                              "target_up_by_service": {s: 1.0 for s in ("order", "payment", "inventory")}},
    }


def prometheus_targets(epoch, *, inventory_health="up", inventory_error=""):
    last_scrape = datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")
    targets = []
    for service in ("order", "payment", "inventory"):
        targets.append({"labels": {"job": service},
            "health": inventory_health if service == "inventory" else "up",
            "lastError": inventory_error if service == "inventory" else "", "lastScrape": last_scrape})
    return {"status": "success", "data": {"activeTargets": targets}}


def execute_trial_with_target_opener(opener, *, health_results=None, target_timeout=20,
                                    readiness_monotonic=time.monotonic, readiness_sleep=None):
    scenario = next(collector.normalize_scenario(item) for item in
        json.loads(collector.DEFAULT_SCENARIOS.read_text()) if item["experiment_id"] == "EXP010")
    epoch = time.time()
    traffic = Mock(return_value={"actual_duration_s": 1.0, "achieved_rate_rps": 1.0,
        "traffic_start_epoch": epoch, "traffic_end_epoch": epoch + 1,
        "by_endpoint": {"order": {"attempted": 20, "responses_received": 20,
            "client_timeouts": 0, "client_errors": 0, "http_2xx": 3, "http_3xx": 0,
            "http_4xx": 0, "http_5xx": 17, "other_status": 0,
            "http_status_codes": {"200": 3, "502": 17}}},
        "downstream_outcomes": {"inventory": {"attempted": 20, "responses_received": 20,
            "client_timeouts": 0, "client_errors": 0, "http_2xx": 6, "http_3xx": 0,
            "http_4xx": 0, "http_5xx": 14, "other_status": 0,
            "http_status_codes": {"200": 6, "503": 14}},
            "payment": {"attempted": 6, "responses_received": 6, "client_timeouts": 0,
                "client_errors": 0, "http_2xx": 6, "http_3xx": 0, "http_4xx": 0,
                "http_5xx": 0, "other_status": 0, "http_status_codes": {"200": 6}}}})
    def collect(evaluation_time, *, queries, **_kwargs):
        values = {}
        for name in queries:
            if name.endswith(".target_up"):
                values[name] = 1.0
            elif name.endswith(".sample_age_s"):
                values[name] = 1.0
            elif name.endswith(".last_scrape_timestamp"):
                values[name] = evaluation_time
            elif name.endswith(".scrapes"):
                values[name] = 20.0
            elif name.endswith(".error_ratio"):
                service = name.split(".")[1]
                values[name] = 0.7 if service in {"inventory", "order"} else 0.0
            elif name.endswith(".error_count"):
                values[name] = 14.0 if ".inventory." in name or ".order." in name else 0.0
            elif name.endswith(".avg_latency_s"):
                values[name] = 0.01
            else:
                values[name] = 20.0
        return values, {"statuses": {name: "success" for name in queries},
                        "latest_sample_timestamp": evaluation_time,
                        "oldest_sample_timestamp": evaluation_time}
    check = Mock(side_effect=health_results or [(True, "ok")] * 3)
    deps = {"request_json": opener, "check_health": check,
        "wait_for_targets": lambda **kwargs: collector.wait_for_prometheus_targets(
            **kwargs, monotonic=readiness_monotonic,
            sleep=readiness_sleep or (lambda _seconds: None)),
        "target_wait_timeout_s": target_timeout, "time": lambda: epoch,
        "initialize_metric_series": lambda *_args, **_kwargs: {},
        "wait_for_initialized_scrapes": lambda *_args, **_kwargs: {
            "order": epoch, "payment": epoch, "inventory": epoch},
        "generate_traffic": traffic,
        "wait_for_scrapes": lambda *_args, **_kwargs: {
            "order": epoch + 1, "payment": epoch + 1, "inventory": epoch + 1},
        "collect_metrics": collect, "query_fn": lambda *_args, **_kwargs: (1.0, epoch + 1, "success")}
    with tempfile.TemporaryDirectory() as directory:
        record = collector.execute_trial(scenario, campaign_id="c", run_id="r", trial_id="t",
            repetition=1, trial_order=1, campaign_dir=Path(directory), duration_s=1,
            rate_rps=1, timeout_s=2, min_requests=10, warmup_s=0, docker=False, deps=deps)
    return record, traffic, check


class CollectionEngineTests(unittest.TestCase):
    def test_promql_uses_instrumentator_metric_names_and_group_labels(self):
        queries = collector.endpoint_queries(30)
        self.assertIn('job="payment",handler="/pay"', queries["telemetry.payment.avg_latency_s"])
        self.assertIn("http_request_duration_seconds_sum", queries["telemetry.order.avg_latency_s"])
        self.assertIn('status=~"5.."', queries["telemetry.inventory.error_count"])
        self.assertIn('up{job="order"}', queries["quality.order.scrapes"])
        self.assertIn('timestamp(up{job="payment"})', queries["quality.payment.last_scrape_timestamp"])
        self.assertEqual(queries["quality.order.target_up"], 'min(up{job="order"})')

    def test_per_service_promql_windows_are_isolated_and_offsets_are_explicit(self):
        windows = collector.isolated_query_windows({"order": 100.0, "payment": 101.0, "inventory": 102.0}, 140.0)
        queries = collector.endpoint_queries(windows)
        self.assertIn("[40001ms]", queries["telemetry.order.request_count"])
        self.assertIn("[39001ms]", queries["telemetry.payment.request_count"])
        self.assertIn("[38001ms]", queries["telemetry.inventory.request_count"])
        stale = collector.endpoint_queries(windows, offset_s=45)
        self.assertIn("offset 45s", stale["telemetry.payment.request_count"])
        with self.assertRaisesRegex(ValueError, "precedes"):
            collector.isolated_query_windows({"payment": 150.0}, 140.0)

    def test_prometheus_duration_formats_fractional_and_integer_seconds(self):
        self.assertEqual(collector.prometheus_duration(7.403), "7403ms")
        self.assertEqual(collector.prometheus_duration(7), "7s")
        self.assertEqual(collector.prometheus_duration(7.4034), "7404ms")

    def test_prometheus_duration_rejects_invalid_values(self):
        for invalid in (0, -1, float("nan"), float("inf"), "not-a-duration"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                collector.prometheus_duration(invalid)
        with self.assertRaises(ValueError):
            collector.endpoint_queries(5, offset_s=-0.5)

    def test_expected_scrape_count_uses_recorded_scrape_endpoints(self):
        baseline = 1000.0
        latest = baseline + 64.995
        self.assertEqual(collector.expected_scrape_count(baseline, latest), 14)
        self.assertEqual(14 / collector.expected_scrape_count(baseline, latest), 1.0)
        with self.assertRaises(ValueError):
            collector.expected_scrape_count(2, 1)

    def test_scrape_coverage_above_one_is_rejected_without_clamping(self):
        record = record_template()
        record["telemetry_quality"]["scrape_coverage_ratio"] = 1.0
        record["telemetry_quality"]["scrape_coverage_by_service"] = {
            "order": 1.0, "inventory": 1.0769, "payment": 1.0}
        record["expected_service_reachability"] = {
            s: {"state": "reached", "min_requests": 10}
            for s in ("order", "inventory", "payment")}
        record["request_outcomes"]["order"]["downstream_outcomes"] = {
            s: {"attempted": 20, "responses_received": 20, "client_timeouts": 0,
                "client_errors": 0, "http_status_codes": {"200": 20}}
            for s in ("inventory", "payment")}
        record["expected_downstream_statuses"] = {"inventory": ["200"], "payment": ["200"]}
        reasons = collector.validate_trial(record, min_requests=10)
        self.assertIn("invalid_service_scrape_coverage_above_one:inventory:1.0769", reasons)

    def test_traffic_defaults_to_order_dependency_path(self):
        self.assertEqual(collector.TRAFFIC_URLS, {"order": "http://localhost:8001/order"})
        seen = []
        collector.generate_traffic(0.01, 1, 0.1,
            request_fn=lambda url, _timeout: (seen.append(url) or {"status": 200}))
        self.assertEqual(seen, ["http://localhost:8001/order"])

    def test_target_preflight_requires_all_three_up(self):
        payload = {"status": "success", "data": {"activeTargets": [
            {"labels": {"job": job}, "health": "up", "lastError": ""}
            for job in ("order", "payment", "inventory")]}}
        result = collector.verify_prometheus_targets(opener=lambda *_args, **_kwargs: (200, payload))
        self.assertEqual(set(result), {"order", "payment", "inventory"})
        payload["data"]["activeTargets"][1]["health"] = "down"
        with self.assertRaisesRegex(RuntimeError, "payment"):
            collector.verify_prometheus_targets(opener=lambda *_args, **_kwargs: (200, payload))

    def test_target_preflight_waits_for_scrape_recovery(self):
        states = iter(["down", "up", "up"])
        payload = {"status": "success", "data": {"activeTargets": [
            {"labels": {"job": job}, "health": next(states) if job == "order" else "up", "lastError": ""}
            for job in ("order", "payment", "inventory")]}}
        payloads = [payload, {"status": "success", "data": {"activeTargets": [
            {"labels": {"job": job}, "health": "up", "lastError": ""}
            for job in ("order", "payment", "inventory")]}}]
        def opener(*_args, **_kwargs):
            return 200, payloads.pop(0)
        original_sleep = collector.time.sleep
        try:
            collector.time.sleep = lambda _seconds: None
            observed = collector.wait_for_prometheus_targets(opener=opener, timeout_s=1)
        finally:
            collector.time.sleep = original_sleep
        self.assertEqual(set(observed), {"order", "payment", "inventory"})

    def test_execute_trial_waits_for_target_down_then_fresh_up_before_traffic(self):
        epoch = time.time()
        payloads = [prometheus_targets(epoch + 1, inventory_health="down", inventory_error="connection refused"),
                    prometheus_targets(epoch + 1)]
        record, traffic, health = execute_trial_with_target_opener(
            lambda *_args, **_kwargs: (200, payloads.pop(0)))
        self.assertEqual(len(payloads), 0)
        traffic.assert_called_once()
        self.assertEqual(health.call_count, 3)
        self.assertTrue(record["provenance"]["fault_configuration_verified"])
        self.assertGreaterEqual(record["telemetry_quality"]["preflight_targets"]["inventory"]["last_scrape_epoch"],
                                record["provenance"]["measurement_start_epoch"])

    def test_execute_trial_target_stays_down_until_timeout_and_skips_traffic(self):
        class Clock:
            now = time.monotonic()
            @classmethod
            def monotonic(cls):
                return cls.now
            @classmethod
            def sleep(cls, seconds):
                cls.now += seconds
        epoch = time.time()
        record, traffic, health = execute_trial_with_target_opener(
            lambda *_args, **_kwargs: (200, prometheus_targets(
                epoch - 1, inventory_health="down", inventory_error="connection refused")),
            target_timeout=20, readiness_monotonic=Clock.monotonic, readiness_sleep=Clock.sleep)
        traffic.assert_not_called()
        health.assert_not_called()
        self.assertTrue(any("prometheus_target_preflight_failed" in reason for reason in record["exclusion_reasons"]))
        self.assertEqual(record["telemetry_quality"]["preflight_targets"]["inventory"]["health"], "down")
        self.assertIn("connection refused", record["telemetry_quality"]["preflight_targets"]["inventory"]["last_error"])

    def test_execute_trial_waits_when_target_up_sample_predates_activation(self):
        epoch = time.time()
        payloads = [prometheus_targets(epoch - 1), prometheus_targets(epoch + 1)]
        record, traffic, _health = execute_trial_with_target_opener(
            lambda *_args, **_kwargs: (200, payloads.pop(0)))
        self.assertEqual(len(payloads), 0)
        self.assertAlmostEqual(record["telemetry_quality"]["preflight_targets"]["inventory"]["last_scrape_epoch"], epoch + 1, places=5)
        traffic.assert_called_once()

    def test_execute_trial_runtime_fault_mismatch_skips_traffic(self):
        epoch = time.time()
        record, traffic, health = execute_trial_with_target_opener(
            lambda *_args, **_kwargs: (200, prometheus_targets(epoch + 1)),
            health_results=[(False, "health_configuration_mismatch:inventory"), (True, "ok"), (True, "ok")])
        traffic.assert_not_called()
        self.assertEqual(health.call_count, 3)
        self.assertFalse(record["provenance"]["fault_configuration_verified"])
        self.assertTrue(any(reason.startswith("health_check_failed:inventory:")
                            for reason in record["exclusion_reasons"]))

    def test_execute_trial_exact_runtime_fault_health_allows_collection(self):
        epoch = time.time()
        record, traffic, health = execute_trial_with_target_opener(
            lambda *_args, **_kwargs: (200, prometheus_targets(epoch + 1)))
        traffic.assert_called_once()
        self.assertEqual(health.call_count, 3)
        self.assertTrue(record["provenance"]["fault_configuration_verified"])

    def test_wait_for_scrapes_requires_post_traffic_sample_from_every_job(self):
        observed = iter([101.0, 102.0, 103.0])
        ready = collector.wait_for_post_traffic_scrapes(100.0, services=("order", "payment", "inventory"),
            query_fn=lambda *_args, **_kwargs: (next(observed), 105.0, "success"),
            timeout_s=0.1, poll_interval_s=0)
        self.assertTrue(ready)

    def test_warmup_initializes_only_scenario_reachable_handlers(self):
        seen = []
        reachability = {"order": {"state": "reached"}, "inventory": {"state": "reached"},
                        "payment": {"state": "not_reached"}}
        warmup = collector.initialize_metric_series(reachability,
            request_fn=lambda url, timeout: (seen.append((url, timeout)) or
                {"status": 200, "error": None, "latency_s": 0.01}), timeout_s=10)
        self.assertEqual([url for url, _ in seen], [collector.METRIC_INITIALIZATION_URLS[s]
                                                    for s in ("order", "inventory")])
        self.assertEqual(set(warmup), {"order", "inventory"})
        queries = collector.endpoint_queries({"order": 5.2, "inventory": 5.2},
            telemetry_services={"order", "inventory"})
        self.assertNotIn("telemetry.payment.request_count", queries)

    def test_initialized_metric_baseline_waits_for_all_handler_families(self):
        seen = []
        def query(q, **_kwargs):
            seen.append(q)
            return 101.0, 102.0, "success"
        result = collector.wait_for_initialized_metric_scrapes(
            {"order": {"state": "reached"}, "payment": {"state": "not_reached"},
             "inventory": {"state": "reached"}}, 100.0, query_fn=query, timeout_s=0.1)
        self.assertEqual(result, {"order": 101.0, "inventory": 101.0})
        self.assertEqual(len(seen), 6)
        self.assertTrue(any("http_request_duration_seconds_count" in q for q in seen))

    def test_retry_baseline_must_be_newer_than_previous_trial_end(self):
        seen = {"order": 0}
        def query(query, **_kwargs):
            service = next(s for s in collector.SERVICE_URLS if f'job="{s}"' in query)
            if service == "order":
                seen[service] += 1
                value = 99.0 if seen[service] == 1 else 101.0
            else:
                value = 102.0 if service == "payment" else 103.0
            return value, 105.0, "success"
        old_sleep = collector.time.sleep
        try:
            collector.time.sleep = lambda _seconds: None
            baseline = collector.wait_for_service_scrapes_after(100.0, query_fn=query, timeout_s=0.1)
        finally:
            collector.time.sleep = old_sleep
        self.assertEqual(baseline, {"order": 101.0, "payment": 102.0, "inventory": 103.0})

    def test_cascading_inventory_timeout_allows_payment_not_reached(self):
        record = record_template()
        record["expected_service_reachability"] = {
            "order": {"state": "reached", "min_requests": 10},
            "inventory": {"state": "reached", "min_requests": 10},
            "payment": {"state": "not_reached", "min_requests": 0}}
        record["expected_order_status_codes"] = {"allowed": [504], "required": [504],
            "min_required_status_count": 1, "min_attempts": 10, "min_responses": 10,
            "max_client_timeout_fraction": 0.1}
        record["expected_downstream_statuses"] = {"inventory": ["timeout"], "payment": []}
        record["expected_service_failure_rates"] = {"inventory": 0.0, "payment": None}
        record["telemetry_quality"]["service_reachability"] = {"order": "reached", "inventory": "reached", "payment": "not_reached"}
        record["request_outcomes"] = {"order": {"attempted": 10, "responses_received": 10,
            "client_timeouts": 0, "client_errors": 0, "http_2xx": 0, "http_3xx": 0,
            "http_4xx": 0, "http_5xx": 10, "other_status": 0, "http_status_codes": {"504": 10},
            "downstream_outcomes": {"inventory": {"attempted": 10, "responses_received": 0,
                "client_timeouts": 10, "client_errors": 0, "http_2xx": 0, "http_3xx": 0,
                "http_4xx": 0, "http_5xx": 0, "other_status": 0, "http_status_codes": {}}}}}
        for metric in ("request_count", "http_request_count", "avg_latency_s", "error_count", "error_ratio"):
            record["telemetry"]["payment"][metric] = None
            record["telemetry_quality"]["query_status"][f"telemetry.payment.{metric}"] = "not_reached_by_design"
        record["telemetry_quality"]["complete"] = True
        self.assertEqual(collector.validate_trial(record, min_requests=10), [])

    def test_reached_downstream_missing_client_observation_is_rejected(self):
        record = record_template()
        record["expected_service_reachability"] = {s: {"state": "reached", "min_requests": 10}
            for s in ("order", "inventory", "payment")}
        record["expected_downstream_statuses"] = {"inventory": ["200"], "payment": ["200"]}
        record["request_outcomes"] = {"order": {"attempted": 20, "responses_received": 20,
            "client_timeouts": 0, "client_errors": 0, "http_2xx": 20, "http_3xx": 0,
            "http_4xx": 0, "http_5xx": 0, "other_status": 0, "http_status_codes": {"200": 20},
            "downstream_outcomes": {"inventory": {"attempted": 20, "responses_received": 20,
                "client_timeouts": 0, "client_errors": 0, "http_2xx": 20, "http_3xx": 0,
                "http_4xx": 0, "http_5xx": 0, "other_status": 0, "http_status_codes": {"200": 20}}}}}
        reasons = collector.validate_trial(record, min_requests=10)
        self.assertTrue(any(r.startswith("inadequate_client_downstream_requests:payment") for r in reasons))

    def test_expected_http_failure_is_validated_by_exact_status(self):
        record = record_template()
        record["expected_order_status_codes"] = {"allowed": [502], "required": [502],
            "min_required_status_count": 10, "min_attempts": 10, "min_responses": 10,
            "max_client_timeout_fraction": 0.1}
        record["request_outcomes"]["order"]["http_2xx"] = 0
        record["request_outcomes"]["order"]["http_5xx"] = 20
        record["request_outcomes"]["order"]["http_status_codes"] = {"502": 20}
        self.assertEqual(collector.validate_trial(record, min_requests=10), [])
        record["request_outcomes"]["order"]["http_status_codes"] = {"200": 20}
        reasons = collector.validate_trial(record, min_requests=10)
        self.assertIn("expected_order_status_missing:502", reasons)
        self.assertIn("unexpected_order_status_codes:200", reasons)

    def test_expected_service_status_classes_are_enforced(self):
        record = record_template()
        record["expected_service_reachability"] = {
            s: {"state": "reached", "min_requests": 10}
            for s in ("order", "inventory", "payment")}
        record["request_outcomes"]["order"]["downstream_outcomes"] = {
            "inventory": {"attempted": 20, "responses_received": 20, "client_timeouts": 0,
                "client_errors": 0, "http_status_codes": {"200": 20}},
            "payment": {"attempted": 20, "responses_received": 20, "client_timeouts": 0,
                "client_errors": 0, "http_status_codes": {"503": 20}}}
        record["expected_downstream_statuses"] = {"inventory": ["200"], "payment": ["503"]}
        record["expected_service_status_classes"] = {"inventory": [2], "payment": [2]}
        reasons = collector.validate_trial(record, min_requests=10)
        self.assertIn("unexpected_service_status_class:payment", reasons)

    def test_not_applicable_service_is_excluded_from_metric_thresholds(self):
        record = record_template()
        record["expected_service_reachability"] = {s: {"state": "reached", "min_requests": 10}
            for s in ("order", "inventory", "payment")}
        record["expected_service_reachability"]["payment"] = {"state": "not_applicable", "min_requests": 0}
        record["expected_downstream_statuses"] = {"inventory": ["200"], "payment": []}
        record["request_outcomes"] = {"order": {**record["request_outcomes"]["order"],
            "downstream_outcomes": {"inventory": {"attempted": 20, "responses_received": 20,
                "client_timeouts": 0, "client_errors": 0, "http_2xx": 20, "http_3xx": 0,
                "http_4xx": 0, "http_5xx": 0, "other_status": 0, "http_status_codes": {"200": 20}}}}}
        record["telemetry_quality"]["service_reachability"] = {"order": "reached", "inventory": "reached", "payment": "not_applicable"}
        for metric in ("request_count", "http_request_count", "avg_latency_s", "error_count", "error_ratio"):
            record["telemetry"]["payment"][metric] = None
            record["telemetry_quality"]["query_status"][f"telemetry.payment.{metric}"] = "not_applicable"
        self.assertEqual(collector.validate_trial(record, min_requests=10), [])

    def test_declared_missing_metric_family_is_not_a_collection_failure(self):
        record = record_template()
        record["expected_telemetry"] = {s: {"required_metrics": list(collector.SERVICE_TELEMETRY_FEATURES),
            "intentionally_impaired": []} for s in ("order", "inventory", "payment")}
        record["expected_telemetry"]["payment"]["required_metrics"].remove("request_count")
        record["expected_telemetry"]["payment"]["required_metrics"].remove("avg_latency_s")
        record["expected_telemetry"]["payment"]["intentionally_impaired"] = ["request_count", "avg_latency_s"]
        record["telemetry_quality"]["impairment_condition"] = {
            "kind": "mask_metric_family", "service": "payment",
            "metrics": ["request_count", "avg_latency_s"]}
        record["telemetry"]["payment"]["http_request_count"] = 20.0
        for metric in ("request_count", "avg_latency_s"):
            record["telemetry"]["payment"][metric] = None
            record["telemetry_quality"]["query_status"][f"telemetry.payment.{metric}"] = "intentionally_impaired"
        self.assertEqual(collector.validate_trial(record, min_requests=10), [])

    def test_all_design_rows_map_to_explicit_executable_protocols(self):
        root = collector.PROJECT_DIR
        scenarios = json.loads((root / "experiments/fault_scenarios.json").read_text())
        matrix = json.loads((root / "experiments/design/scenario-matrix-v1.json").read_text())
        by_id = {scenario["experiment_id"]: scenario for scenario in scenarios}
        self.assertEqual(len(matrix["scenarios"]), 20)
        self.assertEqual(len(scenarios), 24)
        self.assertTrue(all(f"EXP{i:03d}" in by_id for i in range(1, 20)))
        self.assertEqual((by_id["EXP004"]["inventory_delay_min"], by_id["EXP004"]["inventory_delay_max"]), (3.0, 5.0))
        for scenario in scenarios:
            self.assertEqual(set(scenario["expected_service_reachability"]), {"order", "inventory", "payment"})
            self.assertGreater(scenario["traffic_profile"]["duration_s"], 0)
            self.assertGreaterEqual(scenario["traffic_profile"]["max_in_flight"], 1)
        mapped = {sid for row in matrix["scenarios"] for sid in row["executable_scenario_ids"]}
        self.assertEqual(mapped, set(by_id))

    def test_full_campaign_plan_covers_every_executable_scenario_and_run_split(self):
        plan = json.loads((collector.PROJECT_DIR / "experiments/full_campaign_plan_400.json").read_text())
        scenarios = [collector.normalize_scenario(s) for s in json.loads(collector.DEFAULT_SCENARIOS.read_text())]
        slots = collector._campaign_slots(plan, scenarios, "00000000-0000-0000-0000-000000000001", 0)
        quotas = collector.Counter(slot["scenario_id"] for slot in slots)
        self.assertEqual(len(slots), 400)
        self.assertEqual(set(quotas), {s["experiment_id"] for s in scenarios})
        self.assertEqual(quotas["EXP004"], 20)
        self.assertEqual(quotas["IMPAIR-02"], 20)
        self.assertEqual(quotas["EXP001"], 16)
        self.assertEqual(collector.Counter(slot["split"] for slot in slots), {"train": 300, "test": 100})
        self.assertEqual(collector.Counter(slot["run_number"] for slot in slots), {1: 100, 2: 100, 3: 100, 4: 100})

    def test_health_configuration_mismatch_is_rejected(self):
        scenario = collector.normalize_scenario({"experiment_id": "x", "name": "baseline",
            "inventory_fault": "latency", "inventory_delay_min": 1, "inventory_delay_max": 2,
            "payment_fault": "normal"})
        self.assertFalse(collector.health_matches({"fault_mode": "normal"}, collector.expected_health(scenario, "inventory")))

    def test_request_accounting_keeps_http_status_and_timeout(self):
        results = {"o": {"status": 200}, "p": {"status": 503}, "i": {"status": 0, "error": "timeout"}}
        actual = collector.generate_traffic(0.01, 1, 0.1,
            urls={"order": "o", "payment": "p", "inventory": "i"},
            request_fn=lambda url, _timeout: results[url])
        self.assertEqual(actual["by_endpoint"]["order"]["http_2xx"], 1)
        self.assertEqual(actual["by_endpoint"]["payment"]["http_5xx"], 1)
        self.assertEqual(actual["by_endpoint"]["inventory"]["client_timeouts"], 1)
        self.assertEqual(actual["attempts_total"], 3)

    def test_exact_downstream_outcomes_are_kept_separate_from_order_counts(self):
        order = collector.Counter()
        downstream = {}
        collector._account_response(order, {"status": 504,
            "downstream_outcomes": {"inventory": "timeout"}}, downstream)
        collector._account_response(order, {"status": 502,
            "downstream_outcomes": {"payment": "503"}}, downstream)
        self.assertEqual(order["status_504"], 1)
        self.assertEqual(order["status_502"], 1)
        self.assertEqual(downstream["inventory"]["client_timeouts"], 1)
        self.assertEqual(downstream["payment"]["status_503"], 1)

    def test_missing_metrics_stale_samples_and_low_traffic_invalidate(self):
        record = record_template()
        del record["telemetry"]["order"]["request_count"]
        record["request_outcomes"]["order"]["attempted"] = 1
        record["telemetry_quality"]["latest_sample_timestamp"] = 900
        reasons = collector.validate_trial(record, min_requests=10)
        self.assertTrue(any("missing_or_invalid_metric:telemetry.order.request_count" == r for r in reasons))
        self.assertTrue(any(r.startswith("inadequate_traffic:order") for r in reasons))
        self.assertIn("stale_telemetry", reasons)

    def test_zero_prometheus_request_count_cannot_pass_as_valid(self):
        record = record_template()
        record["telemetry"]["order"]["request_count"] = 0.0
        record["telemetry"]["order"]["http_request_count"] = 0.0
        self.assertIn("inadequate_telemetry_request_count:order:0.0<10",
                      collector.validate_trial(record, min_requests=10))

    def test_generated_requests_without_http_responses_are_invalid(self):
        record = record_template()
        record["request_outcomes"]["order"]["responses_received"] = 0
        record["request_outcomes"]["order"]["http_2xx"] = 0
        self.assertIn("insufficient_http_responses:order:0<10",
                      collector.validate_trial(record, min_requests=10))

    def test_valid_synthetic_trial_passes_all_gates(self):
        self.assertEqual(collector.validate_trial(record_template(), min_requests=10), [])

    def test_declared_stale_snapshot_age_can_pass_without_being_relabelled_fresh(self):
        record = record_template()
        record["telemetry_quality"]["sample_age_by_service"] = {
            service: 45.0 for service in ("order", "payment", "inventory")}
        record["telemetry_quality"]["impairment_condition"] = {
            "kind": "stale_snapshot", "offset_s": 45,
            "services": ["order", "payment", "inventory"]}
        self.assertIn("stale_telemetry", collector.validate_trial(record, min_requests=10))
        self.assertEqual(collector.validate_trial(record, min_requests=10, max_sample_age_s=60), [])
        self.assertEqual(record["telemetry_quality"]["sample_age_by_service"]["order"], 45.0)

    def test_prometheus_query_preserves_empty_and_timestamp(self):
        payload = {"status": "success", "data": {"result": [{"value": ["999", "0.25"]}]}}
        fn = lambda _url, **_kwargs: (200, payload)
        value, timestamp, status = collector.query_prometheus("up", evaluation_time=1000,
            base_url="http://prom", timeout=2) if False else (None, None, None)
        # Exercise the HTTP seam without opening a socket.
        original = collector.request_json
        try:
            collector.request_json = fn
            value, timestamp, status = collector.query_prometheus("up", evaluation_time=1000, base_url="http://prom")
        finally:
            collector.request_json = original
        self.assertEqual((value, timestamp, status), (0.25, 999.0, "success"))

    def test_prometheus_transport_error_becomes_invalid_metric_status(self):
        def unavailable(*_args, **_kwargs):
            raise OSError("connection refused")
        values, details = collector.collect_metrics(1000, queries={"telemetry.order.request_count": "up"},
            query_fn=unavailable)
        self.assertIsNone(values["telemetry.order.request_count"])
        self.assertEqual(details["statuses"]["telemetry.order.request_count"], "query_exception:OSError")

    def test_checkpoint_round_trip_is_append_only_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.jsonl"
            collector._append_checkpoint(path, {"trial_id": "one", "is_valid": False})
            collector._append_checkpoint(path, {"trial_id": "two", "is_valid": True})
            self.assertEqual([r["trial_id"] for r in collector._read_checkpoint(path)], ["one", "two"])

    def test_campaign_csv_views_separate_invalid_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            collector.materialize_csvs(root, [{"trial_id": "v", "is_valid": True},
                                               {"trial_id": "i", "is_valid": False, "exclusion_reasons": ["bad"]}])
            self.assertIn("trial_id,is_valid", (root / "valid_trials.csv").read_text())
            self.assertIn("i", (root / "invalid_trials.csv").read_text())

    def test_trial_level_records_are_json_serializable(self):
        encoded = json.dumps(record_template())
        self.assertIn("telemetry_quality", encoded)

    def test_campaign_resume_retries_invalid_attempt_and_preserves_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "datasets").mkdir()
            scenario_file = project / "scenarios.json"
            scenario_file.write_text(json.dumps([{"experiment_id": "BASE-01", "name": "baseline",
                "inventory_fault": "normal", "payment_fault": "normal"}]))
            campaign = project / "datasets" / "campaign-test"
            base = dict(scenario_file=scenario_file, campaign_dir=campaign, valid_trials=1,
                max_retries=2, duration=1, rate=1, timeout=1, min_requests=1,
                max_attempts=3, resume=False, pilot=1, warmup=0)
            seen = []

            def invalid_once(_scenario, **kwargs):
                seen.append(kwargs)
                if len(seen) > 1:
                    raise KeyboardInterrupt()
                return {"campaign_id": kwargs["campaign_id"], "run_id": kwargs["run_id"],
                    "trial_id": kwargs["trial_id"], "trial_order": kwargs["trial_order"],
                    "scenario_id": "BASE-01", "repetition": kwargs["repetition"],
                    "provenance": {"measurement_end_epoch": 1000},
                    "is_valid": False, "exclusion_reasons": ["mock_failure"]}

            with self.assertRaises(KeyboardInterrupt):
                collector.run_campaign(SimpleNamespace(**base), project_dir=project,
                                       trial_runner=invalid_once, start_stack=False)
            original_scenarios = scenario_file.read_text()
            scenario_file.write_text(original_scenarios + "\n")
            with self.assertRaisesRegex(ValueError, "scenario file differ"):
                collector.run_campaign(SimpleNamespace(**{**base, "resume": True}),
                    project_dir=project, trial_runner=lambda *_args, **_kwargs: self.fail("hash mismatch must stop resume"),
                    start_stack=False)
            scenario_file.write_text(original_scenarios)
            second_args = SimpleNamespace(**{**base, "resume": True})

            def valid_retry(_scenario, **kwargs):
                seen.append(kwargs)
                return {"campaign_id": kwargs["campaign_id"], "run_id": kwargs["run_id"],
                    "trial_id": kwargs["trial_id"], "trial_order": kwargs["trial_order"],
                    "scenario_id": "BASE-01", "repetition": kwargs["repetition"],
                    "provenance": {"measurement_end_epoch": 1001}, "is_valid": True, "exclusion_reasons": [],
                    "retry_of_trial_id": kwargs["retry_of_trial_id"]}

            second = collector.run_campaign(second_args, project_dir=project,
                                            trial_runner=valid_retry, start_stack=False)
            self.assertTrue(second["complete"])
            records = collector._read_checkpoint(campaign / "checkpoint.jsonl")
            self.assertEqual(len(records), 3)
            self.assertEqual(records[1]["trial_error"]["type"], "KeyboardInterrupt")
            self.assertFalse(records[1]["is_valid"])
            self.assertEqual(records[1]["retry_of_trial_id"], records[0]["trial_id"])
            self.assertEqual(records[2]["retry_of_trial_id"], records[1]["trial_id"])
            self.assertTrue(records[2]["is_valid"])
            self.assertTrue((campaign / "valid_trials.csv").exists())
            self.assertTrue((campaign / "invalid_trials.csv").exists())

    def test_campaign_quota_exhaustion_does_not_substitute_later_scenarios(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "datasets").mkdir()
            scenario_file = project / "scenarios.json"
            scenario_file.write_text(json.dumps([
                {"experiment_id": "A", "name": "a", "inventory_fault": "normal", "payment_fault": "normal"},
                {"experiment_id": "B", "name": "b", "inventory_fault": "normal", "payment_fault": "normal"}]))
            plan_file = project / "plan.json"
            plan_file.write_text(json.dumps({"target_valid_trials": 2,
                "runs": [{"run_number": 1, "split": "train"}],
                "scenario_repetitions_per_run": {"A": 1, "B": 1}}))
            args = SimpleNamespace(scenario_file=scenario_file, plan_file=plan_file,
                campaign_dir=project / "datasets" / "quota", valid_trials=2, pilot=0,
                max_retries=1, max_attempts=4, duration=None, rate=None, timeout=None,
                min_requests=None, warmup=None, max_in_flight=None, resume=False)
            calls = []
            def runner(scenario, **kwargs):
                calls.append(scenario["experiment_id"])
                return {"campaign_id": kwargs["campaign_id"], "run_id": kwargs["run_id"],
                    "trial_id": kwargs["trial_id"], "trial_order": kwargs["trial_order"],
                    "scenario_id": scenario["experiment_id"], "repetition": kwargs["repetition"],
                    "retry_of_trial_id": kwargs["retry_of_trial_id"],
                    "is_valid": False, "exclusion_reasons": ["mock_failure"]}
            result = collector.run_campaign(args, project_dir=project, trial_runner=runner, start_stack=False)
            self.assertFalse(result["complete"])
            self.assertEqual(result["valid_trials"], 0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])
            manifest = json.loads((args.campaign_dir / "manifest.json").read_text())
            self.assertEqual(manifest["terminal_reason"], f"scenario_quota_exhausted:{calls[0]}")
            self.assertFalse(manifest["complete"])

    def test_checkpoint_rejects_duplicate_trial_ids_and_completed_slots(self):
        campaign_id = "00000000-0000-0000-0000-000000000001"
        slots = [{"trial_order": 1, "scenario_id": "A", "repetition": 1, "run_number": 1}]
        run_id = str(collector.uuid.uuid5(collector.uuid.UUID(campaign_id), "run-1"))
        record = {"campaign_id": campaign_id, "trial_id": "t1", "trial_order": 1,
            "scenario_id": "A", "repetition": 1, "run_id": run_id,
            "retry_of_trial_id": None, "is_valid": True}
        with self.assertRaisesRegex(ValueError, "duplicate trial_id"):
            collector._validate_checkpoint([record, dict(record)], campaign_id=campaign_id,
                slots=slots, max_retries=2)
        duplicate_valid = [record, {**record, "trial_id": "t2", "retry_of_trial_id": "t1"}]
        with self.assertRaisesRegex(ValueError, "duplicate completed"):
            collector._validate_checkpoint(duplicate_valid, campaign_id=campaign_id,
                slots=slots, max_retries=2)

    def test_repeated_resume_enforces_campaign_wide_attempt_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "datasets").mkdir()
            scenario_file = project / "scenarios.json"
            scenario_file.write_text(json.dumps([{"experiment_id": "A", "name": "a",
                "inventory_fault": "normal", "payment_fault": "normal"}]))
            campaign = project / "datasets" / "resume-cap"
            base = dict(scenario_file=scenario_file, campaign_dir=campaign, valid_trials=1,
                max_retries=2, duration=None, rate=None, timeout=None, min_requests=None,
                max_attempts=2, resume=False, pilot=1, warmup=None, max_in_flight=None)
            for invocation in range(1):
                calls = []
                def interrupt_after_one(scenario, **kwargs):
                    calls.append(kwargs)
                    if len(calls) > 1:
                        raise KeyboardInterrupt()
                    return {"campaign_id": kwargs["campaign_id"], "run_id": kwargs["run_id"],
                        "trial_id": kwargs["trial_id"], "trial_order": kwargs["trial_order"],
                        "scenario_id": scenario["experiment_id"], "repetition": kwargs["repetition"],
                        "retry_of_trial_id": kwargs["retry_of_trial_id"],
                        "is_valid": False, "exclusion_reasons": ["mock_failure"]}
                with self.assertRaises(KeyboardInterrupt):
                    collector.run_campaign(SimpleNamespace(**{**base, "resume": invocation > 0}),
                        project_dir=project, trial_runner=interrupt_after_one, start_stack=False)
            def resumed_invalid(scenario, **kwargs):
                return {"campaign_id": kwargs["campaign_id"], "run_id": kwargs["run_id"],
                    "trial_id": kwargs["trial_id"], "trial_order": kwargs["trial_order"],
                    "scenario_id": scenario["experiment_id"], "repetition": kwargs["repetition"],
                    "retry_of_trial_id": kwargs["retry_of_trial_id"],
                    "is_valid": False, "exclusion_reasons": ["mock_failure"]}
            final = collector.run_campaign(SimpleNamespace(**{**base, "resume": True}),
                project_dir=project, trial_runner=resumed_invalid, start_stack=False)
            records = collector._read_checkpoint(campaign / "checkpoint.jsonl")
            self.assertEqual(final["total_attempts"], 2)
            self.assertEqual(final["retries"], 1)
            self.assertEqual(len({r["trial_id"] for r in records}), 2)
            self.assertEqual([r["retry_of_trial_id"] for r in records], [None, records[0]["trial_id"]])
            self.assertEqual(final["terminal_reason"], "campaign_attempt_cap_reached")
            with self.assertRaisesRegex(ValueError, "terminal manifest"):
                collector.run_campaign(SimpleNamespace(**{**base, "resume": True}), project_dir=project,
                    trial_runner=lambda *_args, **_kwargs: self.fail("terminal campaign must not resume"),
                    start_stack=False)

    def test_pilot_stops_incomplete_when_selected_scenario_exhausts_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "datasets").mkdir()
            scenario_file = project / "selected.json"
            scenario_file.write_text(json.dumps([
                {"experiment_id": "CASE-A", "name": "case_a", "inventory_fault": "normal", "payment_fault": "normal"},
                {"experiment_id": "CASE-B", "name": "case_b", "inventory_fault": "normal", "payment_fault": "normal"},
            ]))
            args = SimpleNamespace(scenario_file=scenario_file,
                campaign_dir=project / "datasets" / "pilot", valid_trials=8,
                max_retries=2, duration=None, rate=None, timeout=None, min_requests=None,
                max_attempts=24, resume=False, pilot=2, warmup=None, max_in_flight=None)
            seen = []
            def runner(scenario, **kwargs):
                seen.append((scenario["experiment_id"], kwargs["trial_order"]))
                valid = scenario["experiment_id"] == "CASE-B"
                return {"campaign_id": kwargs["campaign_id"], "run_id": kwargs["run_id"],
                    "trial_id": kwargs["trial_id"], "trial_order": kwargs["trial_order"],
                    "provenance": {"measurement_end_epoch": 1000 + len(seen)},
                    "is_valid": valid, "exclusion_reasons": [] if valid else ["mock_failure"]}
            result = collector.run_campaign(args, project_dir=project, trial_runner=runner, start_stack=False)
            self.assertFalse(result["complete"])
            self.assertEqual(seen, [("CASE-A", 1), ("CASE-A", 1), ("CASE-A", 1)])


    def test_campaign_restores_after_each_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "datasets").mkdir()
            scenario_file = project / "scenarios.json"
            scenario_file.write_text(json.dumps([{
                "experiment_id": "BASE-01", "name": "baseline",
                "inventory_fault": "normal", "payment_fault": "normal"
            }]))
            args = SimpleNamespace(
                scenario_file=scenario_file,
                campaign_dir=project / "datasets" / "restore-test",
                valid_trials=1, max_retries=1, max_attempts=2,
                duration=1, rate=1, timeout=1, min_requests=1,
                resume=False, pilot=1, warmup=0
            )
            events = []

            def health_checker(service):
                events.append(("health", service))
                return True, "exact_normal_configuration"

            def trial_runner(scenario, **kwargs):
                events.append(("trial", kwargs["trial_id"]))
                return {
                    "campaign_id": kwargs["campaign_id"],
                    "run_id": kwargs["run_id"],
                    "trial_id": kwargs["trial_id"],
                    "trial_order": kwargs["trial_order"],
                    "scenario_id": scenario["experiment_id"],
                    "repetition": kwargs["repetition"],
                    "is_valid": True,
                    "exclusion_reasons": []
                }

            def restore_fn(**kwargs):
                events.append(("restore", kwargs["override_path"].name))
                return {"attempted": True, "verified": True}

            result = collector.run_campaign(
                args, project_dir=project, trial_runner=trial_runner,
                restore_fn=restore_fn, health_checker=health_checker,
                start_stack=False
            )

            self.assertTrue(result["complete"])
            self.assertEqual(
                [event[0] for event in events],
                ["health", "health", "trial", "restore"]
            )
            records = collector._read_checkpoint(
                args.campaign_dir / "checkpoint.jsonl"
            )
            self.assertTrue(records[0]["reset_verified"])
            self.assertTrue(records[0]["restoration"]["verified"])

    def test_campaign_stops_when_restoration_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "datasets").mkdir()
            scenario_file = project / "scenarios.json"
            scenario_file.write_text(json.dumps([{
                "experiment_id": "BASE-01", "name": "baseline",
                "inventory_fault": "normal", "payment_fault": "normal"
            }]))
            args = SimpleNamespace(
                scenario_file=scenario_file,
                campaign_dir=project / "datasets" / "restore-failure",
                valid_trials=1, max_retries=2, max_attempts=3,
                duration=1, rate=1, timeout=1, min_requests=1,
                resume=False, pilot=1, warmup=0
            )
            trials = []

            def trial_runner(scenario, **kwargs):
                trials.append(kwargs["trial_id"])
                return {
                    "campaign_id": kwargs["campaign_id"],
                    "run_id": kwargs["run_id"],
                    "trial_id": kwargs["trial_id"],
                    "trial_order": kwargs["trial_order"],
                    "scenario_id": scenario["experiment_id"],
                    "repetition": kwargs["repetition"],
                    "is_valid": False,
                    "exclusion_reasons": ["mock_failure"]
                }

            def restore_fn(**kwargs):
                raise RuntimeError("normal state not reached")

            with self.assertRaisesRegex(RuntimeError, "restoration"):
                collector.run_campaign(
                    args, project_dir=project, trial_runner=trial_runner,
                    restore_fn=restore_fn,
                    health_checker=lambda service: (True, "normal"),
                    start_stack=False
                )

            self.assertEqual(len(trials), 1)
            records = collector._read_checkpoint(
                args.campaign_dir / "checkpoint.jsonl"
            )
            self.assertEqual(len(records), 1)
            self.assertFalse(records[0]["reset_verified"])
            self.assertFalse(records[0]["restoration"]["verified"])


if __name__ == "__main__":
    unittest.main()
