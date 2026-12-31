import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

from experiments import run_targeted_live_validation as runner


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def synthetic_record(scenario):
    return {
        "fault_parameters": {service: runner.collector.expected_health(scenario, service)
                             for service in ("inventory", "payment")},
        "request_outcomes": {"order": {"attempted": 12, "responses_received": 12,
            "client_timeouts": 0, "http_status_codes": {"200": 12},
            "downstream_outcomes": {service: {"attempted": 12, "responses_received": 12,
                "client_timeouts": 0, "client_errors": 0, "http_status_codes": {code: 12}}
                for service, statuses in scenario["expected_downstream_statuses"].items()
                if (code := next((str(x) for x in statuses if str(x).isdigit()), None))}}},
        "telemetry": {service: {metric: 1.0 for metric in
            ("request_count", "http_request_count", "avg_latency_s", "error_count", "error_ratio")}
            for service in ("order", "inventory", "payment")},
        "telemetry_quality": {"scrape_coverage_ratio": 1.0, "latest_sample_timestamp": 100.0,
            "sample_age_by_service": {service: 1.0 for service in ("order", "inventory", "payment")},
            "target_up_by_service": {service: 1 for service in ("order", "inventory", "payment")},
            "query_status": {}, "service_reachability": {service: "reached" for service in
                ("order", "inventory", "payment")}, "impairment_condition": scenario.get("telemetry_impairment")},
        "provenance": {"measurement_end_epoch": 100.0, "fault_configuration_verified": True},
        "expected_service_reachability": scenario["expected_service_reachability"],
        "expected_telemetry": scenario["expected_telemetry"],
        "expected_downstream_statuses": scenario["expected_downstream_statuses"],
        "expected_service_status_classes": scenario["expected_service_status_classes"],
        "expected_service_failure_rates": scenario["expected_service_failure_rates"],
        "expected_order_status_codes": scenario["expected_order_status_codes"],
        "is_valid": True, "exclusion_reasons": [],
    }


class TargetedRunnerTests(unittest.TestCase):
    def test_scenario_selection_is_ordered_and_rejects_missing_ids(self):
        selected = runner.select_scenarios(scenario_ids=("EXP010", "IMPAIR-02"))
        self.assertEqual([s["experiment_id"] for s in selected], ["EXP010", "IMPAIR-02"])
        with self.assertRaisesRegex(ValueError, "missing"):
            runner.select_scenarios(scenario_ids=("DOES-NOT-EXIST",))

    def test_cli_scenario_ids_select_only_requested_ids_in_order(self):
        for requested in (("EXP010",), ("EXP010", "EXP011")):
            with self.subTest(requested=requested), patch.object(runner, "run") as run_mock:
                run_mock.return_value = {"interrupted": False}
                args = ["--output-dir", "/tmp/targeted-test", "--scenario-ids", *requested]
                self.assertEqual(runner.main(args), 0)
                self.assertEqual(run_mock.call_args.kwargs["scenario_ids"], requested)

    def test_cli_without_scenario_ids_keeps_all_targeted_scenarios(self):
        with patch.object(runner, "run") as run_mock:
            run_mock.return_value = {"interrupted": False}
            self.assertEqual(runner.main(["--output-dir", "/tmp/targeted-test"]), 0)
            self.assertEqual(run_mock.call_args.kwargs["scenario_ids"], runner.TARGET_IDS)

    def test_default_preflight_health_checker_uses_actual_one_argument_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            def http(url, *, timeout):
                self.assertEqual(timeout, 4)
                return 200, {"status": "healthy", "fault_mode": "normal", "delay_min": 0.0,
                             "delay_max": 0.0, "failure_rate": 0.0}
            scenario = runner.select_scenarios(scenario_ids=("EXP010",))[0]
            with patch.object(runner.collector, "request_json", side_effect=http) as request:
                runner.run(output_dir=Path(directory) / "run", scenario_ids=("EXP010",),
                    apply_fn=Mock(), trial_runner=Mock(return_value=synthetic_record(scenario)),
                    restore_fn=Mock(return_value={"verified": True}))
            self.assertEqual(request.call_count, 2)
            self.assertEqual({call.args[0] for call in request.call_args_list}, {
                f"{runner.collector.SERVICE_URLS['inventory']}/health",
                f"{runner.collector.SERVICE_URLS['payment']}/health"})

    def test_invalid_cli_ids_fail_before_output_creation_or_docker_activity(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "must-not-be-created"
            docker = Mock()
            with self.assertRaisesRegex(ValueError, "missing"):
                runner.run(output_dir=out, scenario_ids=("EXP010", "UNKNOWN"), docker_runner=docker,
                           apply_fn=Mock(), trial_runner=Mock(), restore_fn=Mock(),
                           health_checker=Mock())
            self.assertFalse(out.exists())
            docker.assert_not_called()

    def test_duplicate_cli_scenario_ids_are_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "must-not-be-created"
            with self.assertRaisesRegex(ValueError, "duplicate"):
                runner.run(output_dir=out, scenario_ids=("EXP010", "EXP010"),
                           apply_fn=Mock(), trial_runner=Mock(), restore_fn=Mock(),
                           health_checker=Mock())
            self.assertFalse(out.exists())

    def test_checks_compare_expected_declarations_to_evidence(self):
        scenario = runner.select_scenarios(scenario_ids=("EXP010",))[0]
        record = synthetic_record(scenario)
        checks = runner.expected_checks(scenario, record)
        self.assertTrue(all(row["passed"] for row in checks))
        record["request_outcomes"]["order"]["http_status_codes"] = {"418": 1}
        status_check = next(row for row in runner.expected_checks(scenario, record)
                            if row["check"] == "order_allowed_status_codes")
        self.assertFalse(status_check["passed"])

    def test_collector_validation_rejects_outcomes_outside_scenario_declaration(self):
        scenario = runner.select_scenarios(scenario_ids=("EXP010",))[0]
        record = synthetic_record(scenario)
        record["request_outcomes"]["order"]["http_status_codes"] = {"418": 12}
        record["request_outcomes"]["order"]["attempted"] = 12
        reasons = runner.collector.validate_trial(record, min_requests=10,
            min_coverage=scenario["validation"]["scrape_coverage_min"],
            max_sample_age_s=scenario["validation"]["max_sample_age_s"])
        self.assertIn("unexpected_order_status_codes:418", reasons)

    def test_interruption_runs_restoration_and_appends_raw_result(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "new-run"
            apply = Mock()
            restore = Mock(return_value={"attempted": True, "verified": True})
            def interrupted(*_args, **_kwargs):
                raise KeyboardInterrupt("test interrupt")
            result = runner.run(output_dir=out, scenario_ids=("EXP010",), apply_fn=apply,
                                trial_runner=interrupted, restore_fn=restore,
                                health_checker=Mock(return_value=(True, "ok")))
            self.assertTrue(result["interrupted"])
            restore.assert_called_once()
            saved = [json.loads(line) for line in (out / "scenario-results.jsonl").read_text().splitlines()]
            saved = next(row for row in saved if row.get("scenario_id") == "EXP010")
            self.assertEqual(saved["scenario_id"], "EXP010")
            self.assertTrue(saved["restoration"]["verified"])
            self.assertIn("KeyboardInterrupt", saved["validation_reasons"][0])

    def test_restoration_failure_stops_sequence_and_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "new-run"
            scenario = runner.select_scenarios(scenario_ids=("EXP010", "EXP011"))[0]
            restore = Mock(side_effect=RuntimeError("health remained impaired"))
            with self.assertRaisesRegex(RuntimeError, "Restoration failed"):
                runner.run(output_dir=out, scenario_ids=("EXP010", "EXP011"),
                    apply_fn=Mock(), trial_runner=Mock(return_value=synthetic_record(scenario)),
                    restore_fn=restore, health_checker=Mock(return_value=(True, "ok")))
            self.assertEqual(restore.call_count, 1)
            saved = [json.loads(line) for line in (out / "scenario-results.jsonl").read_text().splitlines()]
            saved = next(row for row in saved if row.get("scenario_id") == "EXP010")
            self.assertEqual(saved["status"], "restoration_failed")
            self.assertFalse(saved["restoration"]["verified"])

    def test_existing_output_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "existing"
            out.mkdir()
            marker = out / "keep.txt"
            marker.write_text("original")
            with self.assertRaises(FileExistsError):
                runner.run(output_dir=out, scenario_ids=("EXP010",), apply_fn=Mock(),
                           trial_runner=Mock(), restore_fn=Mock(),
                           health_checker=Mock(return_value=(True, "ok")))
            self.assertEqual(marker.read_text(), "original")

    def test_preflight_already_normal_allows_activation(self):
        with tempfile.TemporaryDirectory() as directory:
            scenario = runner.select_scenarios(scenario_ids=("EXP010",))[0]
            health = Mock(return_value=(True, "exact normal"))
            activate = Mock()
            restore = Mock(return_value={"verified": True})
            runner.run(output_dir=Path(directory) / "run", scenario_ids=("EXP010",),
                health_checker=health, apply_fn=activate,
                trial_runner=Mock(return_value=synthetic_record(scenario)), restore_fn=restore)
            self.assertEqual(health.call_count, 2)
            activate.assert_called_once()
            restore.assert_called_once()

    def test_selected_scenario_cannot_execute_unselected_scenario(self):
        with tempfile.TemporaryDirectory() as directory:
            executed = []
            scenarios = {s["experiment_id"]: s for s in runner.select_scenarios(
                scenario_ids=("EXP010", "EXP011"))}
            def trial(scenario, **_kwargs):
                executed.append(scenario["experiment_id"])
                return synthetic_record(scenario)
            runner.run(output_dir=Path(directory) / "run", scenario_ids=("EXP010",),
                health_checker=Mock(return_value=(True, "normal")), apply_fn=Mock(),
                trial_runner=trial, restore_fn=Mock(return_value={"verified": True}))
            self.assertEqual(executed, ["EXP010"])
            self.assertIn("EXP011", scenarios)

    def test_preflight_restores_non_normal_state_before_activation(self):
        with tempfile.TemporaryDirectory() as directory:
            scenario = runner.select_scenarios(scenario_ids=("EXP010",))[0]
            health = Mock(side_effect=[(False, "inventory impaired"), (True, "payment normal")])
            activate = Mock()
            restore = Mock(return_value={"attempted": True, "verified": True})
            runner.run(output_dir=Path(directory) / "run", scenario_ids=("EXP010",),
                health_checker=health, apply_fn=activate,
                trial_runner=Mock(return_value=synthetic_record(scenario)), restore_fn=restore)
            self.assertEqual(health.call_count, 2)
            self.assertEqual(restore.call_count, 2)  # preflight restore and per-scenario restore
            activate.assert_called_once()

    def test_preflight_restoration_failure_prevents_activation(self):
        with tempfile.TemporaryDirectory() as directory:
            activate = Mock()
            restore = Mock(side_effect=RuntimeError("restore unavailable"))
            with self.assertRaisesRegex(RuntimeError, "no scenarios activated"):
                runner.run(output_dir=Path(directory) / "run", scenario_ids=("EXP010",),
                    health_checker=Mock(return_value=(False, "impaired")), apply_fn=activate,
                    trial_runner=Mock(), restore_fn=restore)
            activate.assert_not_called()
            saved = json.loads((Path(directory) / "run" / "scenario-results.jsonl").read_text().strip())
            self.assertEqual(saved["event"], "preflight")
            self.assertFalse(saved["restoration"]["verified"])

    def test_fault_activation_exception_still_attempts_restoration(self):
        with tempfile.TemporaryDirectory() as directory:
            restore = Mock(return_value={"attempted": True, "verified": True})
            with self.assertRaisesRegex(RuntimeError, "Unexpected execution error"):
                runner.run(output_dir=Path(directory) / "run", scenario_ids=("EXP010", "EXP011"),
                    health_checker=Mock(return_value=(True, "normal")),
                    apply_fn=Mock(side_effect=RuntimeError("compose apply failed")),
                    trial_runner=Mock(), restore_fn=restore)
            restore.assert_called_once()
            saved = [json.loads(line) for line in (Path(directory) / "run" / "scenario-results.jsonl").read_text().splitlines()]
            scenario_result = next(row for row in saved if row.get("scenario_id") == "EXP010")
            self.assertIn("compose apply failed", scenario_result["validation_reasons"][0])
            self.assertEqual(len([row for row in saved if row.get("scenario_id")]), 1)

    def test_restore_normal_writes_zero_config_and_requires_both_health_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            override = Path(directory) / "normal.yml"
            docker = Mock()
            health = Mock(return_value=(True, "ok"))
            status = runner.restore_normal(override_path=override, docker_runner=docker,
                                           health_checker=health)
            content = override.read_text()
            self.assertEqual(content.count('"0.0"'), 6)
            self.assertIn('INVENTORY_FAULT_MODE: "normal"', content)
            self.assertIn('FAULT_MODE: "normal"', content)
            self.assertTrue(status["verified"])
            self.assertEqual(health.call_count, 2)
            docker.assert_called_once()
            health.reset_mock()
            health.side_effect = lambda service: (service == "inventory",
                "ok" if service == "inventory" else "payment mismatch")
            clock = FakeClock()
            with self.assertRaisesRegex(RuntimeError, "payment:payment mismatch"):
                runner.restore_normal(override_path=override, docker_runner=docker,
                                      health_checker=health, monotonic=clock.monotonic, sleep=clock.sleep)
            self.assertEqual(health.call_count, 31)

    def test_restore_normal_returns_immediately_when_both_services_are_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = FakeClock()
            health = Mock(return_value=(True, "exact_normal_configuration"))
            status = runner.restore_normal(override_path=Path(directory) / "normal.yml",
                docker_runner=Mock(), health_checker=health, monotonic=clock.monotonic, sleep=clock.sleep)
            self.assertTrue(status["verified"])
            self.assertEqual(status["elapsed_s"], 0)
            self.assertEqual(status["observed"]["inventory"]["attempts"], 1)
            self.assertEqual(status["observed"]["payment"]["attempts"], 1)

    def test_restore_normal_retries_connection_reset_then_succeeds(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = FakeClock()
            attempts = {"inventory": 0, "payment": 0}
            def probe(service, _timeout_s):
                attempts[service] += 1
                if service == "inventory" and attempts[service] == 1:
                    raise ConnectionResetError("starting")
                return True, "exact_normal_configuration", runner.NORMAL[service]
            status = runner.restore_normal(override_path=Path(directory) / "normal.yml",
                docker_runner=Mock(), health_probe=probe, monotonic=clock.monotonic, sleep=clock.sleep)
            self.assertTrue(status["verified"])
            inv = status["observed"]["inventory"]
            self.assertEqual(inv["attempts"], 2)
            self.assertIn("ConnectionResetError", inv["last_failure_reason"])
            self.assertEqual(inv["final_observed_configuration"], runner.NORMAL["inventory"])

    def test_restore_normal_retries_multiple_temporary_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = FakeClock()
            attempts = {"inventory": 0, "payment": 0}
            def probe(service, _timeout_s):
                attempts[service] += 1
                if service == "inventory" and attempts[service] < 3:
                    raise (ConnectionResetError("reset") if attempts[service] == 1 else TimeoutError("timeout"))
                if service == "payment" and attempts[service] == 1:
                    return False, "health_http_status:503", {"status": "starting"}
                return True, "exact_normal_configuration", runner.NORMAL[service]
            status = runner.restore_normal(override_path=Path(directory) / "normal.yml",
                docker_runner=Mock(), health_probe=probe, monotonic=clock.monotonic, sleep=clock.sleep)
            self.assertTrue(status["verified"])
            self.assertEqual(status["observed"]["inventory"]["attempts"], 3)
            self.assertEqual(status["observed"]["payment"]["attempts"], 2)
            self.assertEqual(status["elapsed_s"], 4)

    def test_restore_normal_permanent_http_failure_times_out(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = FakeClock()
            probe = Mock(return_value=(False, "health_http_status:503", {"status": "starting"}))
            with self.assertRaises(runner.RestorationError) as raised:
                runner.restore_normal(override_path=Path(directory) / "normal.yml",
                    docker_runner=Mock(), health_probe=probe, monotonic=clock.monotonic,
                    sleep=clock.sleep)
            status = raised.exception.status
            self.assertFalse(status["verified"])
            self.assertEqual(status["elapsed_s"], 60)
            self.assertEqual(status["observed"]["inventory"]["attempts"], 30)
            self.assertEqual(status["observed"]["inventory"]["last_failure_reason"], "health_http_status:503")

    def test_restore_normal_wrong_configuration_never_counts_as_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = FakeClock()
            probe = Mock(return_value=(False, "fault_mode:latency", {
                "fault_mode": "latency", "delay_min": 0, "delay_max": 0, "failure_rate": 0}))
            with self.assertRaises(runner.RestorationError) as raised:
                runner.restore_normal(override_path=Path(directory) / "normal.yml",
                    docker_runner=Mock(), health_probe=probe, monotonic=clock.monotonic,
                    sleep=clock.sleep)
            self.assertFalse(raised.exception.status["verified"])
            self.assertEqual(raised.exception.status["observed"]["inventory"]["attempts"], 30)
            self.assertEqual(raised.exception.status["observed"]["inventory"]["final_observed_configuration"]["fault_mode"], "latency")

    def test_restore_normal_waits_for_unavailable_service_even_if_other_is_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = FakeClock()
            attempts = {"inventory": 0, "payment": 0}
            def probe(service, _timeout_s):
                attempts[service] += 1
                if service == "payment":
                    raise ConnectionResetError("unavailable")
                return True, "exact_normal_configuration", runner.NORMAL[service]
            with self.assertRaises(runner.RestorationError) as raised:
                runner.restore_normal(override_path=Path(directory) / "normal.yml",
                    docker_runner=Mock(), health_probe=probe, monotonic=clock.monotonic,
                    sleep=clock.sleep)
            status = raised.exception.status
            self.assertFalse(status["verified"])
            self.assertEqual(status["observed"]["inventory"]["attempts"], 1)
            self.assertTrue(status["observed"]["inventory"]["healthy_exact"])
            self.assertEqual(status["observed"]["payment"]["attempts"], 30)
            self.assertIn("ConnectionResetError", status["observed"]["payment"]["last_failure_reason"])

    def test_restore_normal_limits_sequential_probe_to_remaining_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            clock = FakeClock()
            timeouts = []
            def probe(service, timeout_s):
                timeouts.append((service, timeout_s))
                clock.sleep(4 if service == "inventory" else timeout_s)
                return False, f"{service}_still_starting", {"fault_mode": "normal"}
            with self.assertRaises(runner.RestorationError) as raised:
                runner.restore_normal(override_path=Path(directory) / "normal.yml",
                    docker_runner=Mock(), health_probe=probe, readiness_timeout_s=6,
                    poll_interval_s=2, monotonic=clock.monotonic, sleep=clock.sleep)
            status = raised.exception.status
            self.assertEqual(timeouts, [("inventory", 6), ("payment", 2)])
            self.assertEqual(status["elapsed_s"], 6)
            self.assertLessEqual(status["elapsed_s"], 6)
            self.assertEqual(status["observed"]["payment"]["last_failure_reason"], "payment_still_starting")
            self.assertEqual(status["observed"]["payment"]["final_observed_configuration"], {"fault_mode": "normal"})


if __name__ == "__main__":
    unittest.main()
