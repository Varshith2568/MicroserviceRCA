#!/usr/bin/env python3
"""Run only the remaining live-validation scenarios, one at a time.

This module intentionally has no import-time network or Docker activity. Tests
can replace the orchestration dependencies and exercise cleanup without faults.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:  # Support both `python experiments/...py` and package-based unit tests.
    import collect_metrics as collector
except ModuleNotFoundError:  # pragma: no cover - exercised by test import path
    from experiments import collect_metrics as collector

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIOS = PROJECT_DIR / "experiments" / "fault_scenarios.json"
TARGET_IDS = tuple([f"EXP{i:03d}" for i in range(10, 23)] + ["IMPAIR-01", "IMPAIR-02"])
NORMAL = {
    "inventory": {"fault_mode": "normal", "delay_min": 0.0, "delay_max": 0.0, "failure_rate": 0.0},
    "payment": {"fault_mode": "normal", "delay_min": 0.0, "delay_max": 0.0, "failure_rate": 0.0},
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def select_scenarios(path: Path = DEFAULT_SCENARIOS,
                     scenario_ids: tuple[str, ...] = TARGET_IDS) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    by_id = {row.get("experiment_id"): collector.normalize_scenario(row) for row in rows}
    missing = [scenario_id for scenario_id in scenario_ids if scenario_id not in by_id]
    if missing:
        raise ValueError(f"Required scenarios missing: {', '.join(missing)}")
    if len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("Scenario selection contains duplicate IDs")
    selected = [by_id[scenario_id] for scenario_id in scenario_ids]
    for scenario in selected:
        collector.validate_scenario(scenario)
    return selected


def expected_checks(scenario: dict[str, Any], record: dict[str, Any]) -> list[dict[str, Any]]:
    """Expose concise expected/observed values alongside collector rule results."""
    outcome = record.get("request_outcomes", {}).get("order", {})
    observed_codes = outcome.get("http_status_codes", {})
    policy = scenario.get("expected_order_status_codes", {})
    checks = [
        {"check": "order_allowed_status_codes", "expected": policy.get("allowed", []),
         "observed": observed_codes,
         "passed": all(code in {str(x) for x in policy.get("allowed", [])} for code, n in observed_codes.items() if n)},
        {"check": "order_required_status_codes", "expected": policy.get("required", []),
         "observed": observed_codes,
         "passed": all(observed_codes.get(str(code), 0) >= int(policy.get("min_required_status_count", 1))
                        for code in policy.get("required", []))},
    ]
    for service in ("inventory", "payment"):
        expected_health = collector.expected_health(scenario, service)
        checks.append({"check": f"{service}_fault_configuration", "expected": expected_health,
                       "observed": record.get("fault_parameters", {}).get(service),
                       "passed": record.get("fault_parameters", {}).get(service) == expected_health})
        expected_metrics = scenario.get("expected_telemetry", {}).get(service, {}).get("required_metrics", [])
        observed_metrics = record.get("telemetry", {}).get(service, {})
        checks.append({"check": f"{service}_required_telemetry", "expected": expected_metrics,
                       "observed": {name: observed_metrics.get(name) for name in expected_metrics},
                       "passed": all(observed_metrics.get(name) is not None for name in expected_metrics)})
        reach = scenario.get("expected_service_reachability", {}).get(service, {})
        observed_reach = record.get("telemetry_quality", {}).get("service_reachability", {}).get(service)
        downstream = outcome.get("downstream_outcomes", {}).get(service, {})
        checks.append({"check": f"{service}_reachability", "expected": reach,
                       "observed": {"state": observed_reach, "requests": downstream.get("attempted")},
                       "passed": (observed_reach == reach.get("state") if observed_reach is not None else None)})
        allowed_downstream = {str(code) for code in scenario.get("expected_downstream_statuses", {}).get(service, [])}
        downstream_codes = downstream.get("http_status_codes", {})
        downstream_seen = {str(code) for code, count in downstream_codes.items() if count}
        downstream_checked = "attempted" in downstream or "http_status_codes" in downstream
        downstream_ok = downstream_seen.issubset(allowed_downstream)
        if downstream.get("client_timeouts", 0):
            downstream_ok = downstream_ok and "timeout" in allowed_downstream
        if downstream.get("client_errors", 0):
            downstream_ok = downstream_ok and "client_error" in allowed_downstream
        checks.append({"check": f"{service}_downstream_status", "expected": sorted(allowed_downstream),
                       "observed": downstream, "passed": downstream_ok if downstream_checked else None})
        expected_classes = scenario.get("expected_service_status_classes", {}).get(service)
        if expected_classes is not None:
            classes_ok = all(int(code) // 100 in expected_classes for code in downstream_seen if code.isdigit())
            checks.append({"check": f"{service}_downstream_status_classes", "expected": expected_classes,
                           "observed": sorted(downstream_seen), "passed": classes_ok if downstream_checked else None})
    quality = record.get("telemetry_quality", {})
    quality_expected = scenario.get("validation", {})
    coverage = quality.get("scrape_coverage_ratio")
    checks.append({"check": "telemetry_scrape_coverage", "expected": quality_expected.get("scrape_coverage_min"),
                   "observed": coverage,
                   "passed": (coverage is not None and coverage >= float(quality_expected.get("scrape_coverage_min", 0))
                              and coverage <= 1.0) if coverage is not None else None})
    max_age = float(quality_expected.get("max_sample_age_s", 20))
    ages = quality.get("sample_age_by_service", {})
    checks.append({"check": "telemetry_sample_age", "expected_max_age_s": max_age, "observed": ages,
                   "passed": (set(ages) == set(collector.SERVICE_URLS)
                              and all(age is not None and age <= max_age for age in ages.values())) if ages else None})
    target_up = quality.get("target_up_by_service", {})
    checks.append({"check": "telemetry_targets_up", "expected": {s: 1 for s in collector.SERVICE_URLS},
                   "observed": target_up,
                   "passed": all(target_up.get(s) == 1 for s in collector.SERVICE_URLS) if target_up else None})
    impairment_expected = scenario.get("telemetry_impairment")
    impairment_observed = quality.get("impairment_condition")
    impairment_statuses = {name: state for name, state in quality.get("query_status", {}).items()
                           if state == "intentionally_impaired"}
    impairment_ok = (impairment_observed == impairment_expected if impairment_expected else not impairment_observed)
    if impairment_expected and impairment_expected.get("kind") == "mask_metric_family":
        service = impairment_expected.get("service")
        impairment_ok = impairment_ok and all(
            quality.get("query_status", {}).get(f"telemetry.{service}.{metric}") == "intentionally_impaired"
            for metric in impairment_expected.get("metrics", []))
    checks.append({"check": "declared_telemetry_impairment", "expected": impairment_expected,
                   "observed": {"condition": impairment_observed, "intentionally_impaired_queries": impairment_statuses},
                   "passed": impairment_ok if "impairment_condition" in quality else None})
    return checks


def _normal_scenario() -> dict[str, Any]:
    return {"experiment_id": "RESTORE-NORMAL", "name": "explicit_normal_restore",
            "inventory_fault": "normal", "inventory_delay_min": 0.0, "inventory_delay_max": 0.0,
            "inventory_failure_rate": 0.0, "payment_fault": "normal", "payment_delay_min": 0.0,
            "payment_delay_max": 0.0, "payment_failure_rate": 0.0}


def observe_normal_service(service: str, *, opener: Callable[..., tuple[int, Any]] | None = None,
                           timeout_s: float = 4.0
                           ) -> tuple[bool, str, dict[str, Any] | None]:
    """Return exact normal status, reason, and the configuration observed."""
    opener = opener or collector.request_json
    status, payload = opener(f"{collector.SERVICE_URLS[service]}/health", timeout=timeout_s)
    expected = NORMAL[service]
    observed = None
    if isinstance(payload, dict):
        observed = {key: payload.get(key) for key in
                    ("fault_mode", "delay_min", "delay_max", "failure_rate")}
        observed["status"] = payload.get("status")
    if status != 200 or not isinstance(payload, dict) or payload.get("status") != "healthy":
        return False, f"health_http_status:{status}", observed
    if payload.get("fault_mode") != "normal":
        return False, f"fault_mode:{payload.get('fault_mode')}", observed
    for key in ("delay_min", "delay_max", "failure_rate"):
        try:
            observed = float(payload.get(key))
        except (TypeError, ValueError):
            return False, f"invalid_{key}:{payload.get(key)!r}", {
                "fault_mode": payload.get("fault_mode"), "delay_min": payload.get("delay_min"),
                "delay_max": payload.get("delay_max"), "failure_rate": payload.get("failure_rate"),
                "status": payload.get("status")}
        if observed != expected[key]:
            return False, f"{key}:{observed}", {
                "fault_mode": payload.get("fault_mode"), "delay_min": payload.get("delay_min"),
                "delay_max": payload.get("delay_max"), "failure_rate": payload.get("failure_rate"),
                "status": payload.get("status")}
    return True, "exact_normal_configuration", {
        "fault_mode": payload.get("fault_mode"), "delay_min": 0.0, "delay_max": 0.0,
        "failure_rate": 0.0, "status": payload.get("status")}


def verify_normal_service(service: str, *, opener: Callable[..., tuple[int, Any]] | None = None
                          ) -> tuple[bool, str]:
    """Keep the one-argument health-check API and require exact normal values."""
    ok, reason, _observed = observe_normal_service(service, opener=opener)
    return ok, reason


class RestorationError(RuntimeError):
    def __init__(self, status: dict[str, Any]):
        self.status = status
        super().__init__("normal restoration readiness timed out: " + "; ".join(status["errors"]))


def restore_normal(*, override_path: Path, project_dir: Path = PROJECT_DIR,
                   docker_runner: Callable[..., Any] = subprocess.run,
                   health_checker: Callable[..., tuple[bool, str]] = verify_normal_service,
                   health_probe: Callable[[str], tuple[bool, str, dict[str, Any] | None]] | None = None,
                   readiness_timeout_s: float = 60.0, poll_interval_s: float = 2.0,
                   monotonic: Callable[[], float] = time.monotonic,
                   sleep: Callable[[float], Any] = time.sleep) -> dict[str, Any]:
    """Apply the independent zero-fault config and verify exact health values."""
    if readiness_timeout_s <= 0 or readiness_timeout_s > 60:
        raise ValueError("readiness_timeout_s must be positive and no greater than 60 seconds")
    if poll_interval_s <= 0:
        raise ValueError("poll_interval_s must be positive")
    scenario = _normal_scenario()
    command = ["docker", "compose", "-f", str(project_dir / "docker-compose.yml"),
               "-f", str(override_path), "up", "-d", "--no-build", "inventory", "payment"]
    collector.write_override(override_path, scenario)
    docker_runner(command, cwd=project_dir, check=True)
    started = monotonic()
    deadline = started + readiness_timeout_s
    probe = health_probe
    if probe is None and health_checker is verify_normal_service:
        probe = lambda service, timeout_s: observe_normal_service(service, timeout_s=timeout_s)
    service_state = {service: {"expected": NORMAL[service], "healthy_exact": False,
                               "attempts": 0, "elapsed_s": 0.0, "final_observed_configuration": None,
                               "last_failure_reason": None} for service in ("inventory", "payment")}
    while not all(state["healthy_exact"] for state in service_state.values()):
        now = monotonic()
        if now > deadline:
            break
        for service, state in service_state.items():
            if state["healthy_exact"]:
                continue
            probe_started = monotonic()
            remaining = deadline - probe_started
            if remaining <= 0:
                break
            state["attempts"] += 1
            try:
                if probe is not None:
                    ok, reason, observed = probe(service, remaining)
                else:
                    ok, reason = health_checker(service)
                    observed = None
            except Exception as error:
                ok, reason, observed = False, f"{type(error).__name__}:{error}", None
            probe_finished = monotonic()
            if probe_finished > deadline:
                ok = False
                reason = "readiness_deadline_exceeded_during_health_probe"
            state["healthy_exact"] = bool(ok)
            if observed is not None:
                state["final_observed_configuration"] = observed
            if not ok:
                state["last_failure_reason"] = reason
            state["elapsed_s"] = max(0.0, min(probe_finished - started, readiness_timeout_s))
        if all(state["healthy_exact"] for state in service_state.values()):
            break
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        sleep(min(poll_interval_s, remaining))
    elapsed = max(0.0, monotonic() - started)
    for state in service_state.values():
        state["elapsed_s"] = elapsed if not state["healthy_exact"] else state["elapsed_s"]
        if not state["healthy_exact"] and state["last_failure_reason"] is None:
            state["last_failure_reason"] = "readiness_deadline_exceeded_without_health_response"
    errors = [f"{service}:{state['last_failure_reason']}" for service, state in service_state.items()
              if not state["healthy_exact"]]
    status = {"attempted": True, "verified": not errors, "observed": service_state,
              "errors": errors, "elapsed_s": elapsed, "completed_utc": utc_now()}
    if errors:
        raise RestorationError(status)
    return status


def append_result(path: Path, result: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run(*, output_dir: Path, scenario_path: Path = DEFAULT_SCENARIOS,
        project_dir: Path = PROJECT_DIR, docker_runner: Callable[..., Any] = subprocess.run,
        apply_fn: Callable[..., Any] | None = None,
        health_checker: Callable[..., tuple[bool, str]] = verify_normal_service,
        trial_runner: Callable[..., dict[str, Any]] | None = None,
        restore_fn: Callable[..., dict[str, Any]] | None = None,
        scenario_ids: tuple[str, ...] = TARGET_IDS) -> dict[str, Any]:
    """Sequential runner. Output must be a new directory; no resume/overwrite."""
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    scenarios = select_scenarios(scenario_path, scenario_ids)
    output_dir.mkdir(parents=True, exist_ok=False)
    results_path = output_dir / "scenario-results.jsonl"
    override_dir = output_dir / "compose-overrides"
    override_dir.mkdir(exist_ok=False)
    trial_runner = trial_runner or collector.execute_trial
    apply_fn = apply_fn or collector.apply_fault_modes
    restore_fn = restore_fn or restore_normal
    campaign_id = str(uuid.uuid4())
    interrupted = False
    old_handlers: dict[int, Any] = {}

    def on_signal(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"signal {signum}")

    for sig in (signal.SIGINT, signal.SIGTERM):
        old_handlers[sig] = signal.signal(sig, on_signal)
    try:
        preflight = {}
        for service in ("inventory", "payment"):
            try:
                ok, reason = health_checker(service)
            except Exception as error:
                ok, reason = False, f"health_check_exception:{type(error).__name__}:{error}"
            preflight[service] = {"expected": NORMAL[service], "healthy_exact": bool(ok), "reason": reason}
        preflight_restore = None
        if not all(item["healthy_exact"] for item in preflight.values()):
            try:
                preflight_restore = restore_fn(
                    override_path=override_dir / "preflight-normal.yml", project_dir=project_dir,
                    docker_runner=docker_runner)
            except BaseException as error:
                preflight_restore = {"attempted": True, "verified": False,
                                     "errors": [f"{type(error).__name__}:{error}"]}
            append_result(results_path, {"event": "preflight", "completed_utc": utc_now(),
                "observed_normal_configuration": preflight, "restoration": preflight_restore,
                "status": "passed" if preflight_restore.get("verified") else "failed"})
            if not preflight_restore.get("verified"):
                raise RuntimeError("normal preflight restoration failed; no scenarios activated")
        else:
            append_result(results_path, {"event": "preflight", "completed_utc": utc_now(),
                "observed_normal_configuration": preflight, "restoration": None, "status": "passed"})
        for index, scenario in enumerate(scenarios, 1):
            trial_id = str(uuid.uuid4())
            override_path = override_dir / f"{index:02d}-{scenario['experiment_id']}.yml"
            started = utc_now()
            record = None
            reasons: list[str] = []
            status = "failed"
            restored: dict[str, Any] | None = None
            unexpected_error: BaseException | None = None
            try:
                apply_fn(scenario, override_path, project_dir=project_dir, runner=docker_runner)
                record = trial_runner(scenario, campaign_id=campaign_id, run_id=campaign_id,
                    trial_id=trial_id, repetition=1, trial_order=index, campaign_dir=override_dir,
                    duration_s=float(scenario["traffic_profile"]["duration_s"]),
                    rate_rps=float(scenario["traffic_profile"]["rate_rps"]),
                    timeout_s=float(scenario["traffic_profile"]["client_timeout_s"]),
                    min_requests=int(scenario["traffic_profile"]["min_requests"]),
                    warmup_s=float(scenario["traffic_profile"]["warmup_s"]),
                    max_in_flight=int(scenario["traffic_profile"]["max_in_flight"]), docker=False)
                reasons = collector.validate_trial(record,
                    min_requests=int(scenario["traffic_profile"]["min_requests"]),
                    min_coverage=float(scenario.get("validation", {}).get("scrape_coverage_min", 1.0)),
                    max_sample_age_s=float(scenario.get("validation", {}).get("max_sample_age_s", 20)))
                reasons.extend(record.get("exclusion_reasons", []))
                reasons = list(dict.fromkeys(reasons))
                status = "passed" if not reasons else "failed"
            except BaseException as error:
                reasons.append(f"runner_exception:{type(error).__name__}:{error}")
                unexpected_error = error
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    interrupted = True
            finally:
                try:
                    restored = restore_fn(override_path=override_path, project_dir=project_dir,
                                          docker_runner=docker_runner)
                except BaseException as error:
                    restored = getattr(error, "status", None) or {
                        "attempted": True, "verified": False,
                        "errors": [f"{type(error).__name__}:{error}"]}
                    reasons.append(f"restoration_failed:{type(error).__name__}:{error}")
                    status = "restoration_failed"
            result = {"scenario_id": scenario["experiment_id"], "scenario_name": scenario["name"],
                      "trial_id": trial_id, "started_utc": started, "completed_utc": utc_now(),
                      "status": status, "expected": {"faults": {s: collector.expected_health(scenario, s)
                          for s in ("inventory", "payment")}, "reachability": scenario.get("expected_service_reachability"),
                          "order_status_codes": scenario.get("expected_order_status_codes"),
                          "downstream_statuses": scenario.get("expected_downstream_statuses"),
                          "service_status_classes": scenario.get("expected_service_status_classes"),
                          "telemetry": scenario.get("expected_telemetry"),
                          "telemetry_impairment": scenario.get("telemetry_impairment")},
                      "observed_checks": expected_checks(scenario, record or {}),
                      "raw_evidence": record, "validation_reasons": list(dict.fromkeys(reasons)),
                      "restoration": restored}
            append_result(results_path, result)
            if restored is None or not restored.get("verified"):
                raise RuntimeError(f"Restoration failed after {scenario['experiment_id']}; stopping")
            if unexpected_error is not None and not interrupted:
                raise RuntimeError(
                    f"Unexpected execution error in {scenario['experiment_id']} after successful restoration; stopping"
                ) from unexpected_error
            if interrupted:
                break
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    return {"campaign_id": campaign_id, "results_file": str(results_path),
            "selected_scenarios": [s["experiment_id"] for s in scenarios],
            "interrupted": interrupted}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New isolated directory; must not already exist")
    parser.add_argument("--scenario-file", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--scenario-ids", nargs="+", metavar="SCENARIO_ID",
                        help="Scenario IDs to run, in the supplied order (default: all 15 targeted scenarios)")
    args = parser.parse_args(argv)
    try:
        result = run(output_dir=args.output_dir, scenario_path=args.scenario_file,
                     scenario_ids=tuple(args.scenario_ids) if args.scenario_ids else TARGET_IDS)
        print(json.dumps(result, indent=2))
        return 130 if result["interrupted"] else 0
    except KeyboardInterrupt:
        print("Interrupted; cleanup attempted and recorded.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"TARGETED VALIDATION FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
