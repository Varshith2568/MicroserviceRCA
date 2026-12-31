#!/usr/bin/env python3
"""Resumable, auditable Microservice RCA experiment collector.

The JSONL checkpoint is the source of truth. CSV files in a campaign are
materialized views and are written only after collection completes.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from concurrent.futures import FIRST_COMPLETED
import hashlib
import io
import json
import math
import os
import platform
import re
import random
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SCENARIOS = PROJECT_DIR / "experiments" / "fault_scenarios.json"
PROMETHEUS_URL = "http://localhost:9090"
SERVICE_URLS = {
    "order": "http://localhost:8001",
    "payment": "http://localhost:8002",
    "inventory": "http://localhost:8003",
}
TRAFFIC_URLS = {"order": f"{SERVICE_URLS['order']}/order"}
HANDLER_PATHS = {"order": "/order", "payment": "/pay", "inventory": "/stock"}
METRIC_INITIALIZATION_URLS = {service: f"{SERVICE_URLS[service]}{path}"
                               for service, path in HANDLER_PATHS.items()}
METRICS_WINDOW_SECONDS = 60
SCRAPE_INTERVAL_SECONDS = 5
DEFAULT_TRAFFIC_DURATION_SECONDS = 60
DEFAULT_WARMUP_SECONDS = 10
DEFAULT_TRAFFIC_RATE_RPS = 1.0
DEFAULT_MAX_IN_FLIGHT = 4
DEFAULT_MIN_REQUESTS = 10
DEFAULT_CLIENT_TIMEOUT_SECONDS = 10.0
SERVICE_TELEMETRY_FEATURES = ("request_count", "http_request_count", "avg_latency_s", "error_count", "error_ratio")
SCHEMA_VERSION = "trial-v2"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prometheus_duration(seconds: int | float) -> str:
    """Format a positive duration using Prometheus-compatible integer units."""
    try:
        value = float(seconds)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid Prometheus duration: {seconds!r}") from error
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Prometheus duration must be finite and positive: {seconds!r}")
    if value.is_integer():
        return f"{int(value)}s"
    milliseconds = math.ceil(value * 1000)
    return f"{milliseconds}ms"


def _window_for_service(window: int | float | dict[str, float], service: str) -> str:
    seconds = window.get(service, METRICS_WINDOW_SECONDS) if isinstance(window, dict) else window
    return prometheus_duration(seconds)


def isolated_query_windows(baseline_epoch_by_service: dict[str, float], evaluation_epoch: float,
                           *, offset_s: float = 0) -> dict[str, float]:
    """Build ranges whose left edge includes only each trial's fresh baseline scrape."""
    effective_end = evaluation_epoch - offset_s
    windows = {}
    for service, baseline in baseline_epoch_by_service.items():
        if baseline >= effective_end:
            raise ValueError(f"Telemetry evaluation precedes the {service} baseline scrape")
        # Prometheus range selectors are left-open; one millisecond includes the exact baseline sample.
        windows[service] = math.ceil((effective_end - baseline + 0.001) * 1000) / 1000
    return windows


def expected_scrape_count(baseline_epoch: float, latest_scrape_epoch: float,
                          interval_s: float = SCRAPE_INTERVAL_SECONDS) -> int:
    """Expected scrape samples including both recorded endpoint scrapes.

    Both endpoints are actual scrape timestamps. The nearest integral cadence
    count is used to account for millisecond rounding and scrape scheduling
    jitter; the range selector includes the baseline via its 1 ms margin.
    """
    if not all(math.isfinite(float(value)) for value in (baseline_epoch, latest_scrape_epoch, interval_s)):
        raise ValueError("scrape boundaries and interval must be finite")
    if interval_s <= 0 or latest_scrape_epoch < baseline_epoch:
        raise ValueError("invalid scrape interval or reversed scrape boundaries")
    intervals = round((latest_scrape_epoch - baseline_epoch) / interval_s)
    return max(1, intervals + 1)


def endpoint_queries(window: int | float | dict[str, float] = METRICS_WINDOW_SECONDS,
                     *, offset_s: float = 0,
                     telemetry_services: set[str] | None = None) -> dict[str, str]:
    """PromQL for prometheus-fastapi-instrumentator default metric names.

    The Instrumentator default exposes http_request_duration_seconds_{sum,count}
    and http_requests_total, grouped with `job`, `handler`, and `status` labels.
    These selectors must be confirmed against a live scrape before the pilot.
    """
    queries: dict[str, str] = {}
    for service, handler in (("order", "/order"), ("payment", "/pay"), ("inventory", "/stock")):
        interval = _window_for_service(window, service)
        if not math.isfinite(float(offset_s)) or float(offset_s) < 0:
            raise ValueError(f"Prometheus offset must be finite and nonnegative: {offset_s!r}")
        offset = f" offset {prometheus_duration(offset_s)}" if offset_s > 0 else ""
        if telemetry_services is None or service in telemetry_services:
            selector = f'job="{service}",handler="{handler}"'
            prefix = f"telemetry.{service}"
            queries[f"{prefix}.request_count"] = f"sum(increase(http_request_duration_seconds_count{{{selector}}}[{interval}]{offset}))"
            queries[f"{prefix}.http_request_count"] = f"sum(increase(http_requests_total{{{selector}}}[{interval}]{offset}))"
            queries[f"{prefix}.avg_latency_s"] = (
                f"sum(increase(http_request_duration_seconds_sum{{{selector}}}[{interval}]{offset})) / "
                f"clamp_min(sum(increase(http_request_duration_seconds_count{{{selector}}}[{interval}]{offset})), 1)"
            )
            queries[f"{prefix}.error_count"] = (
                f"sum(increase(http_requests_total{{{selector},status=~\"5..\"}}[{interval}]{offset})) or vector(0)"
            )
            queries[f"{prefix}.error_ratio"] = (
                f"(sum(increase(http_requests_total{{{selector},status=~\"5..\"}}[{interval}]{offset})) or vector(0)) / "
                f"clamp_min(sum(increase(http_requests_total{{{selector}}}[{interval}]{offset})), 1)"
            )
        queries[f"quality.{service}.scrapes"] = f"count_over_time(up{{job=\"{service}\"}}[{interval}]{offset})"
        up_selector = f'up{{job="{service}"}}{offset}'
        queries[f"quality.{service}.sample_age_s"] = f"max(time() - timestamp({up_selector}))"
        queries[f"quality.{service}.last_scrape_timestamp"] = f"max(timestamp({up_selector}))"
        queries[f"quality.{service}.target_up"] = f"min(up{{job=\"{service}\"}})"
    return queries


def request_json(url: str, *, timeout: float, data: bytes | None = None) -> tuple[int, Any]:
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return response.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        body = error.read()
        try:
            parsed = json.loads(body) if body else {}
        except (ValueError, UnicodeDecodeError):
            parsed = {}
        return error.code, parsed


def query_prometheus(query: str, *, evaluation_time: float, base_url: str = PROMETHEUS_URL,
                     timeout: float = 10) -> tuple[float | None, float | None, str]:
    params = urllib.parse.urlencode({"query": query, "time": evaluation_time})
    status, payload = request_json(f"{base_url.rstrip('/')}/api/v1/query?{params}", timeout=timeout)
    if status != 200 or payload.get("status") != "success":
        return None, None, f"http_{status}:{payload.get('error', 'query_failed')}"
    data = payload.get("data", {})
    results = data.get("result", [])
    if len(results) != 1:
        return None, None, "empty_result" if not results else "non_scalar_result"
    sample = results[0].get("value", [])
    try:
        timestamp, value = float(sample[0]), float(sample[1])
    except (IndexError, TypeError, ValueError):
        return None, None, "malformed_sample"
    if not math.isfinite(value) or not math.isfinite(timestamp):
        return None, None, "non_finite_sample"
    return value, timestamp, "success"


def verify_prometheus_metrics(metrics_url: str) -> dict[str, Any]:
    """Read the live exposition and report names/labels used by our queries."""
    with urllib.request.urlopen(metrics_url, timeout=5) as response:
        exposition = response.read().decode("utf-8", errors="replace")
    names = set()
    label_keys: dict[str, set[str]] = {}
    for line in exposition.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split()[0]
        names.add(name)
        if "{" in line:
            label_text = line.split("{", 1)[1].split("}", 1)[0]
            label_keys.setdefault(name, set()).update(re.findall(r"(?:^|,)\s*([A-Za-z_][A-Za-z0-9_]*)=", label_text))
    expected = {"http_requests_total", "http_request_duration_seconds_sum", "http_request_duration_seconds_count"}
    return {"metric_names": sorted(names & expected), "missing_expected_names": sorted(expected - names),
            "labels": {name: sorted(keys) for name, keys in label_keys.items() if name in expected},
            "missing_expected_labels": {name: sorted(required - label_keys.get(name, set())) for name, required in {
                "http_requests_total": {"handler", "status"},
                "http_request_duration_seconds_sum": {"handler"},
                "http_request_duration_seconds_count": {"handler"}}.items()
                if not required.issubset(label_keys.get(name, set()))},
            "exposition_sha256": hashlib.sha256(exposition.encode()).hexdigest()}


def normalize_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    result = dict(scenario)
    result.setdefault("experiment_id", result.get("scenario_id", ""))
    result.setdefault("name", result.get("scenario_name", result["experiment_id"]))
    for service in ("inventory", "payment"):
        mode_key = f"{service}_fault"
        if mode_key not in result:
            cause = next((c for c in result.get("causes", []) if c.get("service") == service), None)
            result[mode_key] = cause.get("fault_type", "normal") if cause else "normal"
            if cause and "severity" in cause:
                severity = cause["severity"]
                if result[mode_key] == "latency" and isinstance(severity, (float, int)):
                    result[f"{service}_delay_min"] = result[f"{service}_delay_max"] = float(severity)
                elif result[mode_key] == "intermittent_error" and isinstance(severity, (float, int)):
                    result[f"{service}_failure_rate"] = float(severity)
        result.setdefault(f"{service}_delay_min", 0.0)
        result.setdefault(f"{service}_delay_max", 0.0)
        result.setdefault(f"{service}_failure_rate", 0.3)
    result.setdefault("expected_root_cause", "multiple" if sum(result[k] != "normal" for k in ("inventory_fault", "payment_fault")) > 1 else next((s for s in ("inventory", "payment") if result[f"{s}_fault"] != "normal"), "none"))
    result.setdefault("scenario_version", "legacy-v1")
    result.setdefault("traffic_profile", {
        "profile_id": "nominal_order_v2", "duration_s": DEFAULT_TRAFFIC_DURATION_SECONDS,
        "warmup_s": DEFAULT_WARMUP_SECONDS, "rate_rps": DEFAULT_TRAFFIC_RATE_RPS,
        "max_in_flight": DEFAULT_MAX_IN_FLIGHT, "client_timeout_s": DEFAULT_CLIENT_TIMEOUT_SECONDS,
        "min_requests": DEFAULT_MIN_REQUESTS,
    })
    result.setdefault("expected_service_reachability", default_service_reachability(result))
    result.setdefault("expected_order_status_codes", default_order_status_codes(result))
    result.setdefault("expected_downstream_statuses", default_downstream_statuses(result))
    result.setdefault("expected_telemetry", default_expected_telemetry(result))
    return result


def default_service_reachability(scenario: dict[str, Any]) -> dict[str, dict[str, Any]]:
    inventory_fault = scenario.get("inventory_fault", "normal")
    inventory_blocks_payment = (inventory_fault == "error" or
        (inventory_fault == "latency" and float(scenario.get("inventory_delay_min", 0)) >= 3.0))
    threshold = int(scenario.get("traffic_profile", {}).get("min_requests", DEFAULT_MIN_REQUESTS))
    return {
        "order": {"state": "reached", "min_requests": threshold},
        "inventory": {"state": "reached", "min_requests": threshold},
        "payment": {"state": "not_reached", "min_requests": 0} if inventory_blocks_payment else
                   {"state": "reached", "min_requests": threshold},
    }


def default_order_status_codes(scenario: dict[str, Any]) -> dict[str, Any]:
    inventory_fault = scenario.get("inventory_fault", "normal")
    payment_fault = scenario.get("payment_fault", "normal")
    if inventory_fault == "latency" and float(scenario.get("inventory_delay_min", 0)) >= 3.0:
        allowed = [504]
    elif inventory_fault in {"error", "intermittent_error"} or payment_fault in {"error", "intermittent_error"}:
        allowed = [200, 502]
    elif payment_fault == "latency" and float(scenario.get("payment_delay_min", 0)) >= 3.0:
        allowed = [504]
    else:
        allowed = [200]
    required = [502] if inventory_fault == "error" or payment_fault == "error" else [504] if allowed == [504] else []
    return {"allowed": allowed, "required": required,
            "max_client_timeout_fraction": 0.1}


def default_downstream_statuses(scenario: dict[str, Any]) -> dict[str, list[str]]:
    expected = {}
    reach = scenario.get("expected_service_reachability", default_service_reachability(scenario))
    for service in ("inventory", "payment"):
        if reach.get(service, {}).get("state") != "reached":
            expected[service] = []
            continue
        fault = scenario.get(f"{service}_fault", "normal")
        delay_min = float(scenario.get(f"{service}_delay_min", 0))
        if fault == "latency" and delay_min >= 3.0:
            expected[service] = ["timeout"]
        elif fault == "error":
            expected[service] = ["503"]
        elif fault == "intermittent_error":
            expected[service] = ["200", "503"]
        else:
            expected[service] = ["200"]
    return expected


def default_expected_telemetry(scenario: dict[str, Any]) -> dict[str, dict[str, list[str]]]:
    reach = scenario.get("expected_service_reachability", default_service_reachability(scenario))
    impairment = scenario.get("telemetry_impairment") or {}
    expected = {}
    for service in SERVICE_URLS:
        if reach.get(service, {}).get("state") != "reached":
            expected[service] = {"required_metrics": [], "intentionally_impaired": []}
            continue
        required = list(SERVICE_TELEMETRY_FEATURES)
        masked = impairment.get("metrics", []) if impairment.get("kind") == "mask_metric_family" and impairment.get("service") == service else []
        expected[service] = {"required_metrics": [m for m in required if m not in masked],
                             "intentionally_impaired": list(masked)}
    return expected


def validate_scenario(scenario: dict[str, Any]) -> None:
    if not scenario.get("experiment_id") or not scenario.get("name"):
        raise ValueError("Every scenario requires experiment_id/scenario_id and name")
    modes = {"normal", "latency", "error", "intermittent_error"}
    for service in ("inventory", "payment"):
        mode = scenario[f"{service}_fault"]
        low, high = float(scenario[f"{service}_delay_min"]), float(scenario[f"{service}_delay_max"])
        rate = float(scenario[f"{service}_failure_rate"])
        if mode not in modes or low < 0 or high < low or not 0 <= rate <= 1:
            raise ValueError(f"Invalid fault configuration for {service}: {scenario}")
    profile = scenario.get("traffic_profile", {})
    for key in ("duration_s", "warmup_s", "rate_rps", "client_timeout_s", "min_requests"):
        if key not in profile or float(profile[key]) <= 0:
            raise ValueError(f"Scenario {scenario['experiment_id']} requires positive traffic_profile.{key}")
    if int(profile.get("max_in_flight", 0)) < 1:
        raise ValueError(f"Scenario {scenario['experiment_id']} requires traffic_profile.max_in_flight >= 1")
    reach = scenario.get("expected_service_reachability", {})
    for service in SERVICE_URLS:
        spec = reach.get(service, {})
        if spec.get("state") not in {"reached", "not_reached", "not_applicable"}:
            raise ValueError(f"Scenario {scenario['experiment_id']} has invalid reachability for {service}")
        if int(spec.get("min_requests", -1)) < 0:
            raise ValueError(f"Scenario {scenario['experiment_id']} requires a nonnegative {service} request threshold")
    impairment = scenario.get("telemetry_impairment")
    if impairment and impairment.get("kind") not in {"mask_metric_family", "stale_snapshot"}:
        raise ValueError(f"Unsupported telemetry impairment in {scenario['experiment_id']}")


def expected_health(scenario: dict[str, Any], service: str) -> dict[str, Any]:
    return {"fault_mode": scenario[f"{service}_fault"],
            "delay_min": float(scenario[f"{service}_delay_min"]),
            "delay_max": float(scenario[f"{service}_delay_max"]),
            "failure_rate": float(scenario[f"{service}_failure_rate"])}


def health_matches(actual: dict[str, Any], expected: dict[str, Any], tolerance: float = 1e-6) -> bool:
    for key, value in expected.items():
        observed = actual.get(key)
        try:
            if isinstance(value, float):
                if abs(float(observed) - value) > tolerance:
                    return False
            elif observed != value:
                return False
        except (TypeError, ValueError):
            return False
    return True


def write_override(path: Path, scenario: dict[str, Any]) -> None:
    # Numeric values are validated above; quote all values to keep YAML types stable.
    path.write_text(
        "services:\n"
        "  inventory:\n    environment:\n"
        f"      INVENTORY_FAULT_MODE: \"{scenario['inventory_fault']}\"\n"
        f"      INVENTORY_FAULT_DELAY_MIN: \"{scenario['inventory_delay_min']}\"\n"
        f"      INVENTORY_FAULT_DELAY_MAX: \"{scenario['inventory_delay_max']}\"\n"
        f"      INVENTORY_FAILURE_RATE: \"{scenario['inventory_failure_rate']}\"\n"
        "  payment:\n    environment:\n"
        f"      FAULT_MODE: \"{scenario['payment_fault']}\"\n"
        f"      FAULT_DELAY_MIN: \"{scenario['payment_delay_min']}\"\n"
        f"      FAULT_DELAY_MAX: \"{scenario['payment_delay_max']}\"\n"
        f"      FAILURE_RATE: \"{scenario['payment_failure_rate']}\"\n",
        encoding="utf-8")


def apply_fault_modes(scenario: dict[str, Any], override_path: Path, *, project_dir: Path = PROJECT_DIR,
                      runner=subprocess.run) -> None:
    write_override(override_path, scenario)
    runner(["docker", "compose", "-f", str(project_dir / "docker-compose.yml"), "-f", str(override_path),
            "up", "-d", "--no-build", "inventory", "payment"], cwd=project_dir, check=True)


def ensure_stack(*, project_dir: Path = PROJECT_DIR, runner=subprocess.run) -> None:
    """Start existing images if needed; collection never rebuilds containers."""
    runner(["docker", "compose", "-f", str(project_dir / "docker-compose.yml"), "up", "-d", "--no-build"],
           cwd=project_dir, check=True)


def _target_scrape_epoch(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    except ValueError:
        return None


class PrometheusTargetReadinessError(RuntimeError):
    def __init__(self, message: str, observed: dict[str, Any] | None = None):
        self.observed = observed or {}
        super().__init__(message)


def verify_prometheus_targets(*, base_url: str = PROMETHEUS_URL, opener=request_json,
                              min_last_scrape_epoch: float | None = None) -> dict[str, Any]:
    status, payload = opener(f"{base_url.rstrip('/')}/api/v1/targets", timeout=5)
    if status != 200 or payload.get("status") != "success":
        raise PrometheusTargetReadinessError(f"prometheus_targets_unavailable:http_{status}")
    required = {"order", "payment", "inventory"}
    observed = {}
    for target in payload.get("data", {}).get("activeTargets", []):
        job = target.get("labels", {}).get("job")
        if job in required:
            last_scrape = target.get("lastScrape")
            observed[job] = {"health": target.get("health"), "last_error": target.get("lastError", ""),
                             "last_scrape": last_scrape,
                             "last_scrape_epoch": _target_scrape_epoch(last_scrape)}
    failures = sorted(job for job in required if observed.get(job, {}).get("health") != "up" or
                      observed.get(job, {}).get("last_error"))
    if failures:
        raise PrometheusTargetReadinessError(
            f"prometheus_target_down_or_unverified:{','.join(failures)}", observed)
    if min_last_scrape_epoch is not None:
        stale = sorted(job for job in required
                       if observed.get(job, {}).get("last_scrape_epoch") is None or
                       observed[job]["last_scrape_epoch"] < min_last_scrape_epoch)
        if stale:
            raise PrometheusTargetReadinessError(
                f"prometheus_target_scrape_not_fresh_after_activation:{','.join(stale)}", observed)
    return observed


def wait_for_prometheus_targets(*, base_url: str = PROMETHEUS_URL, opener=request_json,
                                timeout_s: float = 20, poll_interval_s: float = 1,
                                min_last_scrape_epoch: float | None = None,
                                monotonic=time.monotonic, sleep=time.sleep) -> dict[str, Any]:
    deadline = monotonic() + timeout_s
    while True:
        try:
            return verify_prometheus_targets(base_url=base_url, opener=opener,
                                             min_last_scrape_epoch=min_last_scrape_epoch)
        except Exception as error:
            if monotonic() >= deadline:
                if isinstance(error, PrometheusTargetReadinessError):
                    raise
                raise PrometheusTargetReadinessError(str(error)) from error
            sleep(min(poll_interval_s, max(0.0, deadline - monotonic())))


def check_health(service: str, scenario: dict[str, Any], *, opener=request_json, timeout: float = 4,
                 attempts: int = 30, poll_interval: float = 2) -> tuple[bool, str]:
    url = f"{SERVICE_URLS[service]}/health"
    expected = expected_health(scenario, service) if service != "order" else {"status": "healthy"}
    last_reason = "health_unavailable"
    for attempt in range(attempts):
        try:
            status, payload = opener(url, timeout=timeout)
            if status == 200 and isinstance(payload, dict) and health_matches(payload, expected):
                return True, "ok"
            last_reason = f"health_http_status:{status}" if status != 200 else f"health_configuration_mismatch:{service}"
        except Exception as error:  # network failures are auditable invalid trials
            last_reason = f"health_request_failed:{type(error).__name__}:{error}"
        if attempt + 1 < attempts:
            time.sleep(poll_interval)
    return False, last_reason


def perform_request(url: str, timeout: float) -> dict[str, Any]:
    def downstream(headers) -> dict[str, str]:
        result = {}
        for service in ("inventory", "payment"):
            status = headers.get(f"X-{service.title()}-Status")
            if status is not None:
                result[service] = status
        service = headers.get("X-Downstream-Service")
        outcome = headers.get("X-Downstream-Outcome")
        if service and outcome:
            result[service] = outcome
        return result
    started = time.monotonic()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "microservice-rca-collector/2"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
            return {"status": response.status, "error": None, "latency_s": time.monotonic() - started,
                    "downstream_outcomes": downstream(response.headers)}
    except urllib.error.HTTPError as error:
        error.read()
        return {"status": error.code, "error": None, "latency_s": time.monotonic() - started,
                "downstream_outcomes": downstream(error.headers)}
    except Exception as error:
        timeout_error = isinstance(error, (TimeoutError, socket.timeout)) or "timed out" in str(error).lower()
        return {"status": 0, "error": "timeout" if timeout_error else type(error).__name__,
                "latency_s": time.monotonic() - started}


def _account_response(outcome: Counter, result: dict[str, Any], downstream_outcomes: dict[str, Counter] | None = None) -> None:
    status = int(result.get("status", 0))
    outcome["attempted"] += 1
    if status:
        outcome["responses_received"] += 1
        outcome[f"http_{status // 100}xx" if status // 100 in (2, 3, 4, 5) else "other_status"] += 1
        outcome[f"status_{status}"] += 1
    else:
        outcome["client_timeouts" if result.get("error") == "timeout" else "client_errors"] += 1
    if downstream_outcomes is not None:
        for service, downstream_status in result.get("downstream_outcomes", {}).items():
            counts = downstream_outcomes.setdefault(service, Counter())
            counts["attempted"] += 1
            if downstream_status == "timeout":
                counts["client_timeouts"] += 1
            elif downstream_status == "client_error":
                counts["client_errors"] += 1
            elif str(downstream_status).isdigit():
                status_code = int(downstream_status)
                counts["responses_received"] += 1
                counts[f"http_{status_code // 100}xx" if status_code // 100 in (2, 3, 4, 5) else "other_status"] += 1
                counts[f"status_{status_code}"] += 1


def generate_traffic(duration_s: float, rate_rps: float, timeout_s: float,
                     *, urls: dict[str, str] = TRAFFIC_URLS, request_fn=perform_request,
                     max_in_flight: int = DEFAULT_MAX_IN_FLIGHT) -> dict[str, Any]:
    """Generate a bounded paced Order flow with limited concurrency."""
    if duration_s <= 0 or rate_rps <= 0 or timeout_s <= 0 or max_in_flight < 1:
        raise ValueError("duration, rate and timeout must be positive; max_in_flight must be >= 1")
    start_mono, start_epoch = time.monotonic(), time.time()
    deadline = start_mono + duration_s
    step = 1.0 / rate_rps
    outcomes = {name: Counter() for name in urls}
    downstream_outcomes: dict[str, Counter] = {}
    attempts = 0
    pending: dict[concurrent.futures.Future, str] = {}
    next_tick = start_mono
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_in_flight) as pool:
        while next_tick < deadline:
            now = time.monotonic()
            if now < next_tick:
                time.sleep(next_tick - now)
            while len(pending) >= max_in_flight and time.monotonic() < deadline:
                completed, _ = concurrent.futures.wait(pending, return_when=FIRST_COMPLETED,
                    timeout=max(0.0, min(deadline - time.monotonic(), next_tick - time.monotonic())))
                for future in completed:
                    name = pending.pop(future)
                    try:
                        result = future.result()
                    except Exception as error:
                        result = {"status": 0, "error": type(error).__name__}
                    _account_response(outcomes[name], result, downstream_outcomes)
                if not completed:
                    break
            now = time.monotonic()
            if now >= deadline:
                break
            if len(pending) >= max_in_flight:
                # Capacity was unavailable at this tick; skip missed slots instead of bursting.
                next_tick = max(next_tick + step, now + step)
                continue
            per_request_timeout = timeout_s
            for name, url in urls.items():
                if len(pending) >= max_in_flight:
                    break
                future = pool.submit(request_fn, url, per_request_timeout)
                pending[future] = name
                attempts += 1
            next_tick += step
        traffic_end_mono = min(time.monotonic(), deadline)
        traffic_end_epoch = start_epoch + (traffic_end_mono - start_mono)
        for future, name in list(pending.items()):
            try:
                result = future.result(timeout=timeout_s + 0.2)
            except Exception as error:
                result = {"status": 0, "error": "timeout" if isinstance(error, TimeoutError) else type(error).__name__}
            _account_response(outcomes[name], result, downstream_outcomes)
    actual_duration = max(0.0, traffic_end_mono - start_mono)
    normalized = {}
    for name, counts in outcomes.items():
        normalized[name] = {key: int(counts.get(key, 0)) for key in
            ("attempted", "responses_received", "client_timeouts", "client_errors", "http_2xx", "http_3xx", "http_4xx", "http_5xx", "other_status")}
        normalized[name]["http_status_codes"] = {str(code.removeprefix("status_")): int(value)
            for code, value in counts.items() if code.startswith("status_")}
    downstream_normalized = {}
    for service, counts in downstream_outcomes.items():
        downstream_normalized[service] = {key: int(counts.get(key, 0)) for key in
            ("attempted", "responses_received", "client_timeouts", "client_errors", "http_2xx", "http_3xx", "http_4xx", "http_5xx", "other_status")}
        downstream_normalized[service]["http_status_codes"] = {str(code.removeprefix("status_")): int(value)
            for code, value in counts.items() if code.startswith("status_")}
    return {"attempts_total": attempts, "actual_duration_s": actual_duration,
            "traffic_start_epoch": start_epoch, "traffic_end_epoch": traffic_end_epoch,
            "achieved_rate_rps": attempts / actual_duration if actual_duration else 0.0,
            "by_endpoint": normalized, "downstream_outcomes": downstream_normalized}


def wait_for_post_traffic_scrapes(measurement_end_epoch: float, *, services=tuple(SERVICE_URLS),
                                  query_fn=query_prometheus, base_url=PROMETHEUS_URL,
                                  timeout_s: float = 30, poll_interval_s: float = 1) -> dict[str, float] | None:
    """Wait until every service has a Prometheus sample after the last request."""
    deadline = time.monotonic() + timeout_s
    while True:
        timestamps: dict[str, float] = {}
        for service in services:
            query = f'max(timestamp(up{{job="{service}"}}))'
            try:
                value, _timestamp, status = query_fn(query, evaluation_time=time.time(), base_url=base_url)
            except Exception:
                value, status = None, "query_exception"
            if status != "success" or value is None or value < measurement_end_epoch:
                break
            timestamps[service] = value
        if len(timestamps) == len(services):
            return timestamps
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll_interval_s)


def wait_for_service_scrapes_after(after_epoch: float, *, services=tuple(SERVICE_URLS),
                                   query_fn=query_prometheus, base_url=PROMETHEUS_URL,
                                   timeout_s: float = 30, poll_interval_s: float = 1) -> dict[str, float] | None:
    """Establish a fresh per-service counter baseline after the prior trial."""
    return wait_for_post_traffic_scrapes(after_epoch, services=services, query_fn=query_fn,
        base_url=base_url, timeout_s=timeout_s, poll_interval_s=poll_interval_s)


def initialize_metric_series(expected_reachability: dict[str, Any], *,
                              request_fn=perform_request,
                              urls: dict[str, str] = METRIC_INITIALIZATION_URLS,
                              timeout_s: float = DEFAULT_CLIENT_TIMEOUT_SECONDS) -> dict[str, Any]:
    """Warm each expected-reachable route once, keeping outcomes outside trial counts."""
    results = {}
    for service in SERVICE_URLS:
        if expected_reachability.get(service, {}).get("state") != "reached":
            continue
        result = request_fn(urls[service], timeout_s)
        results[service] = {"attempted": 1, "status": int(result.get("status", 0)),
                            "error": result.get("error"),
                            "latency_s": float(result.get("latency_s", 0.0))}
    return results


def wait_for_initialized_metric_scrapes(expected_reachability: dict[str, Any], after_epoch: float, *,
                                        query_fn=query_prometheus, base_url=PROMETHEUS_URL,
                                        timeout_s: float = 30, poll_interval_s: float = 1
                                        ) -> dict[str, float] | None:
    """Wait for post-warmup scrapes of required handler counters and histogram series."""
    handlers = {"order": "/order", "payment": "/pay", "inventory": "/stock"}
    required = {service for service in SERVICE_URLS
                if expected_reachability.get(service, {}).get("state") == "reached"}
    deadline = time.monotonic() + timeout_s
    while True:
        baselines: dict[str, float] = {}
        for service in sorted(required):
            selector = f'job="{service}",handler="{handlers[service]}"'
            sample_times = []
            for metric in ("http_requests_total", "http_request_duration_seconds_count",
                           "http_request_duration_seconds_sum"):
                query = f"max(timestamp({metric}{{{selector}}}))"
                try:
                    value, _sample_timestamp, status = query_fn(query, evaluation_time=time.time(), base_url=base_url)
                except Exception:
                    value, status = None, "query_exception"
                if status != "success" or value is None or value < after_epoch:
                    break
                sample_times.append(value)
            if len(sample_times) != 3:
                break
            baselines[service] = min(sample_times)
        if len(baselines) == len(required):
            return baselines
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll_interval_s)


def collect_metrics(evaluation_time: float, *, base_url: str = PROMETHEUS_URL,
                   queries: dict[str, str] | None = None, query_fn=query_prometheus,
                   max_age_s: float = 20) -> tuple[dict[str, Any], dict[str, Any]]:
    values, statuses, timestamps = {}, {}, []
    for name, query in (queries or endpoint_queries()).items():
        try:
            value, timestamp, status = query_fn(query, evaluation_time=evaluation_time, base_url=base_url)
        except Exception as error:
            value, timestamp, status = None, None, f"query_exception:{type(error).__name__}"
        values[name] = value
        statuses[name] = status
        if timestamp is not None:
            timestamps.append(timestamp)
            if evaluation_time - timestamp > max_age_s:
                statuses[name] = "stale_sample"
    return values, {"statuses": statuses, "latest_sample_timestamp": max(timestamps) if timestamps else None,
                    "oldest_sample_timestamp": min(timestamps) if timestamps else None}


def validate_trial(record: dict[str, Any], *, min_requests: int, min_coverage: float = 1.0,
                   max_sample_age_s: float = 20) -> list[str]:
    reasons = []
    quality = record.get("telemetry_quality", {})
    reachability = record.get("expected_service_reachability", {})
    order_outcome = record.get("request_outcomes", {}).get("order", {})
    expected_telemetry = record.get("expected_telemetry") or default_expected_telemetry({
        "expected_service_reachability": reachability or default_service_reachability({}),
        "telemetry_impairment": quality.get("impairment_condition")})
    accepted_states = {"success", "not_reached_by_design", "not_applicable", "intentionally_impaired"}
    if quality.get("query_status"):
        reasons.extend(f"metric_{name}_{state}" for name, state in quality["query_status"].items()
                       if state not in accepted_states)
        for name, state in quality["query_status"].items():
            if state == "intentionally_impaired":
                _prefix, service, metric = name.split(".", 2)
                if metric not in expected_telemetry.get(service, {}).get("intentionally_impaired", []):
                    reasons.append(f"undeclared_telemetry_impairment:{name}")
    for service in SERVICE_URLS:
        expected = reachability.get(service, {"state": "reached", "min_requests": min_requests})
        state = expected.get("state", "reached")
        if state not in {"reached", "not_reached", "not_applicable"}:
            reasons.append(f"invalid_expected_reachability:{service}:{state}")
            continue
        observed = quality.get("service_reachability", {}).get(service)
        count = record.get("telemetry", {}).get(service, {}).get("request_count")
        if state == "not_applicable":
            continue
        if state == "not_reached":
            if observed == "reached" or (count is not None and count > 0):
                reasons.append(f"unexpected_service_reached:{service}:{count}")
            client_downstream = order_outcome.get("downstream_outcomes", {}).get(service, {})
            if client_downstream.get("attempted", 0) > 0:
                reasons.append(f"unexpected_client_downstream_call:{service}")
            continue
        required_count = int(expected.get("min_requests", min_requests))
        observed_service_count = record.get("telemetry", {}).get(service, {}).get("http_request_count", count)
        if observed_service_count is None or not math.isfinite(float(observed_service_count)):
            reasons.append(f"missing_or_invalid_metric:telemetry.{service}.request_count")
        elif observed_service_count < required_count:
            reasons.append(f"inadequate_telemetry_request_count:{service}:{observed_service_count}<{required_count}")
        client_downstream = order_outcome.get("downstream_outcomes", {}).get(service, {})
        if "expected_service_reachability" in record and service != "order":
            if client_downstream.get("attempted", 0) < required_count:
                reasons.append(f"inadequate_client_downstream_requests:{service}:{client_downstream.get('attempted', 0)}<{required_count}")
            allowed_downstream = {str(code) for code in record.get("expected_downstream_statuses", {}).get(service, [])}
            observed_downstream_codes = {str(code) for code, n in client_downstream.get("http_status_codes", {}).items() if n}
            if not observed_downstream_codes.issubset(allowed_downstream):
                reasons.append(f"unexpected_downstream_status:{service}:{','.join(sorted(observed_downstream_codes - allowed_downstream))}")
            if client_downstream.get("client_timeouts", 0) and "timeout" not in allowed_downstream:
                reasons.append(f"unexpected_downstream_timeout:{service}")
            if client_downstream.get("client_errors", 0) and "client_error" not in allowed_downstream:
                reasons.append(f"unexpected_downstream_client_error:{service}")
        required_features = expected_telemetry.get(service, {}).get("required_metrics", SERVICE_TELEMETRY_FEATURES)
        for metric in required_features:
            value = record.get("telemetry", {}).get(service, {}).get(metric)
            if value is None or not math.isfinite(float(value)):
                reasons.append(f"missing_or_invalid_metric:telemetry.{service}.{metric}")
        failure_rate = record.get("expected_service_failure_rates", {}).get(service)
        observed_error_ratio = record.get("telemetry", {}).get(service, {}).get("error_ratio")
        if failure_rate is not None and observed_error_ratio is not None:
            if failure_rate <= 0 and observed_error_ratio > 0.05:
                reasons.append(f"unexpected_downstream_5xx_rate:{service}:{observed_error_ratio}")
            elif failure_rate >= 1 and observed_error_ratio < 0.9:
                reasons.append(f"expected_downstream_5xx_missing:{service}:{observed_error_ratio}")
            elif 0 < failure_rate < 1:
                tolerance = max(0.20, 3 * math.sqrt(failure_rate * (1 - failure_rate) / max(1, required_count)))
                if abs(observed_error_ratio - failure_rate) > tolerance:
                    reasons.append(f"downstream_5xx_rate_out_of_range:{service}:{observed_error_ratio}:expected={failure_rate}±{tolerance}")
        expected_classes = record.get("expected_service_status_classes", {}).get(service)
        if expected_classes is not None:
            downstream = order_outcome.get("downstream_outcomes", {}).get(service, {})
            status_counts = downstream.get("http_status_codes", {})
            if any(int(code) // 100 not in expected_classes for code, count in status_counts.items() if count):
                reasons.append(f"unexpected_service_status_class:{service}")
    traffic_policy = record.get("expected_order_status_codes", {})
    min_order_requests = int(traffic_policy.get("min_attempts", min_requests))
    if order_outcome.get("attempted", 0) < min_order_requests:
        reasons.append(f"inadequate_traffic:order:{order_outcome.get('attempted', 0)}<{min_order_requests}")
    min_responses = int(traffic_policy.get("min_responses", min_order_requests))
    if order_outcome.get("responses_received", 0) < min_responses:
        reasons.append(f"insufficient_http_responses:order:{order_outcome.get('responses_received', 0)}<{min_responses}")
    allowed_codes = {str(code) for code in traffic_policy.get("allowed", [])}
    observed_codes = order_outcome.get("http_status_codes", {})
    unexpected_codes = sorted(code for code, count in observed_codes.items() if count and code not in allowed_codes)
    if unexpected_codes:
        reasons.append(f"unexpected_order_status_codes:{','.join(unexpected_codes)}")
    required_codes = {str(code) for code in traffic_policy.get("required", [])}
    for code in required_codes:
        if observed_codes.get(code, 0) < int(traffic_policy.get("min_required_status_count", 1)):
            reasons.append(f"expected_order_status_missing:{code}")
    attempts = order_outcome.get("attempted", 0)
    max_timeout_fraction = float(traffic_policy.get("max_client_timeout_fraction", 1.0))
    timeout_fraction = order_outcome.get("client_timeouts", 0) / attempts if attempts else 1.0
    if timeout_fraction > max_timeout_fraction:
        reasons.append(f"client_timeout_fraction_exceeded:{timeout_fraction}>{max_timeout_fraction}")
    for service, counts in record.get("request_outcomes", {}).items():
        counts = {k: v for k, v in counts.items() if k != "downstream_outcomes"}
        attempts = counts.get("attempted", 0)
        accounted = counts.get("responses_received", 0) + counts.get("client_timeouts", 0) + counts.get("client_errors", 0)
        if attempts != accounted:
            reasons.append(f"request_accounting_mismatch:{service}:{attempts}!={accounted}")
        responses = sum(counts.get(key, 0) for key in ("http_2xx", "http_3xx", "http_4xx", "http_5xx", "other_status"))
        if counts.get("responses_received", 0) != responses:
            reasons.append(f"http_status_accounting_mismatch:{service}")
    coverage = quality.get("scrape_coverage_ratio")
    if coverage is None or coverage < min_coverage:
        reasons.append(f"inadequate_scrape_coverage:{coverage}")
    if coverage is not None and coverage > 1.0:
        reasons.append(f"invalid_scrape_coverage_above_one:{coverage}")
    for service, service_coverage in quality.get("scrape_coverage_by_service", {}).items():
        if service_coverage > 1.0:
            reasons.append(f"invalid_service_scrape_coverage_above_one:{service}:{service_coverage}")
    latest = quality.get("latest_sample_timestamp")
    measurement_end_epoch = record.get("provenance", {}).get("measurement_end_epoch")
    if latest is None or measurement_end_epoch is None or measurement_end_epoch - latest > max_sample_age_s:
        reasons.append("stale_telemetry")
    ages = quality.get("sample_age_by_service", {})
    if len(ages) != 3 or any(age is None or age > max_sample_age_s for age in ages.values()):
        reasons.append("stale_telemetry")
    targets = quality.get("target_up_by_service", {})
    if len(targets) != 3 or any(up != 1 for up in targets.values()):
        reasons.append("prometheus_target_down_or_unverified")
    if record.get("provenance", {}).get("fault_configuration_verified") is not True:
        reasons.append("fault_configuration_unverified")
    return list(dict.fromkeys(reasons))


def _append_checkpoint(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(stable_json(record) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _read_checkpoint(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Corrupt checkpoint at line {line_number}") from error
    return records


def measurement_end_epoch(record: dict[str, Any]) -> float:
    return float(record.get("provenance", {}).get("measurement_end_epoch", record.get("measurement_end_epoch", 0)))


def _flatten_record(record: dict[str, Any]) -> dict[str, Any]:
    return {key: stable_json(value) if isinstance(value, (dict, list)) else value for key, value in record.items()}


def materialize_csvs(campaign_dir: Path, records: list[dict[str, Any]]) -> None:
    import csv
    for filename, chosen in (("valid_trials.csv", [r for r in records if r.get("is_valid")]),
                             ("invalid_trials.csv", [r for r in records if not r.get("is_valid")])):
        path = campaign_dir / filename
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite campaign output: {path}")
        if not chosen:
            continue
        columns = list(dict.fromkeys(key for row in chosen for key in row))
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(_flatten_record(row) for row in chosen)
            stream.flush()
            os.fsync(stream.fileno())


def execute_trial(scenario: dict[str, Any], *, campaign_id: str, run_id: str, trial_id: str,
                  repetition: int, trial_order: int, campaign_dir: Path, duration_s: float,
                  rate_rps: float, timeout_s: float, min_requests: int, warmup_s: float = 5,
                  max_in_flight: int = DEFAULT_MAX_IN_FLIGHT,
                  docker: bool = True, deps: dict[str, Any] | None = None,
                  retry_of_trial_id: str | None = None,
                  clearance_after_epoch: float | None = None,
                  seeds: dict[str, Any] | None = None) -> dict[str, Any]:
    deps = deps or {}
    now = deps.get("utc_now", utc_now)
    start_epoch = deps.get("time", time.time)()
    start_utc = now()
    config_reasons = []
    target_preflight = {}
    scenario_activation_epoch = start_epoch
    try:
        validate_scenario(scenario)
    except ValueError as error:
        config_reasons.append(f"invalid_scenario:{error}")
    override = campaign_dir / f"compose-{trial_id}.yml"
    if not config_reasons and docker:
        try:
            apply_fault_modes(scenario, override, project_dir=deps.get("project_dir", PROJECT_DIR),
                              runner=deps.get("docker_runner", subprocess.run))
            scenario_activation_epoch = deps.get("time", time.time)()
        except Exception as error:
            config_reasons.append(f"fault_apply_failed:{type(error).__name__}:{error}")
    elif not config_reasons:
        write_override(override, scenario)
    fault_verified = False
    if not config_reasons:
        try:
            target_preflight = deps.get("wait_for_targets", wait_for_prometheus_targets)(
                base_url=deps.get("prometheus_url", PROMETHEUS_URL),
                opener=deps.get("request_json", request_json),
                timeout_s=deps.get("target_wait_timeout_s", 20),
                min_last_scrape_epoch=scenario_activation_epoch)
        except Exception as error:
            target_preflight = getattr(error, "observed", target_preflight)
            config_reasons.append(f"prometheus_target_preflight_failed:{error}")
    if not config_reasons:
        checker = deps.get("check_health", check_health)
        inventory_ok, inventory_msg = checker("inventory", scenario)
        payment_ok, payment_msg = checker("payment", scenario)
        order_ok, order_msg = checker("order", scenario)
        fault_verified = inventory_ok and payment_ok
        for service, ok, message in (("inventory", inventory_ok, inventory_msg), ("payment", payment_ok, payment_msg), ("order", order_ok, order_msg)):
            if not ok:
                config_reasons.append(f"health_check_failed:{service}:{message}")
    if not config_reasons:
        expected_reachability = scenario.get("expected_service_reachability", default_service_reachability(scenario))
        warmup_outcomes: dict[str, Any] = {}
        warmup_start_utc = now()
        if warmup_s > 0:
            time.sleep(warmup_s)
        if clearance_after_epoch is not None:
            wait = clearance_after_epoch - time.time()
            if wait > 0:
                time.sleep(wait)
        warmup_timeout_s = max([timeout_s] + [float(scenario.get(f"{s}_delay_max", 0)) + 1
                                              for s in ("inventory", "payment")])
        try:
            warmup_outcomes = deps.get("initialize_metric_series", initialize_metric_series)(
                expected_reachability, request_fn=deps.get("request_fn", perform_request),
                urls=deps.get("metric_initialization_urls", METRIC_INITIALIZATION_URLS),
                timeout_s=warmup_timeout_s)
        except Exception as error:
            config_reasons.append(f"metric_series_warmup_failed:{type(error).__name__}:{error}")
            warmup_outcomes = {}
        warmup_end_epoch = deps.get("time", time.time)()
        baseline_scrapes = deps.get("wait_for_initialized_scrapes", wait_for_initialized_metric_scrapes)(
            expected_reachability, warmup_end_epoch,
            query_fn=deps.get("query_fn", query_prometheus),
            base_url=deps.get("prometheus_url", PROMETHEUS_URL),
            timeout_s=deps.get("scrape_wait_timeout_s", 30))
        if baseline_scrapes is None:
            config_reasons.append("pre_traffic_initialized_metric_baseline_unavailable")
            baseline_scrapes = {}
        measurement_start_epoch = deps.get("time", time.time)()
        measurement_start_utc = datetime.fromtimestamp(measurement_start_epoch, timezone.utc).isoformat().replace("+00:00", "Z")
        try:
            if config_reasons:
                raise RuntimeError("trial_not_started_without_initialized_metric_baselines")
            traffic = deps.get("generate_traffic", generate_traffic)(duration_s, rate_rps, timeout_s,
                urls=deps.get("traffic_urls", TRAFFIC_URLS), max_in_flight=max_in_flight)
        except Exception as error:
            config_reasons.append(f"traffic_generation_failed:{type(error).__name__}:{error}")
            traffic = {"actual_duration_s": 0.0, "achieved_rate_rps": 0.0,
                       "traffic_start_epoch": None, "traffic_end_epoch": None,
                       "by_endpoint": {"order": {key: 0 for key in ("attempted", "responses_received", "client_timeouts", "client_errors", "http_2xx", "http_3xx", "http_4xx", "http_5xx", "other_status")}},
                       "downstream_outcomes": {}}
    else:
        warmup_start_utc = None
        warmup_end_epoch = None
        warmup_outcomes = {}
        expected_reachability = scenario.get("expected_service_reachability", default_service_reachability(scenario))
        measurement_start_utc = start_utc
        measurement_start_epoch = start_epoch
        baseline_scrapes = {}
        traffic = {"actual_duration_s": 0.0, "achieved_rate_rps": 0.0,
                   "traffic_start_epoch": None, "traffic_end_epoch": None,
                   "by_endpoint": {"order": {key: 0 for key in ("attempted", "responses_received", "client_timeouts", "client_errors", "http_2xx", "http_3xx", "http_4xx", "http_5xx", "other_status")}},
                   "downstream_outcomes": {}}
    traffic_end_epoch = traffic.get("traffic_end_epoch")
    final_scrapes = None
    scrape_wait_fn = deps.get("wait_for_scrapes", wait_for_post_traffic_scrapes)
    if traffic_end_epoch is not None:
        final_scrapes = scrape_wait_fn(traffic_end_epoch, query_fn=deps.get("query_fn", query_prometheus),
        base_url=deps.get("prometheus_url", PROMETHEUS_URL),
        timeout_s=deps.get("scrape_wait_timeout_s", 30))
    post_traffic_scrapes_ready = final_scrapes is not None
    if not post_traffic_scrapes_ready:
        config_reasons.append("post_traffic_scrape_timeout")
    baseline_epoch_by_service = {s: float(baseline_scrapes[s]) for s in baseline_scrapes}
    final_epoch_by_service = final_scrapes or {}
    end_epoch = max(final_epoch_by_service.values(), default=deps.get("time", time.time)())
    measurement_start_epoch = float(traffic.get("traffic_start_epoch") or locals().get("measurement_start_epoch", start_epoch))
    measurement_end_epoch = end_epoch
    impairment = scenario.get("telemetry_impairment") or {}
    query_offset_s = float(impairment.get("offset_s", 0)) if impairment.get("kind") == "stale_snapshot" else 0.0
    effective_query_end_epoch = end_epoch - query_offset_s
    reachable_services = {service for service in SERVICE_URLS
                          if expected_reachability.get(service, {}).get("state") == "reached"}
    try:
        window_by_service = isolated_query_windows(
            {s: baseline_epoch_by_service[s] for s in reachable_services if s in baseline_epoch_by_service},
            end_epoch, offset_s=query_offset_s)
        for service in SERVICE_URLS:
            if service not in window_by_service:
                window_by_service[service] = math.ceil((end_epoch - measurement_start_epoch + 0.001) * 1000) / 1000
    except ValueError as error:
        config_reasons.append(f"telemetry_window_not_isolated:{error}")
        window_by_service = {}
    queries = deps.get("queries", endpoint_queries(window_by_service or METRICS_WINDOW_SECONDS,
                                                     offset_s=query_offset_s,
                                                     telemetry_services=reachable_services))
    values, query_info = deps.get("collect_metrics", collect_metrics)(end_epoch, queries=queries,
        query_fn=deps.get("query_fn", query_prometheus), base_url=deps.get("prometheus_url", PROMETHEUS_URL))
    end_utc = now()
    observed_reachability = {}
    for service in SERVICE_URLS:
        expected_state = expected_reachability.get(service, {}).get("state", "reached")
        observed_count = values.get(f"telemetry.{service}.http_request_count")
        if expected_state == "not_applicable":
            observed_reachability[service] = "not_applicable"
            for metric in ("request_count", "http_request_count", "avg_latency_s", "error_count", "error_ratio"):
                values[f"telemetry.{service}.{metric}"] = None
                query_info["statuses"][f"telemetry.{service}.{metric}"] = "not_applicable"
        elif expected_state == "not_reached":
            observed_reachability[service] = "not_reached"
            for metric in ("request_count", "http_request_count", "avg_latency_s", "error_count", "error_ratio"):
                values[f"telemetry.{service}.{metric}"] = None
                query_info["statuses"][f"telemetry.{service}.{metric}"] = "not_reached_by_design"
        else:
            observed_reachability[service] = "reached" if observed_count is not None and observed_count > 0 else "not_reached"
    if impairment.get("kind") == "mask_metric_family":
        service = impairment["service"]
        for metric in impairment.get("metrics", []):
            dotted = f"telemetry.{service}.{metric}"
            values[dotted] = None
            query_info["statuses"][dotted] = "intentionally_impaired"
    telemetry = {}
    if "order" in traffic.get("by_endpoint", {}):
        traffic["by_endpoint"]["order"]["downstream_outcomes"] = traffic.get("downstream_outcomes", {})
    for dotted, value in values.items():
        prefix, service, metric = dotted.split(".", 2)
        if prefix == "telemetry":
            telemetry.setdefault(service, {})[metric] = value
    # Query and traffic windows should share the measurement period. A short age guard catches stale scrape data.
    latest = query_info.get("latest_sample_timestamp")
    expected_scrapes = {}
    for service in SERVICE_URLS:
        latest_for_service = values.get(f"quality.{service}.last_scrape_timestamp")
        baseline_for_service = baseline_epoch_by_service.get(service)
        if baseline_for_service is None:
            # A not-reached service has no handler-series baseline. Its quality
            # window starts at the trial measurement boundary, but still uses
            # its actual latest `up` sample as the right endpoint.
            baseline_for_service = effective_query_end_epoch - window_by_service.get(service, 0.0) + 0.001
        if latest_for_service is not None and float(latest_for_service) >= baseline_for_service:
            expected_scrapes[service] = expected_scrape_count(
                baseline_for_service, float(latest_for_service))
        else:
            expected_scrapes[service] = max(1, round(window_by_service.get(service, 0.0) /
                                                       SCRAPE_INTERVAL_SECONDS) + 1)
    observed_by_service = [values.get(f"quality.{service}.scrapes") for service in SERVICE_URLS]
    sample_ages = {service: values.get(f"quality.{service}.sample_age_s") for service in SERVICE_URLS}
    target_up = {service: values.get(f"quality.{service}.target_up") for service in SERVICE_URLS}
    scrape_ratios = {s: (float(values.get(f"quality.{s}.scrapes")) / expected_scrapes[s]
                         if values.get(f"quality.{s}.scrapes") is not None else 0.0) for s in SERVICE_URLS}
    scrape_ratio = min(scrape_ratios.values(), default=0.0)
    acceptable_query_states = {"success", "not_reached_by_design", "not_applicable", "intentionally_impaired"}
    telemetry_quality = {"complete": all(s in acceptable_query_states for s in query_info["statuses"].values()),
                         "scrape_coverage_ratio": scrape_ratio,
                         "scrape_coverage_by_service": scrape_ratios,
                         "preflight_targets": target_preflight,
                         "post_traffic_scrapes_ready": post_traffic_scrapes_ready,
                         "expected_scrapes": expected_scrapes,
                         "observed_scrapes": int(min(observed_by_service)) if all(v is not None for v in observed_by_service) else 0,
                         "sample_age_by_service": sample_ages,
                         "target_up_by_service": target_up,
                         "service_reachability": observed_reachability,
                         "missing_metrics": [name for name, value in values.items() if value is None and
                                             query_info["statuses"].get(name) not in {"not_reached_by_design", "not_applicable", "intentionally_impaired"}],
                         "query_status": query_info["statuses"], "latest_sample_timestamp": latest,
                         "oldest_sample_timestamp": query_info.get("oldest_sample_timestamp"),
                         "query_window_by_service": {s: {"start_epoch": baseline_epoch_by_service.get(s),
                             "effective_end_epoch": effective_query_end_epoch, "range_seconds": window_by_service.get(s),
                             "evaluation_epoch": end_epoch, "offset_s": query_offset_s,
                             "post_traffic_sample_epoch": final_epoch_by_service.get(s)} for s in SERVICE_URLS},
                         "telemetry_eval_timestamp_epoch": end_epoch,
                         "telemetry_eval_timestamp_utc": datetime.fromtimestamp(end_epoch, timezone.utc).isoformat().replace("+00:00", "Z"),
                         "impairment_condition": scenario.get("telemetry_impairment")}
    record = {"schema_version": SCHEMA_VERSION, "campaign_id": campaign_id, "run_id": run_id,
              "trial_id": trial_id, "retry_of_trial_id": retry_of_trial_id,
              "scenario_id": scenario["experiment_id"], "scenario_version": scenario["scenario_version"],
              "scenario_name": scenario["name"], "repetition": repetition, "trial_order": trial_order,
              "trial_start_utc": start_utc, "warmup_start_utc": warmup_start_utc,
              "warmup": {"end_epoch": warmup_end_epoch, "initialized_routes": warmup_outcomes,
                         "excluded_from_measurement": True},
              "measurement_start_utc": datetime.fromtimestamp(measurement_start_epoch, timezone.utc).isoformat().replace("+00:00", "Z"),
              "measurement_end_utc": datetime.fromtimestamp(measurement_end_epoch, timezone.utc).isoformat().replace("+00:00", "Z"),
              "expected_service_reachability": expected_reachability,
              "expected_telemetry": scenario.get("expected_telemetry", default_expected_telemetry(scenario)),
              "service_timeouts_s": scenario.get("service_timeouts_s", {
                  "order_to_inventory": 3.0, "order_to_payment": 3.0, "collector_client": timeout_s}),
              "expected_order_status_codes": scenario.get("expected_order_status_codes", default_order_status_codes(scenario)),
              "injected_causes": [{"service": service, "fault_type": scenario[f"{service}_fault"],
                                   "severity": scenario.get(f"{service}_delay_max") if scenario[f"{service}_fault"] == "latency" else scenario.get(f"{service}_failure_rate") if scenario[f"{service}_fault"] == "intermittent_error" else None}
                                  for service in ("inventory", "payment") if scenario[f"{service}_fault"] != "normal"],
              "fault_parameters": {service: expected_health(scenario, service) for service in ("inventory", "payment")},
              "traffic": {"profile_id": scenario.get("traffic_profile", {}).get("profile_id", "paced_order_flow_v2"), "planned_duration_s": duration_s,
                          "actual_duration_s": traffic["actual_duration_s"], "target_rate_rps": rate_rps,
                          "max_in_flight": max_in_flight,
                          "traffic_start_epoch": traffic.get("traffic_start_epoch"),
                          "traffic_end_epoch": traffic.get("traffic_end_epoch"),
                          "achieved_rate_rps": traffic["achieved_rate_rps"],
                          "endpoint_mix": {"order": 1, "payment": 0, "inventory": 0},
                          "client_timeout_s": timeout_s},
              "request_outcomes": traffic["by_endpoint"], "telemetry": telemetry,
              "telemetry_quality": telemetry_quality, "is_valid": False, "exclusion_reasons": [],
              "reset_verified": None, "seeds": seeds or {"scenario_order": None, "fault": None, "traffic": None},
              "expected_downstream_statuses": scenario.get("expected_downstream_statuses", default_downstream_statuses(scenario)),
              "expected_service_status_classes": scenario.get("expected_service_status_classes", {}),
              "expected_service_failure_rates": scenario.get("expected_service_failure_rates", {}),
              "provenance": {"collector_version": "3.0.0", "scenario_config_hash": stable_hash(scenario),
                             "service_revision": git_revision(deps.get("project_dir", PROJECT_DIR)),
                             "measurement_start_epoch": measurement_start_epoch,
                             "measurement_end_epoch": measurement_end_epoch,
                             "telemetry_eval_timestamp_epoch": end_epoch,
                             "fault_configuration_verified": fault_verified,
                             "compose_config_hash": file_hash_or_none(deps.get("project_dir", PROJECT_DIR) / "docker-compose.yml"),
                             "prometheus_config_hash": file_hash_or_none(deps.get("project_dir", PROJECT_DIR) / "telemetry/prometheus.yml"),
                             "python_version": platform.python_version()},
              "environment": {"host_os": platform.platform(), "python_version": platform.python_version(),
                              "docker_version": None, "cpu_count": os.cpu_count(), "memory_gb": None,
                              "timezone": str(datetime.now().astimezone().tzinfo)}}
    validation_rules = scenario.get("validation", {})
    reasons = config_reasons + validate_trial(
        record,
        min_requests=min_requests,
        min_coverage=float(validation_rules.get("scrape_coverage_min", 1.0)),
        max_sample_age_s=float(validation_rules.get("max_sample_age_s", 20.0)))
    record["is_valid"] = not reasons
    record["exclusion_reasons"] = reasons
    return record


def telemetry_quality_has_all(values: dict[str, Any], queries: dict[str, str]) -> bool:
    return all(name in values and values[name] is not None for name in queries)


def stable_hash(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode()).hexdigest()


def file_hash_or_none(path: Path) -> str | None:
    try:
        return sha256_file(path)
    except OSError:
        return None


def git_revision(project_dir: Path) -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_dir, check=True,
                                capture_output=True, text=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario-file", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--plan-file", type=Path, help="Persistent per-scenario quota/run allocation for full campaigns")
    parser.add_argument("--campaign-dir", type=Path, help="New campaign directory inside datasets/")
    parser.add_argument("--valid-trials", type=int, default=400)
    parser.add_argument("--max-retries", type=int, default=2, help="Retries after each invalid trial")
    parser.add_argument("--duration", type=float, help="Override each scenario's declared duration")
    parser.add_argument("--warmup", type=float, help="Override each scenario's declared warm-up")
    parser.add_argument("--rate", type=float, help="Override each scenario's declared ingress request rate")
    parser.add_argument("--timeout", type=float, help="Override each scenario's declared client timeout")
    parser.add_argument("--min-requests", type=int, help="Override scenario-specific reached-service minimums")
    parser.add_argument("--max-in-flight", type=int, help="Override the scenario's bounded concurrency")
    parser.add_argument("--max-attempts", type=int,
                        help="Global attempt cap; defaults to target trials × (max retries + 1)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot", type=int, default=0, help="Collect exactly this many valid trials for an approved pilot")
    parser.add_argument("--verify-live-metrics", action="store_true", help="Read /metrics endpoints and Prometheus targets without injecting faults")
    return parser


def _campaign_slots(plan: dict[str, Any] | None, scenarios: list[dict[str, Any]],
                    campaign_id: str, pilot: int) -> list[dict[str, Any]]:
    by_id = {s["experiment_id"]: s for s in scenarios}
    if pilot:
        if pilot != len(scenarios):
            raise ValueError("pilot size must equal the explicitly selected scenario count")
        slots = [{"scenario_id": s["experiment_id"], "run_number": 1, "repetition": 1,
                  "split": "pilot"} for s in scenarios]
        for index, slot in enumerate(slots, 1):
            slot["trial_order"] = index
        return slots
    if plan is None:
        raise ValueError("full campaigns require --plan-file with persistent scenario quotas")
    if set(plan.get("scenario_repetitions_per_run", {})) != set(by_id):
        raise ValueError("plan scenario IDs must exactly match the executable scenario file")
    runs = plan.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("plan must define collection runs")
    runs = list(runs)
    run_seed = int(stable_hash(f"{campaign_id}:run-order")[:16], 16)
    random.Random(run_seed).shuffle(runs)
    slots = []
    for run in runs:
        run_number = int(run["run_number"])
        split = str(run["split"])
        if split not in {"train", "test"}:
            raise ValueError("each run split must be train or test")
        run_slots = []
        for scenario_id, repetitions in plan["scenario_repetitions_per_run"].items():
            if not isinstance(repetitions, int) or repetitions < 1:
                raise ValueError(f"invalid repetitions for {scenario_id}")
            run_slots.extend({"scenario_id": scenario_id, "run_number": run_number,
                              "repetition": repetition, "split": split}
                             for repetition in range(1, repetitions + 1))
        seed = int(stable_hash(f"{campaign_id}:slots:{run_number}")[:16], 16)
        random.Random(seed).shuffle(run_slots)
        slots.extend(run_slots)
    for index, slot in enumerate(slots, 1):
        slot["trial_order"] = index
    if int(plan.get("target_valid_trials", -1)) != len(slots):
        raise ValueError("plan target_valid_trials does not equal the sum of scenario quotas")
    return slots


def _validate_checkpoint(records: list[dict[str, Any]], *, campaign_id: str,
                         slots: list[dict[str, Any]], max_retries: int) -> None:
    by_order = {slot["trial_order"]: slot for slot in slots}
    ids, by_slot = set(), defaultdict(list)
    for record in records:
        trial_id = record.get("trial_id")
        order = record.get("trial_order")
        if not trial_id or trial_id in ids:
            raise ValueError("checkpoint has a missing or duplicate trial_id")
        ids.add(trial_id)
        if record.get("campaign_id") != campaign_id:
            raise ValueError("checkpoint campaign_id does not match campaign configuration")
        if order not in by_order:
            raise ValueError(f"checkpoint trial_order {order!r} is outside the persisted slot plan")
        slot = by_order[order]
        if record.get("scenario_id") != slot["scenario_id"]:
            raise ValueError(f"checkpoint scenario does not match slot {order}")
        if record.get("repetition") != slot["repetition"]:
            raise ValueError(f"checkpoint repetition does not match slot {order}")
        expected_run_id = str(uuid.uuid5(uuid.UUID(campaign_id), f"run-{slot['run_number']}"))
        if record.get("run_id") != expected_run_id:
            raise ValueError(f"checkpoint run_id does not match slot {order}")
        by_slot[order].append(record)
    for order, attempts in by_slot.items():
        if len(attempts) > max_retries + 1:
            raise ValueError(f"slot {order} exceeds its retry budget")
        if sum(bool(r.get("is_valid")) for r in attempts) > 1:
            raise ValueError(f"slot {order} has duplicate completed attempts")
        for index, record in enumerate(attempts):
            expected_parent = attempts[index - 1]["trial_id"] if index else None
            if record.get("retry_of_trial_id") != expected_parent:
                raise ValueError(f"slot {order} retry chain is incompatible with checkpoint order")


def run_campaign(args: argparse.Namespace, *, project_dir: Path = PROJECT_DIR,
                 trial_runner=execute_trial, start_stack: bool = True,
                 docker_runner=subprocess.run, restore_fn=None,
                 health_checker=None) -> dict[str, Any]:
    scenario_path = args.scenario_file.resolve()
    scenarios = [normalize_scenario(s) for s in json.loads(scenario_path.read_text(encoding="utf-8"))]
    if not scenarios:
        raise ValueError("Scenario file is empty")
    for scenario in scenarios:
        validate_scenario(scenario)
    target = args.pilot or args.valid_trials
    max_attempts = args.max_attempts if args.max_attempts is not None else target * (args.max_retries + 1)
    if target < 1 or args.max_retries < 0 or max_attempts < 1:
        raise ValueError("trial target and max_attempts must be positive and retries nonnegative")
    campaign_dir = args.campaign_dir or (project_dir / "datasets" / f"campaign_{datetime.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}")
    campaign_dir = campaign_dir.resolve()
    datasets_root = (project_dir / "datasets").resolve()
    if datasets_root not in campaign_dir.parents:
        raise ValueError("Campaign output must be a new subdirectory of datasets/")
    ledger = campaign_dir / "checkpoint.jsonl"
    config_path = campaign_dir / "campaign.json"
    plan_path = getattr(args, "plan_file", None)
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path else None
    if plan is not None and int(plan.get("target_valid_trials", -1)) != target:
        raise ValueError("campaign target differs from plan target")
    configuration = {"scenario_file_sha256": sha256_file(scenario_path), "target_valid_trials": target,
                     "plan_file_sha256": sha256_file(plan_path) if plan_path else None,
                     "max_retries": args.max_retries, "max_attempts": max_attempts,
                     "duration_s": args.duration, "warmup_s": args.warmup,
                     "rate_rps": args.rate, "timeout_s": args.timeout, "min_requests": args.min_requests,
                     "max_in_flight": getattr(args, "max_in_flight", None),
                     "pilot": args.pilot}
    if args.resume:
        if not ledger.exists():
            raise FileNotFoundError(f"Cannot resume; missing checkpoint {ledger}")
        if not config_path.exists():
            raise FileNotFoundError(f"Cannot resume; missing campaign configuration {config_path}")
        stored_config = json.loads(config_path.read_text(encoding="utf-8"))
        if stored_config.get("configuration") != configuration:
            raise ValueError("Resume options or scenario file differ from the original campaign configuration")
        persisted_state = {key: stored_config.get(key) for key in
                           ("configuration", "slot_plan", "scenario_quotas", "run_splits", "run_ids")}
        if stored_config.get("configuration_sha256") != stable_hash(persisted_state):
            raise ValueError("Stored campaign configuration hash is invalid")
        if (campaign_dir / "manifest.json").exists():
            raise ValueError("Campaign already has a terminal manifest and cannot be resumed")
        campaign_id = stored_config.get("campaign_id")
        if not campaign_id:
            raise ValueError("Campaign configuration is missing campaign_id")
        slots = stored_config.get("slot_plan")
        if not isinstance(slots, list):
            raise ValueError("Campaign configuration is missing its persistent slot plan")
        records = _read_checkpoint(ledger)
        _validate_checkpoint(records, campaign_id=campaign_id, slots=slots, max_retries=args.max_retries)
    else:
        campaign_dir.mkdir(parents=True, exist_ok=False)
        records = []
        campaign_id = str(uuid.uuid4())
        slots = _campaign_slots(plan, scenarios, campaign_id, args.pilot)
        if len(slots) != target:
            raise ValueError("campaign target does not equal the persistent slot count")
        persisted_state = {"configuration": configuration, "slot_plan": slots,
            "scenario_quotas": dict(Counter(s["scenario_id"] for s in slots)),
            "run_splits": {str(r["run_number"]): r["split"] for r in slots},
            "run_ids": {str(number): str(uuid.uuid5(uuid.UUID(campaign_id), f"run-{number}"))
                        for number in sorted({r["run_number"] for r in slots})}}
        config_path.write_text(json.dumps({"campaign_id": campaign_id, **persisted_state,
            "configuration_sha256": stable_hash(persisted_state)}, indent=2) + "\n",
                               encoding="utf-8")
    attempts_total = len(records)
    if start_stack:
        ensure_stack(project_dir=project_dir, runner=docker_runner)

    manage_restoration = start_stack or restore_fn is not None or health_checker is not None
    if manage_restoration:
        if restore_fn is None or health_checker is None:
            try:
                from experiments import run_targeted_live_validation as restoration
            except ModuleNotFoundError:
                import run_targeted_live_validation as restoration
            restore_fn = restore_fn or restoration.restore_normal
            health_checker = health_checker or restoration.verify_normal_service

        override_dir = campaign_dir / "compose-overrides"
        override_dir.mkdir(exist_ok=True)

        preflight = {}
        for service in ("inventory", "payment"):
            try:
                ok, reason = health_checker(service)
            except Exception as error:
                ok, reason = False, f"{type(error).__name__}:{error}"
            preflight[service] = {"healthy_exact": bool(ok), "reason": reason}

        if not all(item["healthy_exact"] for item in preflight.values()):
            status = restore_fn(
                override_path=override_dir / "preflight-normal.yml",
                project_dir=project_dir, docker_runner=docker_runner)
            if not status.get("verified"):
                raise RuntimeError("Normal preflight restoration failed; no trials started")

    accepted_by_order: dict[int, dict[str, Any]] = {}
    attempts_by_order: dict[int, int] = Counter()
    for record in records:
        order = record["trial_order"]
        attempts_by_order[order] += 1
        if record["is_valid"]:
            accepted_by_order[order] = record
    scenario_by_id = {s["experiment_id"]: s for s in scenarios}
    terminal_reason = None
    for slot in slots:
        order = slot["trial_order"]
        if order in accepted_by_order:
            continue
        while order not in accepted_by_order:
            if attempts_by_order[order] >= args.max_retries + 1:
                terminal_reason = f"scenario_quota_exhausted:{slot['scenario_id']}"
                break
            if attempts_total >= max_attempts:
                terminal_reason = "campaign_attempt_cap_reached"
                break
            scenario = scenario_by_id[slot["scenario_id"]]
            run_number = slot["run_number"]
            repetition = slot["repetition"]
            scenario_order_seed = int(stable_hash(f"{campaign_id}:slots:{run_number}")[:16], 16) if plan else None
            previous = next((r for r in reversed(records) if r["trial_order"] == order), None)
            run_id = str(uuid.uuid5(uuid.UUID(campaign_id), f"run-{run_number}"))
            trial_id = str(uuid.uuid4())
            profile = scenario.get("traffic_profile", {})
            trial_error = None
            record = None
            try:
                record = trial_runner(scenario, campaign_id=campaign_id, run_id=run_id, trial_id=trial_id,
                                      repetition=repetition, trial_order=order,
                                      campaign_dir=campaign_dir,
                                      duration_s=args.duration if args.duration is not None else profile.get("duration_s", DEFAULT_TRAFFIC_DURATION_SECONDS),
                                      rate_rps=args.rate if args.rate is not None else profile.get("rate_rps", DEFAULT_TRAFFIC_RATE_RPS),
                                      timeout_s=args.timeout if args.timeout is not None else profile.get("client_timeout_s", DEFAULT_CLIENT_TIMEOUT_SECONDS),
                                      min_requests=args.min_requests if args.min_requests is not None else profile.get("min_requests", DEFAULT_MIN_REQUESTS),
                                      warmup_s=args.warmup if args.warmup is not None else profile.get("warmup_s", DEFAULT_WARMUP_SECONDS),
                                      max_in_flight=getattr(args, "max_in_flight", None) or profile.get("max_in_flight", DEFAULT_MAX_IN_FLIGHT),
                                      retry_of_trial_id=previous["trial_id"] if previous else None,
                                      clearance_after_epoch=max((measurement_end_epoch(r) for r in records), default=None),
                                      seeds={"scenario_order": scenario_order_seed, "fault": None, "traffic": None})
            except BaseException as error:
                trial_error = error

            restoration_status = None
            restoration_error = None
            if manage_restoration:
                try:
                    restoration_status = restore_fn(
                        override_path=override_dir / f"trial-{trial_id}-normal.yml",
                        project_dir=project_dir, docker_runner=docker_runner)
                    if not restoration_status.get("verified"):
                        raise RuntimeError("restoration returned without verified normal state")
                except BaseException as error:
                    restoration_error = error
                    restoration_status = getattr(error, "status", None) or {
                        "attempted": True,
                        "verified": False,
                        "errors": [f"{type(error).__name__}:{error}"]
                    }

            # Every attempted trial gets one durable checkpoint, even if the
            # trial runner raised before it could return a record.
            if record is None:
                record = {
                    "campaign_id": campaign_id,
                    "run_id": run_id,
                    "trial_id": trial_id,
                    "trial_order": order,
                    "scenario_id": scenario["experiment_id"],
                    "repetition": repetition,
                    "retry_of_trial_id": previous["trial_id"] if previous else None,
                    "is_valid": False,
                    "exclusion_reasons": []
                }

            record.setdefault("campaign_id", campaign_id)
            record.setdefault("run_id", run_id)
            record.setdefault("trial_id", trial_id)
            record.setdefault("trial_order", order)
            record["scenario_id"] = record.get("scenario_id", scenario["experiment_id"])
            record["repetition"] = record.get("repetition", repetition)
            record["retry_of_trial_id"] = record.get(
                "retry_of_trial_id", previous["trial_id"] if previous else None)
            record.setdefault("exclusion_reasons", [])

            if trial_error is not None:
                record["is_valid"] = False
                record["trial_error"] = {
                    "type": type(trial_error).__name__,
                    "message": str(trial_error)
                }
                record["exclusion_reasons"].append(
                    f"trial_runner_exception:{type(trial_error).__name__}:{trial_error}")

            if manage_restoration:
                record["reset_verified"] = restoration_error is None
                record["restoration"] = restoration_status

            if restoration_error is not None:
                record["is_valid"] = False
                record["exclusion_reasons"].append(
                    f"restoration_failed:{type(restoration_error).__name__}:{restoration_error}")

            _validate_checkpoint(records + [record], campaign_id=campaign_id, slots=slots,
                                 max_retries=args.max_retries)
            _append_checkpoint(ledger, record)
            records.append(record)
            attempts_total += 1
            attempts_by_order[order] += 1

            if restoration_error is not None:
                raise RuntimeError(
                    f"restoration failed after trial {trial_id}; campaign stopped"
                ) from restoration_error

            if trial_error is not None:
                raise trial_error

            if record["is_valid"]:
                accepted_by_order[order] = record
            else:
                print(f"Invalid trial {record['trial_id']}: {', '.join(record['exclusion_reasons'])}", flush=True)
        if terminal_reason:
            break
    complete = len(accepted_by_order) == len(slots)
    if not complete and terminal_reason is None:
        terminal_reason = "campaign_interrupted_or_incomplete"
    by_scenario = {}
    for scenario_id in scenario_by_id:
        scenario_records = [r for r in records if r.get("scenario_id") == scenario_id]
        quota = sum(s["scenario_id"] == scenario_id for s in slots)
        valid = sum(bool(r.get("is_valid")) for r in scenario_records)
        by_scenario[scenario_id] = {"quota": quota, "valid": valid,
            "invalid_attempts": sum(not r.get("is_valid") for r in scenario_records),
            "complete": valid == quota}
    summary = {"campaign_id": campaign_id, "campaign_dir": str(campaign_dir), "target_valid_trials": target,
               "valid_trials": len(accepted_by_order), "invalid_attempts": sum(not r["is_valid"] for r in records),
               "total_attempts": len(records), "retries": sum(max(0, n - 1) for n in attempts_by_order.values()),
               "scenario_results": by_scenario, "complete": complete, "terminal_reason": terminal_reason}
    # Persist a terminal result, including exhausted quota/cap, so incomplete
    # campaigns cannot be mistaken for successful or resumable datasets.
    materialize_csvs(campaign_dir, records)
    manifest = campaign_dir / "manifest.json"
    run_allocations = {}
    for slot in slots:
        run_allocations.setdefault(str(slot["run_number"]), Counter())[slot["scenario_id"]] += 1
    manifest.write_text(json.dumps({**summary, "scenario_file": str(scenario_path),
        "scenario_file_sha256": sha256_file(scenario_path),
        "plan_file_sha256": sha256_file(plan_path) if plan_path else None,
        "configuration_sha256": json.loads(config_path.read_text(encoding="utf-8"))["configuration_sha256"],
        "scenario_quotas": dict(Counter(s["scenario_id"] for s in slots)),
        "scenario_results": by_scenario,
        "run_allocations": {run: dict(allocation) for run, allocation in run_allocations.items()},
        "run_splits": json.loads(config_path.read_text(encoding="utf-8"))["run_splits"],
        "run_ids": json.loads(config_path.read_text(encoding="utf-8"))["run_ids"],
        "created_utc": utc_now()}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.verify_live_metrics:
        report = {}
        for service, base in SERVICE_URLS.items():
            try:
                report[service] = verify_prometheus_metrics(f"{base}/metrics")
            except Exception as error:
                report[service] = {"error": f"{type(error).__name__}: {error}"}
        try:
            status, payload = request_json(f"{PROMETHEUS_URL}/api/v1/targets", timeout=5)
            targets = payload.get("data", {}).get("activeTargets", [])
            report["prometheus_targets"] = {"http_status": status,
                "jobs": [{"job": target.get("labels", {}).get("job"), "health": target.get("health"),
                          "last_error": target.get("lastError"), "last_scrape": target.get("lastScrape")}
                         for target in targets]}
        except Exception as error:
            report["prometheus_targets"] = {"error": f"{type(error).__name__}: {error}"}
        live_queries = {}
        for name, query in endpoint_queries(30).items():
            try:
                value, timestamp, status = query_prometheus(query, evaluation_time=time.time())
                live_queries[name] = {"status": status, "value": value, "sample_timestamp": timestamp}
            except Exception as error:
                live_queries[name] = {"status": f"query_exception:{type(error).__name__}:{error}"}
        report["prometheus_query_checks"] = live_queries
        print(json.dumps(report, indent=2))
        return 0
    if args.resume and args.campaign_dir is None:
        raise SystemExit("--resume requires the original --campaign-dir")
    if args.pilot == 0 and args.valid_trials > 500:
        raise SystemExit("--valid-trials cannot exceed the approved 500-trial range")
    result = run_campaign(args)
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
