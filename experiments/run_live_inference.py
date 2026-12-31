#!/usr/bin/env python3

"""
Live Microservice RCA Runner.

Collects live telemetry and downstream request outcomes,
then submits them to the RCA inference API.

Does not modify Docker configuration or experiment datasets.
"""

import argparse
import json
import sys
import time

import collect_metrics as collector


API_URL = "http://localhost:8000/predict"

SERVICE_METRICS = (
    "request_count",
    "http_request_count",
    "avg_latency_s",
    "error_count",
    "error_ratio",
)


def check_live_health():
    health = {}

    for service, base_url in collector.SERVICE_URLS.items():
        status, payload = collector.request_json(
            f"{base_url}/health",
            timeout=5,
        )

        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(
                f"{service} health check failed: HTTP {status}"
            )

        if payload.get("status") != "healthy":
            raise RuntimeError(
                f"{service} is not healthy: {payload}"
            )

        health[service] = payload

    return health


def run(args):
    print("\n========== LIVE MICROSERVICE RCA ==========")

    # 1. Check services.
    print("\n[1/7] Checking service health...")
    health = check_live_health()
    print(json.dumps(health, indent=2))

    # 2. Check Prometheus.
    print("\n[2/7] Checking Prometheus targets...")
    targets = collector.wait_for_prometheus_targets()
    print(json.dumps(targets, indent=2))

    expected = {
        service: {"state": "reached"}
        for service in collector.SERVICE_URLS
    }

    # 3. Warm up metrics.
    print("\n[3/7] Initializing metric series...")
    warmup = collector.initialize_metric_series(expected)
    print(json.dumps(warmup, indent=2))

    warmup_end = time.time()

    baselines = collector.wait_for_initialized_metric_scrapes(
        expected,
        warmup_end,
    )

    if not baselines:
        raise RuntimeError("Could not establish fresh metric baselines")

    print("Baselines:")
    print(json.dumps(baselines, indent=2))

    # 4. Generate controlled traffic.
    print("\n[4/7] Generating Order traffic...")

    traffic = collector.generate_traffic(
        duration_s=args.duration,
        rate_rps=args.rate,
        timeout_s=args.timeout,
    )

    print("Traffic summary:")
    print(json.dumps({
        "attempts_total": traffic["attempts_total"],
        "actual_duration_s": traffic["actual_duration_s"],
        "achieved_rate_rps": traffic["achieved_rate_rps"],
        "by_endpoint": traffic["by_endpoint"],
        "downstream_outcomes": traffic["downstream_outcomes"],
    }, indent=2))

    traffic["by_endpoint"]["order"]["downstream_outcomes"] = (
        traffic["downstream_outcomes"]
    )

    # 5. Wait for post-traffic scrapes and collect metrics.
    print("\n[5/7] Collecting Prometheus telemetry...")

    measurement_end_epoch = time.time()
    scrapes = collector.wait_for_post_traffic_scrapes(
        measurement_end_epoch
    )

    if not scrapes:
        raise RuntimeError("Post-traffic scrapes not confirmed")

    evaluation_time = time.time()

    windows = collector.isolated_query_windows(
        baselines,
        evaluation_time,
    )

    queries = collector.endpoint_queries(
        windows,
        telemetry_services=set(collector.SERVICE_URLS),
    )

    values, query_info = collector.collect_metrics(
        evaluation_time,
        queries=queries,
    )

    failed_queries = {
        name: status
        for name, status in query_info["statuses"].items()
        if status != "success"
    }

    if failed_queries:
        raise RuntimeError(
            f"Prometheus queries failed: {failed_queries}"
        )

    telemetry = {
        service: {
            metric: values.get(f"telemetry.{service}.{metric}")
            for metric in SERVICE_METRICS
        }
        for service in collector.SERVICE_URLS
    }

    print("Telemetry:")
    print(json.dumps(telemetry, indent=2))

    # 6. Submit live data to RCA API.
    print("\n[6/7] Calling RCA inference API...")

    expected_scrapes = {
        service: collector.expected_scrape_count(
            baselines[service], scrapes[service]
        )
        for service in collector.SERVICE_URLS
    }

    observed_scrapes = {
        service: values.get(f"quality.{service}.scrapes")
        for service in collector.SERVICE_URLS
    }

    coverage = {
        service: (
            float(observed_scrapes[service]) / expected_scrapes[service]
            if observed_scrapes[service] is not None else 0.0
        )
        for service in collector.SERVICE_URLS
    }

    telemetry_quality = {
        "complete": all(
            status == "success"
            for status in query_info["statuses"].values()
        ),
        "missing_metrics": [
            name for name, value in values.items()
            if value is None
        ],
        "scrape_coverage_ratio": min(coverage.values(), default=0.0),
        "scrape_coverage_by_service": coverage,
        "expected_scrapes": expected_scrapes,
        "observed_scrapes_by_service": observed_scrapes,
        "service_reachability": {
            service: {"state": "reached"}
            for service in collector.SERVICE_URLS
        },
        "target_up_by_service": {
            service: values.get(f"quality.{service}.target_up")
            for service in collector.SERVICE_URLS
        },
        "sample_age_by_service": {
            service: values.get(f"quality.{service}.sample_age_s")
            for service in collector.SERVICE_URLS
        },
        "latest_scrape_timestamp_by_service": scrapes,
        "query_status": query_info["statuses"],
    }

    print("Telemetry quality:")
    print(json.dumps(telemetry_quality, indent=2))

    payload = {
        "telemetry": telemetry,
        "request_outcomes": traffic["by_endpoint"],
        "telemetry_quality": telemetry_quality,
    }

    status, prediction = collector.request_json(
        args.api_url,
        timeout=30,
        data=json.dumps(payload).encode("utf-8"),
    )

    if status != 200:
        raise RuntimeError(
            f"RCA API returned HTTP {status}: {prediction}"
        )

    print("\n========== RCA PREDICTION ==========")
    print(json.dumps(prediction, indent=2))

    # 7. Print evidence separately from predictions.
    print("\n[7/7] Live evidence summary:")

    evidence = {
        "service_health": health,
        "prometheus_targets": targets,
        "warmup": warmup,
        "traffic": traffic,
        "telemetry": telemetry,
        "query_statuses": query_info["statuses"],
        "query_windows": windows,
        "post_traffic_scrapes": scrapes,
    }

    print(json.dumps(evidence, indent=2))

    print("\n========== LIVE INFERENCE COMPLETED ==========")


def main():
    parser = argparse.ArgumentParser(
        description="Live Microservice RCA inference"
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=30,
    )

    parser.add_argument(
        "--rate",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
    )

    parser.add_argument(
        "--api-url",
        default=API_URL,
    )

    args = parser.parse_args()

    if args.duration <= 0 or args.rate <= 0 or args.timeout <= 0:
        parser.error("Duration, rate and timeout must be positive")

    try:
        run(args)

    except KeyboardInterrupt:
        print("\nLive inference interrupted.")
        sys.exit(130)

    except Exception as error:
        print(f"\nLIVE INFERENCE FAILED: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
