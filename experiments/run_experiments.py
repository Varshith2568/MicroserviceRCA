
import json
import csv
import subprocess
import time
import urllib.request
import urllib.error
import urllib.parse

from pathlib import Path
from datetime import datetime

PROJECT_DIR = Path(__file__).resolve().parent.parent

SCENARIOS_FILE = PROJECT_DIR / "experiments" / "fault_scenarios.json"
OVERRIDE_FILE = PROJECT_DIR / "experiments" / "compose.override.yml"
RESULTS_FILE = PROJECT_DIR / "datasets" / "rca_telemetry_dataset.csv"

BASE_COMPOSE = PROJECT_DIR / "docker-compose.yml"

PROMETHEUS_URL = "http://localhost:9090"

ORDER_URL = "http://localhost:8001/order"
PAYMENT_URL = "http://localhost:8002/pay"
INVENTORY_URL = "http://localhost:8003/stock"

REPETITIONS = 20
TRAFFIC_DURATION = 20
TRAFFIC_INTERVAL = 1

METRIC_WINDOW_RESET = 35


def run_docker_command(command):
    print(f"\nRunning: {' '.join(command)}")

    subprocess.run(
        command,
        cwd=PROJECT_DIR,
        check=True
    )


def apply_fault_modes(inventory_fault, payment_fault):
    override_content = f"""
services:
  inventory:
    environment:
      INVENTORY_FAULT_MODE: {inventory_fault}
      INVENTORY_FAULT_DELAY: "2.0"

  payment:
    environment:
      FAULT_MODE: {payment_fault}
      FAULT_DELAY: "2.0"
"""

    OVERRIDE_FILE.write_text(override_content)

    run_docker_command([
        "docker", "compose",
        "-f", str(BASE_COMPOSE),
        "-f", str(OVERRIDE_FILE),
        "up", "-d", "--force-recreate",
        "inventory", "payment"
    ])


def check_service_health(url, expected_fault_mode):
    for attempt in range(30):
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                data = json.loads(response.read().decode())

                if data.get("fault_mode") == expected_fault_mode:
                    return True

        except Exception:
            pass

        time.sleep(2)

    return False


def call_endpoint(url, timeout=10):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status

    except urllib.error.HTTPError as error:
        return error.code

    except Exception:
        return 0


def generate_traffic():
    print(f"Generating traffic for {TRAFFIC_DURATION} seconds...")

    start_time = time.time()
    request_count = 0

    endpoints = [
        ORDER_URL,
        PAYMENT_URL,
        INVENTORY_URL
    ]

    while time.time() - start_time < TRAFFIC_DURATION:
        for endpoint in endpoints:
            call_endpoint(endpoint)
            request_count += 1

        time.sleep(TRAFFIC_INTERVAL)

    print(f"Requests attempted: {request_count}")


def prometheus_query(query):
    encoded_query = urllib.parse.quote(query)

    url = f"{PROMETHEUS_URL}/api/v1/query?query={encoded_query}"

    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            data = json.loads(response.read().decode())

        if data["status"] != "success":
            return None

        result = data["data"]["result"]

        if not result:
            return None

        return float(result[0]["value"][1])

    except Exception as error:
        print(f"Prometheus query failed: {error}")
        return None


def collect_metrics():
    queries = {
        "payment_avg_latency": (
            'sum(rate(http_request_duration_seconds_sum{job="payment",handler="/pay"}[1m])) '
            '/ sum(rate(http_request_duration_seconds_count{job="payment",handler="/pay"}[1m]))'
        ),

        "order_avg_latency": (
            'sum(rate(http_request_duration_seconds_sum{job="order",handler="/order"}[1m])) '
            '/ sum(rate(http_request_duration_seconds_count{job="order",handler="/order"}[1m]))'
        ),

        "inventory_avg_latency": (
            'sum(rate(http_request_duration_seconds_sum{job="inventory",handler="/stock"}[1m])) '
            '/ sum(rate(http_request_duration_seconds_count{job="inventory",handler="/stock"}[1m]))'
        ),

        "payment_5xx_rate": (
            'sum(rate(http_requests_total{job="payment",handler="/pay",status=~"5.."}[1m]))'
        ),

        "inventory_5xx_rate": (
            'sum(rate(http_requests_total{job="inventory",handler="/stock",status=~"5.."}[1m]))'
        ),

        "order_5xx_rate": (
            'sum(rate(http_requests_total{job="order",handler="/order",status=~"5.."}[1m]))'
        )
    }

    metrics = {}

    for metric_name, query in queries.items():
        value = prometheus_query(query)

        metrics[metric_name] = value

        print(f"{metric_name}: {value}")

    return metrics


def main():
    with open(SCENARIOS_FILE, "r") as file:
        scenarios = json.load(file)

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    results = []

    for scenario in scenarios:

        print("\n" + "=" * 60)
        print(
            f"Scenario {scenario['experiment_id']}: "
            f"{scenario['name']}"
        )
        print("=" * 60)

        apply_fault_modes(
            scenario["inventory_fault"],
            scenario["payment_fault"]
        )

        inventory_ready = check_service_health(
            "http://localhost:8003/health",
            scenario["inventory_fault"]
        )

        payment_ready = check_service_health(
            "http://localhost:8002/health",
            scenario["payment_fault"]
        )

        if not inventory_ready or not payment_ready:
            print("Services failed to become ready. Skipping scenario.")
            continue

        print("Fault modes verified.")

        print(
            f"Waiting {METRIC_WINDOW_RESET} seconds "
            "for previous metric window to clear..."
        )

        time.sleep(METRIC_WINDOW_RESET)

        for repetition in range(1, REPETITIONS + 1):

            print(
                f"\nRun {repetition}/{REPETITIONS} "
                f"for {scenario['experiment_id']}"
            )

            generate_traffic()

            metrics = collect_metrics()

            row = {
                "timestamp": datetime.now().isoformat(),
                "experiment_id": scenario["experiment_id"],
                "repetition": repetition,
                "name": scenario["name"],
                "inventory_fault": scenario["inventory_fault"],
                "payment_fault": scenario["payment_fault"],
                "expected_root_cause": scenario["expected_root_cause"],
                **metrics
            }

            results.append(row)

            print("Collected repetition.")

    if results:

        fieldnames = list(results[0].keys())

        with open(RESULTS_FILE, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(results)

        print(f"\nDataset saved to: {RESULTS_FILE}")
        print(f"Total records collected: {len(results)}")

    else:
        print("\nNo experiment results were collected.")


if __name__ == "__main__":
    main()
