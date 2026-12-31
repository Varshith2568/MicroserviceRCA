import os
import time

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram

app = FastAPI(title="Order Service")

INVENTORY_URL = os.getenv("INVENTORY_URL", "http://inventory:8000/stock")
PAYMENT_URL = os.getenv("PAYMENT_URL", "http://payment:8000/pay")

downstream_requests = Counter(
    "downstream_requests",
    "Total downstream requests by service, outcome and HTTP status",
    ["service", "outcome", "status_code"]
)

downstream_request_duration = Histogram(
    "downstream_request_duration_seconds",
    "Duration of downstream requests in seconds",
    ["service"]
)


def downstream_failure_headers(
    service: str,
    outcome: str | int,
    *,
    inventory_status: int | None = None
) -> dict[str, str]:
    headers = {}

    if inventory_status is not None:
        headers["X-Inventory-Status"] = str(inventory_status)

    headers["X-Downstream-Service"] = service
    headers["X-Downstream-Outcome"] = str(outcome)
    return headers


def call_downstream(
    service: str,
    url: str,
    *,
    inventory_status: int | None = None
):
    start_time = time.perf_counter()
    response = None

    try:
        response = requests.get(url, timeout=3)
        response.raise_for_status()

        downstream_requests.labels(
            service=service,
            outcome="success",
            status_code=str(response.status_code)
        ).inc()

        return response

    except requests.Timeout:
        downstream_requests.labels(
            service=service,
            outcome="timeout",
            status_code="none"
        ).inc()

        raise HTTPException(
            status_code=504,
            detail=f"{service.capitalize()} Service timed out",
            headers=downstream_failure_headers(
                service, "timeout",
                inventory_status=inventory_status
            )
        )

    except requests.HTTPError as error:
        error_response = getattr(error, "response", None)
        status = (
            error_response.status_code
            if error_response is not None
            else response.status_code if response is not None else None
        )
        status_label = str(status) if status is not None else "none"

        downstream_requests.labels(
            service=service,
            outcome="http_error",
            status_code=status_label
        ).inc()

        raise HTTPException(
            status_code=502,
            detail=f"{service.capitalize()} Service failed",
            headers=downstream_failure_headers(
                service, status_label,
                inventory_status=inventory_status
            )
        )

    except requests.ConnectionError:
        downstream_requests.labels(
            service=service,
            outcome="connection_error",
            status_code="none"
        ).inc()

        raise HTTPException(
            status_code=502,
            detail=f"{service.capitalize()} Service connection failed",
            headers=downstream_failure_headers(
                service, "connection_error",
                inventory_status=inventory_status
            )
        )

    except requests.RequestException:
        downstream_requests.labels(
            service=service,
            outcome="client_error",
            status_code="none"
        ).inc()

        raise HTTPException(
            status_code=502,
            detail=f"{service.capitalize()} Service request failed",
            headers=downstream_failure_headers(
                service, "client_error",
                inventory_status=inventory_status
            )
        )

    finally:
        downstream_request_duration.labels(
            service=service
        ).observe(time.perf_counter() - start_time)


@app.get("/health")
def health():
    return {"service": "order", "status": "healthy"}


@app.get("/order")
def create_order():
    inventory_response = call_downstream(
        "inventory", INVENTORY_URL
    )

    payment_response = call_downstream(
        "payment",
        PAYMENT_URL,
        inventory_status=inventory_response.status_code
    )

    return JSONResponse(
        status_code=200,
        headers={
            "X-Inventory-Status": str(inventory_response.status_code),
            "X-Payment-Status": str(payment_response.status_code)
        },
        content={
            "order_status": "completed",
            "inventory": inventory_response.json(),
            "payment": payment_response.json()
        }
    )


Instrumentator().instrument(app).expose(app, endpoint="/metrics")
