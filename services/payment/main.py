
import os
import time
import random

from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(title="Payment Service")

FAULT_MODE = os.getenv("FAULT_MODE", "normal")

FAULT_DELAY_MIN = float(os.getenv("FAULT_DELAY_MIN", "2.0"))
FAULT_DELAY_MAX = float(os.getenv("FAULT_DELAY_MAX", "2.0"))

FAILURE_RATE = float(os.getenv("FAILURE_RATE", "0.3"))


@app.get("/health")
def health():
    return {
        "service": "payment",
        "status": "healthy",
        "fault_mode": FAULT_MODE,
        "delay_min": FAULT_DELAY_MIN,
        "delay_max": FAULT_DELAY_MAX,
        "failure_rate": FAILURE_RATE
    }


@app.get("/pay")
def pay():

    if FAULT_MODE == "latency":
        delay = random.uniform(FAULT_DELAY_MIN, FAULT_DELAY_MAX)
        time.sleep(delay)

    elif FAULT_MODE == "error":
        raise HTTPException(
            status_code=503,
            detail="Payment Service temporarily unavailable"
        )

    elif FAULT_MODE == "intermittent_error":
        if random.random() < FAILURE_RATE:
            raise HTTPException(
                status_code=503,
                detail="Payment Service intermittently unavailable"
            )

    return {
        "service": "payment",
        "status": "success",
        "message": "Payment processed",
        "fault_mode": FAULT_MODE
    }


Instrumentator().instrument(app).expose(
    app,
    endpoint="/metrics"
)
