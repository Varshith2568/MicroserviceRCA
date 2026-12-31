import importlib.util
import io
import sys
import types
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch

import requests
from fastapi import HTTPException

from experiments import collect_metrics as collector


ROOT = Path(__file__).resolve().parents[1]


def load_order_module():
    """Load the service route without requiring its container-only metrics package."""
    module_name = "order_service_under_test"
    fake_metrics = types.ModuleType("prometheus_fastapi_instrumentator")

    class FakeInstrumentator:
        def instrument(self, app):
            return self

        def expose(self, app, endpoint):
            return None

    fake_metrics.Instrumentator = FakeInstrumentator
    previous = sys.modules.get("prometheus_fastapi_instrumentator")
    sys.modules["prometheus_fastapi_instrumentator"] = fake_metrics
    try:
        spec = importlib.util.spec_from_file_location(module_name, ROOT / "services/order/main.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if previous is None:
            sys.modules.pop("prometheus_fastapi_instrumentator", None)
        else:
            sys.modules["prometheus_fastapi_instrumentator"] = previous


class FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self.payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


class OrderDownstreamHeaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.order = load_order_module()

    def test_inventory_success_followed_by_payment_503_preserves_both(self):
        inventory = FakeResponse(200, {"service": "inventory"})
        payment = FakeResponse(503)
        with patch.object(self.order.requests, "get", side_effect=[inventory, payment]) as get:
            with self.assertRaises(HTTPException) as raised:
                self.order.create_order()
        self.assertEqual(get.call_count, 2)
        self.assertEqual(raised.exception.status_code, 502)
        self.assertEqual(raised.exception.headers["X-Inventory-Status"], "200")
        self.assertEqual(raised.exception.headers["X-Downstream-Service"], "payment")
        self.assertEqual(raised.exception.headers["X-Downstream-Outcome"], "503")

    def test_inventory_timeout_prevents_payment_call_and_is_reported(self):
        with patch.object(self.order.requests, "get", side_effect=requests.Timeout("slow inventory")) as get:
            with self.assertRaises(HTTPException) as raised:
                self.order.create_order()
        get.assert_called_once()
        self.assertEqual(raised.exception.status_code, 504)
        self.assertEqual(raised.exception.headers["X-Downstream-Service"], "inventory")
        self.assertEqual(raised.exception.headers["X-Downstream-Outcome"], "timeout")
        self.assertNotIn("X-Inventory-Status", raised.exception.headers)

    def test_both_downstreams_succeed_reports_each_status(self):
        inventory = FakeResponse(200, {"service": "inventory"})
        payment = FakeResponse(200, {"service": "payment"})
        with patch.object(self.order.requests, "get", side_effect=[inventory, payment]):
            response = self.order.create_order()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["X-Inventory-Status"], "200")
        self.assertEqual(response.headers["X-Payment-Status"], "200")

    def test_collector_extracts_both_outcomes_from_payment_error_response(self):
        headers = Message()
        headers["X-Inventory-Status"] = "200"
        headers["X-Downstream-Service"] = "payment"
        headers["X-Downstream-Outcome"] = "503"
        error = collector.urllib.error.HTTPError("http://order/order", 502, "Bad Gateway", headers,
                                                  io.BytesIO(b"{}"))
        with patch.object(collector.urllib.request, "urlopen", side_effect=error):
            result = collector.perform_request("http://order/order", timeout=10)
        self.assertEqual(result["status"], 502)
        self.assertEqual(result["downstream_outcomes"], {"inventory": "200", "payment": "503"})

    def test_collector_extracts_inventory_timeout_without_payment_outcome(self):
        headers = Message()
        headers["X-Downstream-Service"] = "inventory"
        headers["X-Downstream-Outcome"] = "timeout"
        error = collector.urllib.error.HTTPError("http://order/order", 504, "Gateway Timeout", headers,
                                                  io.BytesIO(b"{}"))
        with patch.object(collector.urllib.request, "urlopen", side_effect=error):
            result = collector.perform_request("http://order/order", timeout=10)
        self.assertEqual(result["status"], 504)
        self.assertEqual(result["downstream_outcomes"], {"inventory": "timeout"})


if __name__ == "__main__":
    unittest.main()
