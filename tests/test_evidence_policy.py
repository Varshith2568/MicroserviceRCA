"""Regression tests for the explicit abstention policy and FastAPI response."""
import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(os.environ.get("RCA_TEST_PROJECT", ROOT)).resolve()
sys.path.insert(0, str(PROJECT / "rca-engine"))
sys.path.insert(0, str(ROOT / "rca-engine"))
from evidence_policy import assess_evidence, apply_evidence_policy, limited_explanation
from inference import RootCausePredictor
from v4_trial_reader import evaluate_against_injected_causes

CAUSES = [f"cause_{s}_{t}" for s in ("inventory", "payment") for t in ("error", "intermittent_error", "latency")]
PAYMENT = set(CAUSES[3:])


def outcome(n=12, e=0, timeouts=0):
    return dict(attempted=n+timeouts, responses_received=n, http_2xx=n-e, http_3xx=0, http_4xx=0, http_5xx=e, other_status=0, client_errors=0, client_timeouts=timeouts, http_status_codes={"200":n-e,"503":e})


def payload(blocked=False):
    order=outcome(12,12 if blocked else 0)
    order["http_status_codes"]={"502" if blocked else "200":12}
    order["downstream_outcomes"]={"inventory":outcome(12,12 if blocked else 0)}
    if not blocked:
        order["downstream_outcomes"]["payment"]=outcome()
    telemetry={s:dict(avg_latency_s=.001,error_count=12 if blocked and s in ("order","inventory") else 0,error_ratio=1.0 if blocked and s in ("order","inventory") else 0.0,http_request_count=12,request_count=12) for s in ("order","inventory","payment")}
    if blocked:
        telemetry["payment"]={k:None for k in telemetry["payment"]}
    return {"telemetry":telemetry,"request_outcomes":{"order":order}}


def scores():
    return {"model_name":"test", "detected_causes":CAUSES[:], "cause_predictions":{c:{"detected":True,"probability":.99,"threshold":.5} for c in CAUSES}}


class EvidenceGateTest(unittest.TestCase):
    def gate(self, p):
        return apply_evidence_policy(scores(),p["telemetry"],p["request_outcomes"])

    def test_blocked_abstains_without_mutating_raw(self):
        p=payload(True); raw=scores()
        a=apply_evidence_policy(raw,p["telemetry"],p["request_outcomes"])
        self.assertEqual(set(a["insufficient_evidence_causes"]),PAYMENT)
        self.assertEqual(set(a["detected_causes"]),set(CAUSES)-PAYMENT)
        self.assertTrue(all(a["cause_predictions"][c]["raw_detected"] for c in PAYMENT))
        self.assertEqual(raw["detected_causes"],CAUSES)
        self.assertIn("neither confirmed nor ruled out",limited_explanation(a))

    def test_complete_normal_evidence_is_not_abstained(self):
        p=payload()
        self.assertTrue(all(x["sufficient"] for x in assess_evidence(**p).values()))
        self.assertEqual(self.gate(p)["insufficient_evidence_causes"],[])

    def test_explicit_zero_attempts(self):
        p=payload(True)
        p["request_outcomes"]["order"]["downstream_outcomes"]["payment"]=outcome(0)
        self.assertEqual(self.gate(p)["cause_predictions"]["cause_payment_error"]["evidence"]["reason"],"no_downstream_attempts")

    def test_timeout_only_preserves_latency_evidence(self):
        p=payload();p["request_outcomes"]["order"]["downstream_outcomes"]["payment"]=outcome(0,timeouts=3)
        p["telemetry"]["payment"]["avg_latency_s"]=None
        a=self.gate(p)
        self.assertEqual(set(a["insufficient_evidence_causes"]),PAYMENT-{"cause_payment_latency"})
        self.assertIn("cause_payment_latency",a["detected_causes"])

    def test_missing_histogram_only_abstains_latency(self):
        p=payload();p["telemetry"]["payment"]["avg_latency_s"]=None
        self.assertEqual(self.gate(p)["insufficient_evidence_causes"],["cause_payment_latency"])

    def test_missing_downstream_abstains_all(self):
        p=payload();p["request_outcomes"]["order"].pop("downstream_outcomes")
        self.assertEqual(set(self.gate(p)["insufficient_evidence_causes"]),set(CAUSES))

    def test_inconsistent_counts_not_accepted(self):
        p=payload();p["request_outcomes"]["order"]["downstream_outcomes"]["payment"]["responses_received"]=99
        self.assertEqual(set(self.gate(p)["insufficient_evidence_causes"]),PAYMENT)

    def test_ground_truth_not_conflated_with_abstention(self):
        a=self.gate(payload(True))
        e=evaluate_against_injected_causes(a,[{"service":"payment","fault_type":"latency"}])
        self.assertIn("cause_payment_latency",e["false_negatives"])
        self.assertIn("cause_payment_latency",e["abstained_expected_causes"])
        self.assertFalse(e["exact_match"])


class APIEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        model=RootCausePredictor(PROJECT/"rca-engine/artifacts/model_v2/six_cause_model_bundle_v2.joblib")
        with patch.dict(os.environ, {"RCA_MODEL_MODE":"v2"}), patch("inference.RootCausePredictor",return_value=model):
            cls.api=importlib.import_module("api")
        cls.client=TestClient(cls.api.app)

    def test_real_model_blocked_api_and_no_gemini(self):
        p=payload(True)
        with patch.object(self.api,"explainer",Mock()) as explainer:
            r=self.client.post("/predict",json=p)
            self.assertEqual(r.status_code,200,r.text)
            explainer.explain.assert_not_called()
        d=r.json()
        self.assertEqual(set(d["predictions"]["insufficient_evidence_causes"]),PAYMENT)
        self.assertEqual(set(d["evidence"]["predictions"]["insufficient_evidence_causes"]),PAYMENT)
        self.assertIn("neither confirmed nor ruled out",d["explanation"])

    def test_rate_model_api_blocked_and_complete(self):
        from rate_inference import RateRootCausePredictor
        model=RateRootCausePredictor()
        with patch.object(self.api,"predictor",model), patch.object(self.api,"explainer",Mock()) as explainer:
            explainer.explain.return_value="Verified rate test stub"
            r=self.client.post("/predict",json=payload(True))
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(set(r.json()["predictions"]["insufficient_evidence_causes"]),PAYMENT)
            self.assertEqual(r.json()["predictions"]["model_name"],model.model_name)
            explainer.explain.assert_not_called()
            h=self.client.get("/health").json()
            self.assertEqual(h["model"],model.model_name)
            r=self.client.post("/predict",json=payload())
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(r.json()["predictions"]["insufficient_evidence_causes"],[])
            explainer.explain.assert_called_once()

    def test_real_model_complete_api_calls_explainer(self):
        with patch.object(self.api,"explainer",Mock()) as explainer:
            explainer.explain.return_value="Verified test stub"
            r=self.client.post("/predict",json=payload())
            self.assertEqual(r.status_code,200,r.text)
            explainer.explain.assert_called_once()
        self.assertEqual(r.json()["predictions"]["insufficient_evidence_causes"],[])
        self.assertEqual(r.json()["explanation"],"Verified test stub")


if __name__=="__main__":
    unittest.main()
