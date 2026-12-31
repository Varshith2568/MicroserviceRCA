"""Opt-in experimental service-local rate model; original V2 remains default."""
from pathlib import Path
from math import isfinite
import joblib

BUNDLE_PATH = Path(__file__).parent / "artifacts/model_rate/rate_rf_experimental.joblib"


def number(v):
    return float(v) if isinstance(v, (float, int)) and not isinstance(v, bool) and isfinite(v) and v >= 0 else 0.0


class RateRootCausePredictor:
    def __init__(self, bundle_path=BUNDLE_PATH):
        self.bundle = joblib.load(bundle_path)
        self.model_name = self.bundle["model_name"]
        self.causes = self.bundle["causes"]
        self.feature_columns = [f"{s}_{f}" for s in ("inventory", "payment") for f in ("avg_latency_s", "timeout_present", "observed_5xx_proportion", "response_present")]

    def predict(self, telemetry, request_outcomes):
        downstream = request_outcomes.get("order", {}).get("downstream_outcomes", {})
        results = {}
        for cause in self.causes:
            service = cause.split("_")[1]
            o = downstream.get(service, {}) or {}
            t = telemetry.get(service, {}) or {}
            n = number(o.get("responses_received"))
            e = number(o.get("http_5xx"))
            row = [[number(t.get("avg_latency_s")), int(number(o.get("client_timeouts")) > 0), e/n if n else 0, int(n > 0)]]
            model = self.bundle["models"][cause]
            p = float(model.predict_proba(row)[0][list(model.classes_).index(1)])
            threshold = float(self.bundle["threshold"])
            results[cause] = {"probability":p, "threshold":threshold, "detected":p >= threshold}
        return {"model_name":self.model_name, "cause_predictions":results, "detected_causes":[c for c,r in results.items() if r["detected"]]}
