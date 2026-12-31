
from pathlib import Path

import joblib

from live_feature_builder import build_feature_row


BUNDLE_PATH = (
    Path(__file__).parent
    / "artifacts"
    / "model_v2"
    / "six_cause_model_bundle_v2.joblib"
)


class RootCausePredictor:

    def __init__(self, bundle_path=BUNDLE_PATH):
        self.bundle = joblib.load(bundle_path)

        self.model_name = self.bundle["model_name"]
        self.causes = self.bundle["causes"]
        self.feature_columns = self.bundle["feature_columns"]

    def predict(self, telemetry, request_outcomes):

        if not isinstance(telemetry, dict):
            raise TypeError("Telemetry must be a dictionary.")

        if not isinstance(request_outcomes, dict):
            raise TypeError("Request outcomes must be a dictionary.")

        X = build_feature_row(
            telemetry,
            request_outcomes,
            self.feature_columns
        )

        results = {}

        for cause in self.causes:

            item = self.bundle["models"][cause]

            transformed = item["imputer"].transform(X)

            model = item["model"]

            positive_index = list(model.classes_).index(1)

            probability = float(
                model.predict_proba(transformed)[0][positive_index]
            )

            threshold = float(item["threshold"])

            detected = probability >= threshold

            results[cause] = {
                "probability": probability,
                "threshold": threshold,
                "detected": detected
            }

        detected_causes = [
            cause
            for cause, result in results.items()
            if result["detected"]
        ]

        return {
            "model_name": self.model_name,
            "detected_causes": detected_causes,
            "cause_predictions": results
        }


if __name__ == "__main__":

    predictor = RootCausePredictor()

    print("Model loaded:", predictor.model_name)
    print("Supported causes:", len(predictor.causes))
    print("Expected features:", len(predictor.feature_columns))
