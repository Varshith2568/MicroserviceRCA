

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference import RootCausePredictor
from evidence_builder import build_evidence
from evidence_policy import apply_evidence_policy, limited_explanation
from v4_trial_reader import load_latest_valid_trial, evaluate_against_injected_causes

app = FastAPI(
    title="Microservice RCA API",
    description="AI-powered microservice failure detection and root cause prediction",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


try:
    model_mode = os.getenv("RCA_MODEL_MODE", "v2").lower()
    if model_mode == "v2":
        predictor = RootCausePredictor()
    elif model_mode == "rate":
        from rate_inference import RateRootCausePredictor
        predictor = RateRootCausePredictor()
    else:
        raise ValueError("RCA_MODEL_MODE must be v2 or rate")
except Exception as exc:
    raise RuntimeError(
        f"Failed to load RCA model bundle: {exc}"
    ) from exc

# Initialize lazily: an unavailable Gemini key must not disable ML predictions.
explainer = None


class PredictionRequest(BaseModel):
    telemetry: dict = Field(
        ...,
        description="Nested service telemetry from the collector"
    )

    request_outcomes: dict = Field(
        ...,
        description="Client-observed request and downstream outcomes"
    )
    telemetry_quality: dict = Field(
        default_factory=dict,
        description="Prometheus telemetry quality information"
    )
    trial: dict | None = Field(
        default=None,
        description="Optional V4 trial metadata for ground-truth evaluation"
    )


@app.get("/")
def root():
    return {
        "service": "Microservice RCA API",
        "status": "running",
        "version": "2.0.0"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": predictor.model_name,
        "supported_causes": len(predictor.causes),
        "expected_features": len(predictor.feature_columns)
    }



@app.get("/trials/latest")
def latest_valid_trial():
    try:
        return load_latest_valid_trial()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load V4 trial: {exc}"
        ) from exc


@app.post("/predict")
def predict(request: PredictionRequest):

    global explainer
    try:
        # Step 1: ML-based root cause prediction
        predictions = predictor.predict(
            request.telemetry,
            request.request_outcomes
        )

        predictions = apply_evidence_policy(predictions, request.telemetry, request.request_outcomes)

        # Step 2: Build structured evidence
        evidence = build_evidence(
            telemetry=request.telemetry,
            request_outcomes=request.request_outcomes,
            predictions=predictions,
            telemetry_quality=request.telemetry_quality
        )

        # Step 3: Generate Gemini explanation
        try:
            if predictions["insufficient_evidence_causes"]:
                explanation = limited_explanation(predictions)
            else:
                if explainer is None:
                    from llm.rca_explainer import RCAExplainer
                    explainer = RCAExplainer()
                explanation = explainer.explain(evidence)
        except Exception as exc:
            print(f"Gemini explanation unavailable: {exc}")
            explanation = "Gemini explanation unavailable. Refer to ML predictions and structured evidence."

        # Step 4: Return combined result
        response = {
            "predictions": predictions,
            "evidence": evidence,
            "explanation": explanation
        }

        # Ground-truth evaluation happens after ML prediction.
        # Injected causes are never passed into the model or explainer.
        if (
            request.trial
            and request.trial.get("campaign_id") == "e335f6e4-b4fd-481f-a1ba-42d0aba40d43"
            and request.trial.get("is_valid") is True
        ):
            response["trial"] = request.trial
            response["evaluation"] = evaluate_against_injected_causes(
                predictions,
                request.trial.get("injected_causes", [])
            )

        return response

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        print(f"RCA pipeline error: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Root cause analysis failed."
        ) from exc