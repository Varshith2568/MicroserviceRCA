# RCA Dataset Data Dictionary

## Source
- 400 valid campaign records.
- Original campaign files are not modified.
- Train/test assignment comes from the campaign manifest.

## Predictor dataset
- trial_id: joining identifier; never a model input.
- split: data partition; never a model input.
- Numeric service telemetry and client-observed outcomes.
- Absent HTTP status codes are zero only when the
  corresponding HTTP outcome was observed.
- Unavailable telemetry remains blank.
- available_* indicates whether each predictor exists.
- quality_* indicators describe telemetry quality/reachability.
- Compare models with and without quality indicators.

## Label dataset
- has_injected_fault: whether a fault was injected.
- root_cause_count: number of injected causes.
- cause_*: multi-label service/fault indicators.
- telemetry_impaired: whether telemetry was impaired.
- impairment_*: impairment-type labels.

## Leakage precautions
- Never use labels as predictors.
- Never use trial_id or split as predictors.
- Fit imputation and preprocessing on training data only.
- Keep the test partition locked during model development.

## Known limitations
- Stale telemetry values remain observed but may not
  represent current service behaviour.
- Run-based split has one held-out test run.
- Campaign reset independence was not verified.
