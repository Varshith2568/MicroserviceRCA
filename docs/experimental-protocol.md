# Microservice RCA experimental protocol v2

Status: implemented in the collector and scenario manifest; no new collection is authorized by this document.

## Service path and timeouts

The observed flow is `Order /order -> Inventory /stock -> Payment /pay`. Order calls Inventory first and only calls Payment after Inventory succeeds. Each Order-to-service HTTP call has a 3-second timeout in `services/order/main.py`. A fault delay at or above 3 seconds can therefore produce an intentional cascade: Order returns 504 and Payment is not reached when Inventory blocks first. The external collector timeout is 10 seconds by default so it can observe Order's 504 response.

EXP004 remains unchanged at 3–5 seconds Inventory latency. Its expected reachability is Order=`reached`, Inventory=`reached`, Payment=`not_reached`. Its missing Payment feature metrics are represented as not reached by design, not as zero measurements and not as accidental telemetry loss. EXP014 has the same reachability pattern for deterministic Inventory errors. Payment high-latency scenarios reach Payment but can cause Order 504 responses.

## Scenario reachability and response validation

Every executable scenario declares expected service reachability (`reached`, `not_reached`, or `not_applicable`), a minimum request count for each reached service, expected Order status codes, allowed downstream status outcomes, expected service 5xx classes/failure rates, and a validation policy. Client-observed downstream outcomes come from Order response headers and remain separate from Prometheus estimates.

For scenarios with intermittent errors, HTTP 200 and 502 are allowed at Order, while the downstream service can report 200 or 503. Deterministic service errors require the expected 502 at Order and 503 at the faulty service. High-latency scenarios at or above the 3-second dependency timeout expect Order 504 and a downstream timeout outcome. The traffic client records exact HTTP status codes and a separate client timeout count. Successful Order responses are not required where failures are the declared outcome; the minimum response threshold counts any HTTP response, including expected 502/504.

The `min_requests` gate applies only to services expected to be reached. `not_reached` services must have no client-observed downstream calls and no positive Prometheus request estimate. `not_applicable` services are excluded from feature requirements. Intentional telemetry impairment is separately labeled and may omit only the declared metrics.

## Traffic profile

Traffic is generated through Order only. The collector offers the declared rate with bounded concurrency and records actual submitted requests, responses, client timeouts/errors, exact Order status-code counts, and per-downstream status/timeout counts. Client-observed counts are integers. Prometheus `increase()` results are floating-point estimates and live in `telemetry`.

The nominal profile is 1 request/second for 60 seconds, 10 seconds warm-up, maximum 4 concurrent requests, 10-second collector timeout, and a minimum of 10 requests for each service expected to be reached. Baseline lower and upper profiles use 0.5 and 2 requests/second respectively, also for 60 seconds and with concurrency capped at 4. Each executable scenario records its exact profile.

## Telemetry isolation

After applying fault configuration and the configured settling delay, the collector sends one warm-up request to each route the scenario expects to reach. This creates handler-labeled request and histogram counter series. Warm-up results are recorded separately and excluded from the trial's request outcomes and telemetry. No warm-up request is sent to services declared `not_reached` or `not_applicable`; EXP004 therefore does not warm up Payment. The collector waits until Prometheus has scraped the initialized metric families, records those exact per-service baseline timestamps, and only then starts measurement traffic. A retry repeats this process after the preceding attempt's end, preventing old and retry samples from crossing the baseline.

The trial end/evaluation timestamp is the latest post-traffic target scrape timestamp. Prometheus queries are evaluated at that recorded timestamp. Each service gets an independent range whose left edge includes its initialized baseline sample by one millisecond and excludes earlier samples. Fractional PromQL durations use integer milliseconds, and whole seconds use integer seconds. The effective query range, baseline timestamp, post-traffic sample timestamp, evaluation timestamp, optional impairment offset, scrape coverage, and per-service sample age are recorded. Future trial samples cannot enter a query evaluated at this fixed timestamp; retries establish new baselines after the preceding attempt ends. A missing initialized baseline, missing post-traffic scrape, stale/insufficient coverage, or unisolatable range invalidates the attempt. Expected-unreachable services have no fabricated request estimates.

The stale-snapshot impairment scenario uses a declared 45-second PromQL `offset` while still evaluating the query at the trial end timestamp. The effective data end and offset are recorded; its freshness threshold is scenario-specific. The missing-family impairment masks only the named Payment duration-histogram features and records `intentionally_impaired`; other telemetry and reachability checks remain active.

## Matrix reconciliation

The 20 proposed design rows are preserved with their BASE/SINGLE/COMBO/IMPAIR IDs in `experiments/design/scenario-matrix-v1.json`, and each row now maps to explicit executable cases. The 19 existing EXP001–EXP019 scenario IDs and their fault values remain intact. The executable manifest has 24 rows: those 19 existing cases, three separate baseline traffic profiles, and two telemetry-impairment cases. Existing low/medium/high fault levels remain separate cases and map under their design class. EXP004 is not merged into a below-timeout case. A future optional near-timeout Inventory case must be a separately named/versioned scenario with latency below 3 seconds and an explicit research rationale.

## Trial record and validity

New records use `trial-v2` (`schemas/trial-v2.schema.json`). Exact client outcomes and Prometheus estimates have distinct fields and types. Multiple injected causes are kept separately. An invalid attempt remains in the JSONL ledger with reason codes; retries link to the prior trial ID. A campaign stops at its configured global attempt cap. CSV materialization is append-safe/exclusive and limited to a new campaign directory.

The scenario matrix includes explicit traffic rates, durations, concurrency, timeouts, numeric fault values, expected reachability, status behavior, telemetry requirements, and impairment metadata. The full collection plan is encoded in `experiments/full_campaign_plan_400.json` and requires user approval before execution.

## 400-record allocation and independent runs

The balanced core is 384 valid records: four baseline scenarios × 16, twelve single-fault scenarios × 16, four multi-fault scenarios × 16, two cascading-failure scenarios × 16, and two telemetry-impairment scenarios × 16. The additional 16 records add four repetitions to each of EXP004, EXP014, IMPAIR-01, and IMPAIR-02. This gives the intentional cascade and telemetry-impairment edge cases more scenario-specific evidence without reducing any other scenario's quota. Final per-scenario quotas are in `experiments/full_campaign_plan_400.json`.

There are four independent run IDs. Runs 1–3 are assigned to training and run 4 to testing; the split is persisted in the campaign configuration and final manifest. The four run blocks are ordered from a campaign-specific seed, and scenarios are shuffled within each run. Each regular scenario has four repetitions per run. EXP004, EXP014, IMPAIR-01, and IMPAIR-02 have five repetitions per run. Each run has 100 assigned slots. Each slot keeps its run ID, repetition, and split across retries. Model features must exclude IDs, timestamps, and repetition metadata. This split tests run-level generalization for known scenarios; it is not a scenario-held-out evaluation.

## Quotas, retries, and safe resume

The campaign stores its complete slot plan, scenario quotas, configuration hash, scenario-file hash, plan-file hash, and run split before traffic starts. The append-only checkpoint is the source of truth for attempt count across all invocations. An invalid attempt remains in the ledger; retries stay attached to the same slot and point to the preceding attempt. At most two retries are allowed per slot, and the campaign-wide cap is 1,200 attempts. A quota exhausted after three failed attempts makes the campaign terminal and explicitly incomplete; no other scenario can replace it. Resume verifies hashes, slot assignments, retry chains, IDs, and campaign compatibility before continuing. A terminal manifest prevents accidental restart or duplicate completed slots.

## Coverage accounting and service status classes

Scrape coverage is calculated per service from observed `count_over_time(up[window])` samples divided by expected scrape samples between the recorded baseline and the service's latest recorded scrape timestamp. Both endpoints are actual scrape timestamps, so expected cadence intervals use the nearest integer interval count plus the baseline sample. Ratios above 1 are invalid data-quality results, not values to clamp; a coverage threshold remains scenario-defined and unchanged. The overall ratio is the minimum per-service coverage ratio.

The validator enforces `expected_service_status_classes` for observed HTTP status codes in downstream client outcomes, in addition to exact allowed status codes, timeouts, and failure-rate rules. For `not_reached` services, no downstream status class is expected; the collector enforces absence of calls and uses scenario-specific telemetry semantics. EXP004's Inventory timeout and Payment `not_reached` behavior remain valid. IMPAIR-01 keeps its declared masked Payment histogram features as intentionally impaired. IMPAIR-02 is a 45-second stale telemetry snapshot and must remain labeled stale; it is not a noisy-telemetry injection.
