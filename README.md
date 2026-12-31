# MicroserviceRCA: AI-Powered Microservice Failure Detection and Evidence-Grounded RCA

Research prototype for lightweight multi-label fault diagnosis, controlled fault severity experiments, unseen fault combinations, and evidence-conditioned explanations in a three-service testbed. This is an empirical study, not a claim of production-scale or state-of-the-art RCA.

## Architecture
- Order (`8001`) calls Inventory (`8003`) and then Payment (`8002`), with downstream HTTP outcome headers.
- Prometheus (`9090`) scrapes service metrics every five seconds.
- `experiments/collect_metrics.py` implements controlled injection, traffic, scrape alignment, validation, durable checkpoints, and verified restoration in the current collector.
- `rca-engine/inference.py` loads Random Forest V2 (six binary classifiers; 174 features). The API combines predictions, structured evidence and optional-at-request-time explanation fallback; Gemini configuration is required by the current API at startup.
- FastAPI (`8004`) and the Vite/React frontend (`5173`) expose the prototype. The dashboard includes live Prometheus monitoring; its latest-trial diagnosis uses stored V4 trial data, not a continuous real-time classifier.

## Reproduce the research results (no Docker or Gemini necessary)
From the repository root, using the existing Python environment:
```sh
.venv/bin/python experiments/final_research_evaluation.py --output experiments/reproduction_check
```
Choose a new output directory each time. If installing fresh, create a virtual environment and install `rca-engine/requirements.txt` plus `requests` and `jsonschema` for tests. The saved bundles require scikit-learn 1.8.0. The evaluation verifies campaign counts, CSV/checkpoint consistency by ID, run splits and training/test ID separation and records SHA-256 hashes. It writes a summary JSON and per-trial CSV without modifying existing data. See [final results](docs/FINAL_RESEARCH_REPORT.md) and [explanation case review](docs/EXPLANATION_CASE_REVIEW.md).

## Run the local prototype
Keep the existing stack if healthy. For a new startup, explicitly use normal-state configuration; the historical base compose file sets Payment to latency:
```sh
docker compose -f docker-compose.yml -f experiments/normal-restore-live.yml up -d
```
Check health endpoints and Prometheus target readiness. Put your own Gemini configuration in a private root `.env` file (GEMINI_API_KEY and GEMINI_MODEL); do not commit it. Start API and frontend in separate terminals:
```sh
cd rca-engine && ../.venv/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8004
```
```sh
cd frontend && npm ci && npm run dev
```
Open the Vite local address. With dependencies already installed, `npm run dev` is sufficient. Check API health at `http://localhost:8004/health`. For a controlled live inference demonstration use the root command below, with a 60-second measurement consistent with the principal training campaigns; do not assume correct predictions at other durations:
```sh
.venv/bin/python experiments/run_live_inference.py --api-url http://localhost:8004/predict --duration 60 --rate 1 --timeout 10
```
Do not run this during a research campaign, since its traffic would interfere with trial measurements.

## Data and limitations
The original 400-trial and V4 400-trial campaigns are separate. V4 Run 4 is the held-out run (UUID `9c51ca08-aeec-586a-89e0-1356ceea1fbb`). The older data and targeted campaigns have unverified restoration fields; V4 has 400 verified accepted trials and two invalid attempts. Do not combine all trials into a single accuracy denominator or claim they are independent production incidents. Preserve raw datasets, manifests and model bundles. See [data protection](docs/data-protection.md), [experimental protocol](docs/experimental-protocol.md), [collector](docs/collector.md), and [V4 status](docs/V4_EXECUTION_STATUS.md).

## Tests
```sh
.venv/bin/python -m unittest discover -s tests -v
```
The new evaluation tests exercise the rule baseline and non-mutating input masks. The full test suite also needs the service/test dependencies. Do not redistribute API credentials, virtual environments, node_modules, or the private .env file.
