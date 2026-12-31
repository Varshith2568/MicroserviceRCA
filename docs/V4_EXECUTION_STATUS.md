# V4 Experiment Execution Status

Updated: 2026-12-23 11:38 IST

## Current state — resumed and running

Updated: 2026-12-23 (Asia/Kolkata)

- The on-disk campaign had advanced beyond the earlier paused checkpoint before this audit. The existing collector was already running with the approved command and campaign directory; no second collector was started.
- Current observed progress at approximately 2026-12-23 11:53 IST: 176 valid attempts, 2 invalid attempts, 178 checkpoint rows, and latest slot order 176. The checkpoint SHA-256 at that observation was `1f11b7ee44f4e2ff7c8240f820621cc1ab5671a6a58f4d51a154e53cee0f55d4` and will change as the active collector appends records. The latest completed record reports verified restoration.
- Campaign ID, persistent plan hash, and collector resume validation match the existing campaign. The previous recorded SHA-256 in this file was for the earlier paused checkpoint and is therefore historical, not the current ledger hash.
- Docker reports Order, Inventory, Payment, and Prometheus containers running. Prometheus is ready and all three service targets are UP. Order health is healthy. Inventory and Payment are healthy; they reported a latency fault during the live trial check, so their current fault values were left to the collector's trial and restoration lifecycle.
- Do not launch another collector while the existing approved resume process is active. The collector checkpoints after each attempt and stops if restoration verification fails.

## Previous paused checkpoint (superseded)

- Audit identified the approved 400-valid-trial plan in `experiments/full_campaign_plan_400.json`: 24 scenarios, four run IDs, 100 trial slots per run, 400 slots total. Runs 1–3 are train and run 4 is test; the campaign plan is executed without model training or threshold changes.
- All 24 scenario IDs match the plan and pass collector scenario validation. No duplicate IDs were found.
- The four named V4 pilots each have one valid checkpoint record, a matching CSV row, and verified normal-state restoration. Their campaign split is `pilot`, so they do not fill the approved campaign's train/test run slots. They are preserved and will not be rerun as pilot campaigns.
- Baseline tests: `python3 -m unittest discover -s tests -v` passed (81 tests).
- The collector has no active process. The checkpoint is saved as append-only JSONL with a trailing newline; SHA-256: `c0c4c850af267122eabef81d6adb75bcc30fa63e9b19ee1fd81482632538d97c`.
- Campaign ID: `e335f6e4-b4fd-481f-a1ba-42d0aba40d43`. Campaign directory: `datasets/v4_full_campaign_20261222_01`. The latest checkpoint record is trial order 156 (invalid EXP012); the latest valid record is trial order 155.
- Campaign progress: **155 valid / 400**, **157 total attempts**, **2 invalid attempts**, **1 retry link**, and **245 valid slots remaining**.
- Invalid trial 47 (EXP008, `2f6bf4c0-5dce-465a-b5e1-6759720f389d`) was retried successfully; the retry is valid and links to the original attempt. Invalid trial 156 (EXP012, `d807066f-0683-4e1f-8c54-a393b51cc6cb`) was interrupted during the pause attempt. It is present in the checkpoint with `KeyboardInterrupt` and failed in-collector restoration. The collector has stopped.
- After the collector stopped, `restore_normal` verified Inventory and Payment at exact normal fault settings. Final read-only checks confirmed Order healthy, Inventory and Payment healthy and normal, and all three Prometheus targets up. Restoration is currently verified; failed restoration fields in the two invalid records remain unchanged.
- No terminal `manifest.json` or campaign CSV materializations exist because the 400 valid slots are incomplete. The plan and scenario files are unchanged.

## Resume procedure

The existing campaign directory is `datasets/v4_full_campaign_20261222_01`. It already exists and must not be recreated. Resume the same campaign with:

```sh
python3 experiments/collect_metrics.py \
  --plan-file experiments/full_campaign_plan_400.json \
  --campaign-dir datasets/v4_full_campaign_20261222_01 \
  --max-retries 2 --max-attempts 1200 --resume
```

The invalid EXP012 slot (trial order 156) remains to be retried by the collector. The previously invalid EXP008 slot has one successful linked retry. Do not edit the scenario or plan files; the collector verifies their hashes. If a terminal manifest reports an incomplete campaign, preserve it and diagnose before making a new campaign.

Before resuming, verify normal service health and Prometheus target health. After completion, independently compare `checkpoint.jsonl` to both CSV views and inspect every trial's expected/observed outcomes and restoration fields. Campaign CSV views do not exist yet because the collector materializes them at successful terminal completion. Stop execution if restoration cannot be verified.

## Deliverables

- Final reports: `docs/V4_EXPERIMENT_EXECUTION_REPORT.md` and `.json` (to be completed from verified campaign evidence).
- This status file must be updated after campaign progress and on final completion.

## Final retrospective verification (23 Dec 2026)

The historical running/paused notes above are superseded by the completed on-disk campaign: 400 accepted trials, 402 attempts, 2 invalid attempts, 24 scenarios, 100 accepted trials per run. All 400 accepted trials have verified fault configuration and normal restoration. The held-out split is Run 4, UUID `9c51ca08-aeec-586a-89e0-1356ceea1fbb`. Run 2 (UUID `62fba782-9b9b-5c9e-93f6-f208d4518565`) is a train-designated V4 run and must not be referred to as Run 4. No new campaign is necessary. The final research evaluation independently checks the manifest, checkpoint IDs and CSV IDs; see FINAL_RESEARCH_REPORT.md.
