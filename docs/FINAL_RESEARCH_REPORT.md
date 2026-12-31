# Final research evaluation — MicroserviceRCA
Date: 23 December 2026. Retrospective empirical validation of the uploaded snapshot. No model retraining, Docker changes, Gemini requests or new fault-injection campaigns were performed for this finalization.

## Research scope
The defensible contribution is a controlled empirical comparison of lightweight multi-label diagnosis across familiar fault patterns, fault severity variation, a previously unseen pairing, and artificially reduced observational inputs. This study identifies failure modes rather than demonstrating that the Random Forest is superior or solving general RCA. Gemini is a descriptive evidence-conditioned explanation component, not an independently validated diagnostic method.

## Sources and reproducibility
Run from the repository root:
```sh
.venv/bin/python experiments/final_research_evaluation.py --output experiments/reproduction_check
```
The script uses the supplied frozen model bundles and manifest-designated test runs, verifies count and CSV/checkpoint ID consistency, checks training/test ID disjointness, and writes summary JSON with source hashes plus per-trial predictions. The archived outputs are in `experiments/final_research_results/`. It does not modify source records. Use a new output path for each run. This reproduction used Python 3.12, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0 and joblib 1.5.3. The original collector provenance records Python 3.14.2.

- Original campaign: 400 valid, 400 attempts, 300 train / 100 test. Restoration fields were null, not verified.
- V4: 400 valid, 402 attempts, 24 scenarios, 100 trials per run. All valid records have verified fault configuration and restoration. Run 4 UUID is 9c51ca08-aeec-586a-89e0-1356ceea1fbb; do not substitute Run 2. Frozen models did not train on any V4 trial IDs.
- Extensions: 9 training trials and 6 test trials; combined-fault campaign: 15 training trials. Unseen pairing: 15 test trials (one new fault pairing at three severities, five repetitions each). Older campaign restorations are unverified.
- Six campaigns contain 845 valid records in total, not 845 independent production incidents or one test denominator. Pilot records are excluded.
- V1 / V2 / V3 trained on 300 / 309 / 324 trials respectively. All use 174 features (observations and availability indicators). V3 adds 15 combined-fault trials and changes calibration; improvements cannot be attributed only to additional data.
- No campaign ground-truth labels, scenario IDs, or fault parameters pass into the inference function. Some source features reflect scenario-informed expected reachability; see validity threats below.

## Main results
Exact match requires equality of the entire predicted and injected cause set, including empty sets. Micro-F1 pools fault labels across trials. Macro-F1 in the JSON includes all six labels with zero for absent classes; interpret with support counts.

| Test cohort | n | V1 exact / micro-F1 | V2 exact / micro-F1 | V3 exact / micro-F1 | Rules exact / micro-F1 |
|---|---:|---|---|---|---|
| Original held-out run | 100 | 100/100; 1.0000 | 100/100; 1.0000 | 99/100; 0.9945 | 100/100; 1.0000 |
| V4 held-out run | 100 | 98/100; 0.9888 | 99/100; 0.9944 | 98/100; 0.9889 | 100/100; 1.0000 |
| Extension test | 6 | 0/6; 0.6667 | 6/6; 1.0000 | 6/6; 1.0000 | 6/6; 1.0000 |
| Unseen pairing | 15 | 0/15; 0.4211 | 0/15; 0.5714 | 0/15; 0.0556 | 15/15; 1.0000 |

V2 is the best retained Random Forest for deployment among the three candidates. V4 Run 4 has 89 TP, 0 FP, 1 FN, micro precision 1.0000, recall 0.9889, micro F1 0.9944 and six-label macro F1 0.9957. The missed trial is 25f0e11a-2b77-4020-b7be-3ef396913817 (EXP008), injected 0.1 intermittent Inventory error. Observed error ratio 0.017705, probability 0.464542, threshold 0.75. The original training minimum positive error ratio was 0.0353840902601833 for the V2 Inventory intermittent-error samples. This is evidence of a weak signal relative to the training examples, not proof of a universal detection threshold.

On the unseen Inventory intermittent + Payment deterministic pairing, V2 has 12 TP, 0 FP and 18 FN out of 30 injected labels; V3 has 1 TP, 5 FP, 29 FN. Zero exact matches for all three. V2's 100% extension test comes from a shared scenario definition with added training cases and only six records, not unseen-scenario generalization.

### Rule baseline
For each downstream service, flag latency when average latency exceeds 0.05 seconds or the client observes downstream timeouts. When observed HTTP responses are all 5xx, flag deterministic error; when some are 5xx, flag intermittent error. No response/no measurement by itself is not a positive label. The comparison is post-hoc, fixed and specific to this controlled environment; its 50 ms cutoff lies between the original train cohort's non-latency maxima (~3.65 ms Inventory, ~3.61 ms Payment) and latency minima (~276 ms Inventory, ~279 ms Payment). It is not a production SLO. The rules are a comparator, not a replacement for a general-purpose production RCA method. Results reveal simple distinguishability of the controlled fault patterns and a significant generalization problem for the RF models; they cannot establish universal superiority.

## Offline sensitivity to removal of observable evidence
This new analysis reuses the 74 faulty V4 held-out records and holds labels, model and thresholds fixed. It creates copies of the same rows, removing payment histogram fields (avg_latency_s and request_count), all downstream outcomes, or both. The masks are identical across rows and do not use scenario or injection metadata to choose individual inputs. They are offline artificial input removals, not a live missing-telemetry/stale-snapshot campaign. No test rows are added to training. The 26 nonfaulty rows are excluded deliberately, so this table addresses fault-label retention, not false-alarm performance under impairment.

| Condition | V2 exact | V2 micro-F1 | Rules exact | Rules micro-F1 |
|---|---:|---:|---:|---:|
| Unaltered faulty records | 73/74 (98.65%) | 0.9944 | 74/74 (100%) | 1.0000 |
| Payment histogram removed | 53/74 (71.62%) | 0.8679 | 58/74 (78.38%) | 0.9024 |
| Downstream outcomes removed | 13/74 (17.57%) | 0.3590 | 29/74 (39.19%) | 0.6260 |
| Both removals | 13/74 (17.57%) | 0.3590 | 13/74 (17.57%) | 0.3784 |

This is a paired within-record sensitivity study, not a new independent test. It shows strong dependence on downstream outcomes in this instrumented system. The observed degradation is the finding, not proof of robustness. A non-detection when evidence is missing does not mean normal service operation.

## Explanation case review
See EXPLANATION_CASE_REVIEW.md for the two previously executed examples. Core numbers and the classifier's decisions are supported in those cases; one availability characterization is too broad. Do not report a hallucination rate or systematic explanation superiority.

## Threats to validity and limitations
- Fixed three-service topology, two injectable fault locations, deliberately separable application fault modes, and distinct delay magnitudes; no resource-level or code-level diagnosis and no cross-system transfer evaluation.
- Repeated trials within scenarios are not independent production incidents. Small unseen cohort, one unseen pairing, limited severity samples. Some historical tests informed model development; do not describe all model comparisons as blind prospective evaluations.
- Expected scenario reachability influences collector telemetry masking; the absence patterns may reflect known experimental conditions. Report possible scenario-informed preprocessing/selection effects. The collector intentionally validates expected behavior before accepting a record.
- V4's two original impairment scenarios are normal-service cases with missing or stale telemetry (five each in the held-out run). Complete query status is protocol-specific, not a guarantee of complete or fresh observations. The offline masks address different conditions and do not establish robustness to actual delayed sampling.
- The models consume telemetry and outcomes, not explicit freshness/coverage scores. RF class probabilities are scores, not established calibrated posterior probabilities. Missing data can be imputed or treated as unavailable without abstention.
- A prior 30-second live demo observed deterministic Payment 503s but V2 did not detect the label. Sensitivity to counts/window duration is a hypothesis, not a proven mechanism; no fresh live test executed during finalization.
- Gemini prompt constraints do not verify every generated claim. The API and frontend were inspected rather than redeployed for this update.
- Restoration metadata is missing for older campaigns; source-service git revision is null in audited V4 records. Preserve model/ledger hashes; future public artifacts should retain exact source revision, versions and clean setup instructions.

## Suggested paper framing
Title: MicroserviceRCA: An Empirical Evaluation of Multi-Fault Diagnosis under Fault Severity Variation and Limited Observability.
Research questions: (1) performance on familiar controlled patterns, (2) weak-severity signals, (3) unseen pairings, and (4) baseline comparison and input-removal sensitivity. Treat Gemini as a qualitative prototype feature, not central proof of novelty. Report the negative results and rule comparator openly. Do not compare these exact-match results directly to other papers' top-k localization figures.

## Related-work anchors (2024–2026)
- Pham et al., BARO, FSE 2024, DOI 10.1145/3660805.
- Chen et al., Automatic Root Cause Analysis via Large Language Models for Cloud Incidents (RCACopilot), EuroSys 2024.
- Pham et al., RCAEval, WWW Companion 2025, DOI 10.1145/3701716.3715290.
- Fang et al., Rethinking the Evaluation of Microservice RCA with a Fault Propagation-Aware Benchmark, FSE 2026, conference page: https://conf.researchr.org/details/fse-2026/fse-2026-research-papers/171/Rethinking-the-Evaluation-of-Microservice-RCA-with-a-Fault-Propagation-Aware-Benchmar
These establish related benchmarks, explanation systems, and evaluation limitations; the present work is a restricted empirical contribution, not a claim to be the first to address these research problems.

## Final scope
Archive all datasets and models unchanged, the final script and output artifacts, the explanation case review, and this report. No new collector campaign, model version or architecture expansion is required for the narrower paper. Paper writing and submission are separate from this technical milestone.

## Verification of final deliverables
The evaluation completed and all 1,476 per-method/per-condition prediction rows reconcile with the summary counts. All four new unit tests passed. The full discovery suite reported 81 test entries: 80 passed and one import error in the existing Order downstream-header test module because the audit Python environment lacks `requests`. This is an environment limitation, not a verified full-suite pass. Run the full suite on the original Mac environment before publication.
