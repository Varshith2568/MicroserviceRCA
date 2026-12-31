# Research update — unseen fault pairings and insufficient evidence

## Fresh observations (38/38 valid; 798 actual HTTP requests)
Precommitted schedule: 18 primary paired cases, 12 controls, 8 blocked-downstream boundary cases. Two budgets (12 and 30 requests). Three fault pairs were held out of the matched training set: inventory latency + payment deterministic error, inventory intermittent error + payment latency, asymmetric intermittent errors on both services. These modes were already supported; this is **not** an evaluation of unknown fault classes. The latter two pairings appeared in historical V2 training; 33 rows were excluded for the matched 276-row fits. The V2 and full-rate fits use their original/full training data.

| Method | Primary (18) | Controls (12) | Boundary (8) | All (38) |
|---|---:|---:|---:|---:|
| Deployed V2 | 0 | 4 | 0 | 4 |
| Matched count RF | 9 | 8 | 0 | 17 |
| Matched rate RF | 18 | 9 | 4 | 31 |
| Matched rate tree | 18 | 9 | 4 | 31 |
| Full-training rate RF | 18 | 9 | 4 | 31 |
| Fixed rule baseline | 18 | 9 | 4 | 31 |

Numbers are exact detected-set matches, not abstention credit. Matched rate RF micro-F1: 0.9333 over all 38 trials; count RF: 0.6139. All four normal controls were correct for rate RF, tree and rules. Three weak stochastic controls yielded zero observed 5xx events and were missed. In four boundary cases the configured Payment latency was never exposed; none of the methods diagnosed the hidden fault. The performance difference is not attributable solely to the representation for V2, since the challenge also changes request budget and measurement method. The matched count/rate experiment controls training rows and thresholds; the simple rules and tree tie the rate forest, so no forest superiority claim is supported.

## Explicit abstention 
The new gate uses observed downstream attempts, responses, timeout evidence and available latency/error observations — not fault injection labels or configured health mode. It retains raw model scores, but marks unobservable labels insufficient_evidence. On the fresh challenge: 24/228 label decisions abstained, all Payment labels in the eight blocked trials; 204/228 decisions covered (89.47%); 30/38 trials fully decided. With the optional full-training rate model, 31/38 detected sets matched, but only 27/38 were correct and fully decided. Four abstentions corresponded to latent positive labels. Abstentions never count as detected faults or proof of health.

Archived V4 designated test (100 trials): unmasked V2 set exact match 99/100 both before and after gate; 53/600 labels abstained; 80/100 correct and fully decided. Removing the Payment latency histogram results in 134/600 abstentions, including 16 known positive labels; the 79/100 detection-set exact matches remain unchanged. With downstream outcomes entirely missing, all 600 decisions abstain. This is conservative coverage behavior, not a gain in classification accuracy.

## Validation and scope
Original suite: 85 tests passed. Additional gate and API suite: 11 tests. Frontend production build passed (bundle-size warning). Independent evidence verification and candidate replay passed. Live challenge used real local service processes and HTTP/metrics endpoint counters, not the whole Docker/Prometheus stack. Optional experimental model is an exact export of the frozen 309-row rate fit, not a post-test refit. V2 stays the default. No Gemini calls in the new campaign; the gate returns a deterministic explanation when evidence is insufficient. The gate does not guarantee detection of rare faults with no visible events, validate all stale telemetry, calibrate probabilities, or establish generalization to other service topologies. A publication must restrict its claims to the measured system and conditions. Further broad benchmarking remains optional future work, not required to finish these two requested improvements.
