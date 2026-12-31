# Data protection and reproducibility strategy

## Version control

The repository policy ignores all contents of `datasets/`, including raw, derived, backup, and future campaign CSV files. Do not force-add dataset files. Track source, configuration, schemas, scenario design, documentation, tests, and synthetic fixtures. Keep secrets, local environment files, logs, Python caches/environments, temporary Compose overrides, and generated analysis outputs out of Git.

The existing datasets must remain byte-for-byte unchanged. Their prior hashes are recorded in the Stage 1 review. The collector design must use a new campaign-specific output path, exclusive creation, and an explicit protected-path check.

## Data storage and backup

Keep raw campaign data in an approved access-controlled location separate from the source checkout. Use immutable campaign IDs and a separately located backup; a duplicate file in the same directory is not an independent backup. Derived datasets should be reproducible from raw data and versioned transformation code. Do not delete or rename historical files to simplify lineage.

## Provenance

For each campaign, record schema/scenario/collector versions, code revision when available, configuration hashes, environment versions, seeds, timestamps, run/trial IDs, collection parameters, and attempted/valid/invalid counts. Store a manifest with file hashes, sizes, row counts, schema version, and generation lineage. Avoid sensitive host details and secrets.

## Reproducibility and evaluation

Pin runtime dependencies before a campaign, record Prometheus and Instrumentator versions, and validate metric labels live. Record random seeds for scenario order, fault randomness, and traffic generation. Preserve invalid trials and exclusion reasons. Split evaluation by independent collection run, and use scenario holdouts only when evaluating generalization to unseen conditions.

## Git safety checks

Before staging, inspect `git status --short` and `git check-ignore` for every data path. Never use broad `git add -A` without reviewing the index. Before any commit, verify no dataset or secret appears in `git diff --cached --name-only`. No commit is made by Stage 1.
