# ADR 0014 — Data identity is hashed; dataset cards are verified at load

## Status

Accepted (Phase 1 of data version management; split versions follow separately).

## Context

Runs already pin config, code, structure and checkpoints by digest, and the
test benchmark is frozen and verified. The data layer only recorded names:
`manifest.data_versions` held strings like `v11_frames@company-v1-...`, and the
dataset card's `manifest_sha256` was checked only by a manual `make audit`.
Nothing stopped someone from editing files under an existing dataset version:
old runs kept the same version string while the bytes silently changed.

## Decision

- Every `DataSpec` gets a content hash, `data_spec_digest(spec)`, covering
  name, version, schema, splits, transform, stats and provenance.
- The run manifest records `data_digests: {role: digest}` next to
  `data_versions`, and the run directory keeps `data_spec.json` (the per-role
  DataSpec snapshots, merged across fit/evaluate).
- `EvalRecord` gains `data_digest` alongside `data_version`; the template's
  `eval.py` records the eval dataset digest in the eval run manifest too.
- `DataSpec.version` names the dataset version (`<name>@<config.version>`),
  matching the dataset card path; split membership identity lives in
  `DataSpec.splits` and therefore in `data_spec_digest` / `data_spec.json`.
- The template verifies the dataset card on every `build_dataset` call
  (`core/data/cards.py`): the card must exist, and when it declares a
  `manifest` + `manifest_sha256`, the file under `$DLEF_DATA_ROOT` must still
  hash to that value. Mismatch/missing → fail fast before training starts.
- `make audit` checks the current recipe through the same card checker and
  additionally scans historical runs: versions without a card warn; a card
  whose manifest hash no longer matches (or whose manifest vanished) is an
  error that names how many runs are affected.

## Consequences

- A data edit under an existing version name is caught immediately at load and
  reported for historical runs — no silent drift.
- Runs carry their own data identity (`data_digests`, `data_spec.json`,
  `EvalRecord.data_digest`); old manifests without the new fields still load.
- Generated/in-memory datasets (the template placeholder) need a card with
  empty manifest fields; they pass without `$DLEF_DATA_ROOT`.
- Still planned: first-class materialized split versions (`split_id` in config
  and manifest), a dataset-version creation tool, and hashing eval
  transform/metric sources into `benchmark_id`.
