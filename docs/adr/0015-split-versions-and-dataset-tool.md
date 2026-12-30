# ADR 0015 — Split versions are content-addressed; dataset versions get a tool

## Status

Accepted (Phase 2 of data version management).

## Context

ADR 0014 froze dataset bytes via cards and recorded `DataSpec` digests, but the
train/val/test split was still produced by code at load time from
`data.split` + seeds. Nothing in the frame pinned "which members are in this
split" as an immutable version: two runs could carry the same dataset version
and split label while a change in `splits.py` (or a seed change) silently moved
samples between train and val. Creating a dataset version also required hand
writing the manifest hash and card.

## Decision

- A split version is a materialized membership manifest under
  `$DLEF_DATA_ROOT/splits/<dataset>/<version>/<split>/<hex>.json`. Its id is
  `split_id = sha256(canonical(dataset, dataset_version, split, sorted role
  ids))`; the file stores the role lists, `split_id` and optional provenance.
  Writing is idempotent and refuses overlapping/duplicate/empty roles. Loading
  recomputes the id and rejects tampering.
- `DataConfig.split_version` (`"sha256:<64 hex>"`, empty allowed for built-in
  synthetic splitters) selects a materialized split. The builder calls
  `load_split_version(config)`, which checks dataset/version/split and the
  stored id before using its role memberships. `DataSpec.provenance.split_id`
  and `splits[role]` record the version so `data_digests`/`data_spec.json` pin
  it.
- Per-role membership ids for materialized splits hash only that role's ids
  (`membership_ids_from_roles`), so changing train/val keeps the test set's
  membership id (and `test_set_id` / test access accounting) stable.
- `make audit` verifies the configured split manifest, and scans historical
  runs' `data_spec.json`: a referenced split manifest that is missing or whose
  id no longer matches is an error naming how many runs are affected.
- `core/tools/datasets.py` (and `make datasets`) provides the lifecycle:
  `create` (hash a curated directory into a `manifest.json` + dataset card),
  `verify` (card → manifest hash → every listed file, missing/changed/unlisted),
  `list`, `diff` (fields + added/removed/changed files), `deprecate` (card
  `status: deprecated`; old runs stay valid, audit warns), and `split` (write a
  split version from a roles JSON file).

## Consequences

- A split is now named by content, not by a label plus code: changing a split
  means writing a new `split_id` and setting `data.split_version` explicitly;
  old runs keep pointing at their manifest.
- Dataset cards have `status: active | deprecated`; deprecation is metadata and
  never deletes versions or breaks historical runs.
- Dataset creation has one reproducible path; manifests list every file's
  bytes + sha256 and `verify` detects in-place edits, additions and deletions.
- Still planned (Phase 3): hash eval transform / metric source into
  `benchmark_id` so changing evaluator code cannot reuse an old benchmark id.
