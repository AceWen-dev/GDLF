# Datasets

Dataset **bytes** stay outside the repo under `$DLEF_DATA_ROOT`. This directory
holds the small, reviewable metadata that pins a training/validation dataset.

Suggested layout:

```text
input/datasets/
  <dataset>/
    <version>.yaml
```

Example card:

```yaml
name: <dataset-name>
version: <version>
manifest: curated/<dataset-name>/<version>/manifest.json
manifest_sha256: "<sha256 of manifest.json>"
status: active            # active | deprecated
rows: <N>
splits:
  train: <n>
  val: <n>
  test: <n>
sample_id: <sample-id-column>
group_by: <group-column>
label:
  field: <label-column>
  unit: <unit>
provenance:
  source: "<where the data came from>"
  created: "YYYY-MM-DD"
```

Rules:

- The card is metadata, not a copy of images or tensors.
- The full membership manifest stays on `$DLEF_DATA_ROOT`; record its path and
  SHA-256 here.
- `name` / `version` must match `data.name` / `data.version` in the run config.
- Split counts are a quick audit; they do not replace `core/tools/audit_data.py`.
- If the manifest changes, create a new dataset version/card; do not hand-edit
  an old card in place (only `datasets.py deprecate` changes `status`).
  `status` defaults to `active`. `build_dataset` verifies the card and manifest hash on every
  load (fail fast on mismatch); `make audit` rechecks the current recipe and
  historical runs, and runs record the DataSpec hash in `data_digests` plus a
  `data_spec.json` snapshot.
- Use `core/tools/datasets.py create` to hash a curated directory into
  `manifest.json` + card, `verify` to recheck every listed file, `diff` to
  compare versions, and `deprecate` to set `status: deprecated` (never delete).
- Split versions are separate from dataset cards: `core/tools/datasets.py split
  --name <name> --version <version> --split <split> --roles-json roles.json`
  writes `$DLEF_DATA_ROOT/splits/<name>/<version>/<split>/<split_id>.json` and
  prints the `split_id` for `data.split_version` in the config. Split manifests
  are immutable and verified on load and by `make audit`.
