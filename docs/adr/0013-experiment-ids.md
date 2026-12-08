# ADR 0013 — Experiments carry append-only numeric ids

## Status

Accepted.

## Context

Experiment names are long and descriptive (`v11-company-betaonly-endo-v6-casebin`).
The owner needs to refer to one quickly ("experiment 3") and an agent must be
able to resolve that without guessing or asking for the full name. Names alone
are also unstable handles: renaming an experiment breaks the directory path,
the config layout and the run grouping, so the number cannot live only inside
the name.

## Decision

- `input/experiments.yaml` is an append-only registry mapping a positive
  integer id to an experiment name, plus `status` (`active`/`archived`),
  `created` and an optional note.
- Ids are allocated as `max + 1`; they are never reused, never renumbered, and
  an archived experiment keeps its id.
- `make new-experiment` / `core/tools/experiments.py add` allocate the id.
- Config directories carry the id as a zero-padded prefix
  (`input/configs/experiments/0002-ablation-lr/`), so the file tree follows the
  same order as the registry. `configs.py list --check` rejects a missing or
  mismatched prefix; `configs.py rename --apply` migrates old directories.
- `core/tools/experiments.py resolve 3` (or `#3`, or a full name) prints the
  experiment name; agents use this when the owner says "experiment 3".
- `train.py` records the id as the `experiment_id` manifest tag; eval runs
  inherit the tag from their parent run (fallback: the registry), so a number
  keeps pointing at the same experiment even if the registry is later edited.
- Old runs without the tag are resolved through the registry by name.
- `make check` / `configs.py --check` fail when a config's experiment has no
  registry entry or is archived; ad-hoc `--set experiment=...` runs are allowed
  but warn.
- `experiments.py backfill` assigns ids to experiments that already have runs,
  ordered by first run time; `<experiment>-eval` groups are covered by their
  parent and skipped.

## Consequences

- The owner can say "3" and the agent resolves it deterministically; `runs.py
  --id 3`, `INDEX.md` and `run_info.py` all show `#3`.
- Renaming or merging experiments is discouraged; archive the old entry and
  start a new one with a new id, preserving history.
- The registry is a small committed file; it is a judgment record like
  candidates/claims, not a generated view.
- Existing projects adopt with one `backfill --apply`; no manifests are edited.
