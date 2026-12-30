# AGENTS.md — project rules

You are in a **DLEF project**. The framework is installed as the `dlef` package;
it is not part of this repository. Read this file before editing.

This project was copied from `templates/research-project/`. The placeholder is synthetic
1-D regression. Replace/extend the component packages; keep `task.py` as the
composition root.

The framework runbook lives in `docs/TUTORIAL.md` in the DLEF checkout; it is
not copied into the project. This file is the project contract.

Project memory lives in [`STATE.md`](STATE.md) (current snapshot) and
[`DECISIONS.md`](DECISIONS.md) (append-only decision log). Read both before
planning; update them before handing off.

---

## 0. Start here (agent quickstart)

**DLEF in one paragraph.** DLEF is a thin, domain-agnostic experiment OS. It
owns config resolution, run manifests, evaluation, sweeps, retention and
reports; training stacks live in adapters (`adapters/torch` is installed with
the core). A project has three layers: `input/` (declarative configs and frozen
benchmarks), `core/` (project code), `output/` (generated evidence). The core
is installed as the `dlef` package and is never copied into the project.

If `core/` and `input/` already exist next to this file, you are in the
**existing project** case: skip the init block and go to "Existing project".

**New project from the template.** Copy only the template contents, not the
DLEF repository. If the human has not named `<project-dir>`, ask once; do not
invent a path.

```bash
mkdir -p <project-dir>
git -C <DLEF-root> archive HEAD templates/research-project \
  | tar -x -C <project-dir> --strip-components=2
cd <project-dir>
git init
pip install -e <DLEF-root>   # dlef + adapters
pip install -e .             # project core
export DLEF_DATA_ROOT=<data-root>
```

Do **not** copy `<DLEF-root>/dlef`, `adapters`, `examples`, `docs`, the DLEF
root `tests`, `.git`, or any `output/runs|sweeps|test_access`.

**Existing project.** Do not re-initialize. Verify the wiring:

```bash
make test
python core/commands/train.py --config input/configs/base.yaml \
  --set epochs=1 --set experiment=smoke
```

Success means `output/runs/<project>/smoke/<run_id>/` contains
`manifest.json`, `config.resolved.json`, `metrics.jsonl`, `logs/train.log`
and `checkpoints/last.pt`.

**First response = plan, not code.** Follow the reading order in §0.2, then
state:

0. what `PROJECT.yaml` and `STATE.md` currently say, and which parts your
   plan will change;
1. the task and the comparison;
2. where the data lives (`$DLEF_DATA_ROOT`), sample ids, label units;
3. the train/val/test membership rules and the grouping that prevents leakage;
4. the frozen benchmark: test membership + label version + eval transform +
   metric protocol;
5. which files you will add/change, and which stay untouched;
6. the 1-2 step smoke test and its expected output.

Ask the human only for data/split/benchmark/metric semantics that cannot be
inferred from the repo. Do not ask "what is DLEF" — this file is the answer.
Do not write code until the plan is confirmed.

### 0.1 Project memory

- `PROJECT.yaml` is the stable project brief: question, unit, data contract,
  split policy, benchmark and primary metric. Fill it before real runs; if it
  changes, record a `DECISIONS.md` entry.
- `STATE.md` is the current snapshot: question, data, splits, benchmark,
  baseline, open questions, next actions. Read it before planning; update it at
  the end of every session. Replace stale values; do not turn it into a log.
- `DECISIONS.md` is append-only: one entry per hard-to-reverse or surprising
  choice. Never rewrite or delete an old entry; add a new one and mark the old
  one `superseded by D-000X`.
- If `STATE.md` and the RunStore disagree, the RunStore wins; fix STATE.
- Do not report a number that is not backed by an eval/run id.

### 0.2 Reading order

Read in this order; stop when the task is covered. Do not start editing before
steps 1–4.

1. `AGENTS.md` — this file: hard rules, placement, forbidden actions.
2. `STATE.md` — current snapshot: what exists, what is frozen, what is next.
3. `DECISIONS.md` — accepted/superseded decisions; do not re-litigate them.
4. `PROJECT.yaml` — stable brief: question, data contract, splits, benchmark,
   primary metric.
5. `README.md` — project overview and commands.
6. DLEF `docs/TUTORIAL.md` — framework runbook (not part of this project).
7. `core/README.md` and `core/data/README.md` — source layout and data rules.
8. `core/config.py` — typed schema and selectors.
9. `core/task.py` — composition root (model → loss → optimizer → scheduler →
   metrics).
10. `input/configs/base.yaml` — current configuration;
    `input/benchmarks/README.md` and the frozen manifest if the task touches
    test evaluation.
11. Only then open the component files the task actually changes:
    `core/data/...`, `core/models/...`, `core/losses/...`, `core/metrics/...`,
    `core/commands/...`, or `core/tools/...`.

As needed, not upfront:

- `input/configs/README.md` — variant/sweep layout;
- `core/tools/README.md` — maintenance utilities;
- `core/commands/train.py` / `eval.py` / `sweep.py` — entry wiring;
- `tests/` — the contract tests you must keep green.

If a referenced file is missing, report it; do not invent framework behavior.

---

## 1. Layout

```text
input/                    # layer 1: immutable inputs
  configs/
    base.yaml            # shared baseline / smoke
    experiments/<NNNN>-<experiment>/<variant>.yaml
    sweeps/<sweep>.yaml  # optional parameter space
  benchmarks/            # one frozen JSON per benchmark
  datasets/              # dataset cards: version, manifest path/hash, split counts
  README.md

core/                     # layer 2: project source
  config.py              # typed dataclass schema
  data/
    datasets/            # REPLACE: one file per dataset
    splits.py            # split strategies + content-addressed split versions
    transforms/          # one file per transform
    paths.py             # $DLEF_DATA_ROOT + external layout
    cards.py             # dataset card verification (manifest sha256)
    spec.py              # DataSpec + recipe digest
    loaders.py           # DataLoader assembly
    benchmark.py         # frozen test set + metric protocol -> benchmark id
    build.py             # data composition root: registry + make_loaders
  models/
    build.py             # name -> builder registry
    mlp.py
    linear.py
  losses/
    build.py
    mse.py
    huber.py
  optimizers/
    build.py
    adamw.py
    adam.py
    sgd.py
  schedulers/
    build.py
    cosine.py
    constant.py
  metrics/
    build.py
    mae.py
  task.py                # composition root only
  runtime.py             # policy/runner/sweep result helper
  source_digest.py       # implementation source hashes for benchmark_id
  tensorboard.py         # optional TensorBoard mirror callback
  commands/
    train.py             # thin entry: train + eval
    eval.py              # thin entry: separate eval run (val or sealed test)
    sweep.py             # subprocess grid/random sweep
  tools/                 # generic maintenance utilities
    benchmark.py         # freeze / verify a benchmark manifest
    datasets.py          # dataset + split versions: create/verify/list/diff/deprecate/split
    check.py             # initialization + phase gate
    audit_data.py        # data / split / leakage first pass
    configs.py           # list / validate experiment configs
    new_experiment.py    # create a variant from base.yaml
    new_benchmark.py     # freeze a named benchmark manifest
    status.py            # one-screen status / handoff
    runs.py              # experiment summary / run index (filters, --all, --json)
    run_info.py          # run card: config -> benchmark -> source files
    variants.py          # variant count: declared (configs) / observed (runs) + drift
    _bootstrap.py        # internal: find the core when running in-repo
    README.md
  README.md

tests/                   # project tests
  test_smoke.py
  test_components.py
  test_benchmark.py
  test_config_contract.py
  test_command_surface.py
  test_paths.py
  test_runs_tool.py
  test_project_memory.py
  test_check_tools.py
  test_new_tools.py
  test_variants_tool.py

scripts/                 # project-specific scripts, intentionally unstructured
  README.md

output/                   # layer 3: generated results (default output_root)
  runs/                   # logs/train.log + tensorboard/ per run
  sweeps/
  test_access/
  candidates/             # one JSON per shortlisted run set
  claims/                 # one JSON per reported claim
  reports/
  README.md

AGENTS.md                # project-local guide
PROJECT.yaml             # stable project brief (what we are doing)
STATE.md                 # current project snapshot (read + update)
DECISIONS.md             # append-only decision log
README.md
pyproject.toml
Makefile
```

If you rename `core`, update:

- `pyproject.toml` → `[tool.setuptools.packages.find] include`;
- imports in `core/commands/*.py`, `core/tools/*.py` and `tests/*.py`;
- source-path prefixes in `core/tools/run_info.py`;
- any project docs.

### 1.1 Placement matrix

| You are adding... | Put it here | Also update |
|---|---|---|
| dataset reader / acquisition library code | `core/data/` | `data/build.py` if selectable |
| dataset card (name/version/manifest hash/counts) | `input/datasets/<name>/<version>.yaml` | match `data.name` / `data.version`; `build_dataset` verifies the manifest hash on every load and `make audit` fails without it |
| weights card (warm-start/pretrained inputs) | `input/weights/<name>.yaml` | matches `model.init_checkpoint` path + sha256; `make audit` verifies bytes |
| project-specific automation (acquisition, cleaning, query, export) | `scripts/` | no fixed structure; promote reusable logic |
| transform | `core/data/transforms/<name>.py` | `data/build.py`, `DataConfig.validate` |
| split strategy | `core/data/splits.py` | `SPLITTERS`, `DataConfig.validate` |
| split version (materialized membership) | `$DLEF_DATA_ROOT/splits/<dataset>/<version>/<split>/<hex>.json` | `core/tools/datasets.py split --roles-json ...`; set `data.split_version` in config; `make audit` verifies |
| model | `core/models/<name>.py` | `models/build.py`, `ModelConfig.validate` |
| loss | `core/losses/<name>.py` | `losses/build.py`, `LossConfig.validate` |
| optimizer / scheduler | `core/optimizers/<name>.py`, `core/schedulers/<name>.py` | matching `build.py` + config |
| metric | `core/metrics/<name>.py` | `metrics/build.py` + `metrics` list; source hash enters `benchmark_id` — re-freeze benchmark after code changes |
| benchmark manifest | `input/benchmarks/` | create via `core/tools/benchmark.py`; pins test membership, protocol versions and evaluator source digests |
| experiment config | `input/configs/experiments/<NNNN>-<experiment>/<variant>.yaml` | `core/tools/configs.py list --check`; the experiment must be registered and the directory prefixed with its id |
| experiment registry | `input/experiments.yaml` | append-only ids; `core/tools/experiments.py add` / `backfill` |
| generic maintenance utility (provided by template) | `core/tools/` | keep generic; do not dump project scripts |
| test | `tests/test_*.py` | run `python -m unittest discover -s tests` |
| candidate | `output/candidates/` | `core/tools/candidates.py`, `CandidateStore`; **owner approval required** |
| claim | `output/claims/` | `ClaimStore`; **owner approval required** |
| reusable cross-project code | DLEF core or `adapters/` | not in `core/` |
| generated run output | `output/` | never edit by hand |
| generated overview | `output/INDEX.md` | `make index`; never hand-edit |
| disposable draft / probe / cache | `output/scratch/` | never cited by claims, candidates or INDEX |

**Rules:** no ad-hoc scripts in `core/commands/`; `scripts/` is intentionally
unstructured and project-specific (no video/data assumptions); `core/tools/` holds
only generic maintenance utilities. If a script grows reusable logic, move the
logic into `core/` (or core/adapters) and leave a thin CLI. No `utils.py`
at the project root.

### 1.2 Output provenance classes

A file's location under `output/` is decided by **where it comes from**, not by
what it is about. Every file has exactly one class:

| Class | Dirs | Who writes | Editable? | Lifecycle |
|---|---|---|---|---|
| Recorded | `runs/`, `sweeps/`, `test_access/` | DLEF only | never | immutable; `dlef gc` |
| Judged | `candidates/`, `claims/` | the **owner**, via the tools | via `candidates.py` / `ClaimStore` only | status lifecycle |
| Rendered | `INDEX.md`, `reports/` | `make index` / `make report` | never by hand | delete freely, regenerate |
| Scratch | `scratch/` | anyone | freely | may vanish any time |

- The front door is `output/INDEX.md` (`make index`): funnel, experiments,
  recent runs, shortlist, claims, approvers. Never hand-maintain an overview;
  a stale hand-written index lies.
- Anything not derivable from runs + candidates + claims is scratch: probes,
  exported JSONs, copied stdout, ad-hoc plots. Claims, candidates and INDEX must
  never reference scratch.
- Files a future run will read are **data**, not output: put them under
  `$DLEF_DATA_ROOT` with a dataset card.
- Do not copy eval numbers or stdout into `reports/`; evidence lives in eval
  records, and reports are regenerated from them.

---

## 2. Install / run

```bash
pip install -e /path/to/DLEF   # core
pip install -e .               # project deps (torch, PyYAML)

python -m unittest discover -s tests -v
python core/commands/train.py --config input/configs/base.yaml
python core/commands/train.py --config input/configs/base.yaml \
  --tag baseline --tag reported   # tags protect runs from gc
python core/commands/eval.py \
  --checkpoint output/runs/<project>/<experiment>/<run_id>/checkpoints/last.pt
python core/tools/runs.py                    # experiment summary
python core/tools/runs.py --experiment <name>
python core/tools/run_info.py --run <run_id>
python core/tools/digests.py --find <sha256-prefix>   # which run/weights/evals
python core/tools/configs.py list
python core/tools/datasets.py list         # dataset version cards
python core/tools/datasets.py verify --name <name> --version <version>
python core/tools/datasets.py split --name <name> --version <version> \
  --split <split> --roles-json roles.json  # prints split_id for data.split_version
python core/tools/variants.py configs      # declared variants per model.name
python core/tools/variants.py runs         # observed structures + drift
python core/commands/sweep.py --config input/configs/base.yaml
tensorboard --logdir output/runs --port 6006
make audit                                  # cards + data / split / leakage
make check                                  # initialization + config gate
```

Or:

```bash
make train
make eval CHECKPOINT=output/runs/.../checkpoints/last.pt
make inspect RUN=<run_id>
make runs
make runs-all
make configs
make experiments
make new-experiment NAME=<variant> EXPERIMENT=<group>
make new-benchmark NAME=<benchmark>
make sweep
make audit
make check
make status
make handoff
make test
make report
make gc-dry
make doctor
```

---

## 3. What to replace / extend

Replace or extend these component packages:

1. `core/data/`
   - One dataset per file in `data/datasets/`; register it in `data/build.py`.
   - One transform per file in `data/transforms/`; register it in `data/build.py`.
   - `data/splits.py` materializes membership (`role -> indices`); loaders never
     call `random_split`. Real splits are written as content-addressed manifests
     (`write_split_version` / `core/tools/datasets.py split`) and selected by
     `data.split_version`; `load_split_version` verifies the split id and
     dataset/version/split match. Materialized split membership ids hash only
     the role's own ids so changing train/val keeps `test_set_id` stable.
   - `data/cards.py` verifies the dataset card + manifest hash; `build_dataset`
     calls `verify_dataset_card` before constructing anything.
   - Each dataset builder returns a `DataBundle(dataset=..., spec=DataSpec(...))`.
   - `DataSpec` carries name, version, schema, splits, transform and provenance.
   - Dataset bytes live outside the repo under `$DLEF_DATA_ROOT`; resolve them
     through `data/paths.py` (`curated_dir(name, version)`). `data.version` is
     the dataset content version; never commit images/tables or absolute paths.
   - `data.seed` controls dataset content; the top-level `seed` controls the run.
     Do not use the run seed for the test membership.
   - `data/benchmark.py` freezes `test membership + labels + eval transform +
     metric protocol + transform/metric source digests` into a benchmark id;
     the config pins benchmark versions, `core/source_digest.py` pins the
     implementation files (and project-local imports) so code edits without a
     version bump still change the id.
   - Batch is a `Mapping[str, Any]`; collate/batching belongs in `data/loaders.py`.
   - Data is an ablation axis: `data.name`, `data.version`, `data.split`,
     `data.split_version`, `data.train_transform`, `data.eval_transform` are
     config-selected.

2. `core/models/`
   - One file per architecture.
   - `models/build.py` maps `model.name` → builder.
   - Each builder returns `TorchModel(module, forward_fn, device=...)`.
   - The model does no I/O, does not read config, does not move devices, does
     not compute loss.
   - **A topology change is a new `model.name` and a new file, never a new
     boolean flag.** Adding a head, a branch, a bypass or a different fusion
     changes which modules exist; give it a name. N booleans describe 2**N
     structures but only N names, and the run record cannot tell them apart.
     See `docs/adr/0005-model-variants-over-flags.md`.
   - A size knob (`width`, `depth`, `hidden`) may stay in one variant, but a new
     field's default must reproduce the old behavior. Changing structure must
     never be the default value of a new field.
   - Declare the fields that make two runs *different models* in
     `ModelConfig.structural_signature()`, and keep size knobs, calibration
     constants and checkpoint paths out of it.
   - Split shared layers into a plain module (e.g. `_trunk.py`); each variant
     file should contain only what differs.
   - Freezing belongs to the optimizer / `TorchTrainingPolicy`, not to the
     model. Do not control the same thing from two config fields.
   - `StructureCallback` writes `<run_dir>/model_structure.json` on every run;
     `core/tools/variants.py runs` reads it to count structures and detect
     in-place edits. Use its digests to prove a refactor did not change the
     network:
     `assert structure_fingerprint(old)["digest"] == structure_fingerprint(new)["digest"]`.

3. `core/losses/`
   - One file per loss; `losses/build.py` maps `loss.name` → builder.
   - Return `TorchLoss` producing `LossOutput(total=..., terms={...})`.
   - Name every term; make reduction explicit.

4. `core/optimizers/` and `core/schedulers/`
   - One file per implementation; `build.py` maps config names to builders.
   - Defaults (AdamW + cosine) already work; replace only when needed.

5. `core/metrics/`
   - One file per metric; `metrics/build.py` maps names → builders.
   - Return `Metric` objects (`TorchMetric` is the convenience adapter).
   - Add a golden test for each metric.

Keep `core/task.py` as the **task composition root**. It only calls
`build_model`, `build_loss`, `build_optimizer`, `build_scheduler`,
`build_metrics`; it should not contain implementations or data loading.
`core/data/build.py` is the **data composition root**; `core/commands/` wires
the data loaders and the task into one run. Both are config-selected and part of
the ablation surface.

Put reusable, cross-project torch code in the DLEF repo's `adapters/torch/`,
not in `core/`; put project-specific research code in `core/`.

---

## 3.1 Changing data / model / loss mid-experiment

A running job cannot swap data, architecture or loss. **Start a new run; never
edit a completed run.**

The template is config-driven:

- `data.name` selects the dataset builder in `core/data/build.py`;
- `data.version` selects the curated dataset version under `$DLEF_DATA_ROOT`;
- `data.split` selects the splitter in `core/data/splits.py`;
- `data.train_transform` / `data.eval_transform` select transforms in
  `core/data/transforms/`;
- `model.name` selects the builder in `core/models/build.py`;
- `loss.name` selects the builder in `core/losses/build.py`;
- `optim.name` / `scheduler.name` / `metrics[]` select from their registries;
- `core/task.py` stays unchanged.

Data rule: **new data or a new split is a new run.** The loader records the
dataset version (`data_versions`), the split id (`data_spec.json`
provenance), and the `DataSpec` content hash (`data_digests`) in the run
manifest; never re-split at runtime and never overwrite a previous split or
dataset version. Old runs stay valid.

Benchmark rule: **the test set + eval transform + metric protocol + evaluator
source hashes are frozen together.** If any of them changes, create a new
benchmark manifest/version; never edit an old one in place. `make check` and
`make audit` compare the frozen manifest's `transform_digest` /
`metric_digests` with current source, and `eval.py` rejects the old manifest;
re-freeze with `core/tools/benchmark.py create` (a new benchmark file). Results
are comparable only within the same `benchmark_id`; `dlef compare` / `report`
warn across benchmarks.

To add a variant:

1. add `data/datasets/<name>.py` (or `models/<name>.py`, `losses/<name>.py`,
   etc.) with its builder;
2. register it in the matching registry (`data/build.py`, `models/build.py`, ...);
3. allow the name in the matching `Config` validation in `config.py`;
4. add a shape/golden test;
5. commit the code.

One-off variant:

```bash
python core/commands/train.py --config input/configs/base.yaml \
  --set data.name=regression \
  --set data.version=synthetic \
  --set data.split=holdout \
  --set model.name=linear \
  --set loss.name=huber \
  --set experiment=data-linear-loss-huber
```

For evaluation, just point at the checkpoint:

```bash
python core/commands/eval.py --checkpoint output/runs/.../checkpoints/last.pt
```

`eval.py` reads the training run's `config.resolved.json` via the checkpoint
manifest, so architecture/loss match automatically and the eval run stays
grouped under the training experiment (`...-eval`). `--config` is only a
fallback when the original run directory is unavailable. Do not hand-sync
model/loss flags unless you are deliberately evaluating a different setup.

For a comparison, sweep data/model/loss/seed. `core/commands/sweep.py` already has a
`set_dotted` helper; replace the params with:

```python
params={
    "data.name": Choice(("regression",)),
    "data.split": Choice(("holdout",)),
    "model.name": Choice(("mlp", "linear")),
    "loss.name": Choice(("mse", "huber")),
    "seed": Choice((1, 2, 3)),
},
```

Each trial is a new run with its own config/manifest. Old runs remain valid and
comparable. Commit code before official runs; a dirty worktree is exploratory
only. Report the comparison through `dlef compare` / `dlef report`.

---

## 4. Config rules

- `core/config.py` is the schema; `input/configs/*.yaml` are values.
- Training loop knobs (`seed`, `epochs`, `max_steps`, `log_every`,
  `checkpoint_every`, `selection`, `early_stopping`) are top-level; loader knobs
  (`batch_size`, `n_train`, ...) are under `data`.
- `selection` chooses the best validation checkpoint (`monitor`, `mode`,
  `smooth_window`, and `checkpoint: best_raw|best_ema|final_ema|last`). It works
  even when early stopping is disabled.
- Early stopping monitors a validation metric (`monitor`), with `mode=min|max`,
  `patience`, `min_delta` and `min_epochs`. It is a stopping policy, not the
  checkpoint selection policy.
- **Every behavior-affecting choice is a typed config field.** Data
  name/version/seed/split/transforms, model, loss, optimizer, scheduler,
  metrics, benchmark and training policy all live in the config. No hidden
  module-level constants or `if name == ...` switches.
- **Dataset versions are immutable.** A dataset version is pinned by its card
  in `input/datasets/<name>/<version>.yaml`; when the card declares a manifest
  hash, `build_dataset` verifies the bytes on every load and fails fast on a
  mismatch (`make audit` rechecks the current recipe and historical runs).
  Never overwrite files under an existing version or reuse a version name —
  fix the data under a new version and a new card. Runs record both the version
  label (`data_versions`) and the `DataSpec` content hash (`data_digests` +
  `data_spec.json`).
- **Split versions are immutable too.** `data.split_version` selects a
  content-addressed split manifest; changing split membership means writing a
  new split version (`datasets.py split`) and a new config/run, not editing an
  existing manifest or split code under the same version.
- Builders receive config objects; `task.py`, `data/build.py` and `core/commands/`
  only wire. They do not read environment-specific overrides.
- Use nested dataclasses (`data`, `model`, `optim`, ...) for real projects.
- Unknown keys are errors by design.
- Add validation in `validate()` (ranges, mutual exclusion).
- One config file per **experiment variant**, not per run or seed:
  `input/configs/experiments/<NNNN>-<experiment>/<variant>.yaml`.
- A seed is a run dimension; two seeds reuse the same config. A sweep describes
  a parameter space; generated trial configs stay under
  `output/sweeps/<sweep_id>/configs/`, not in the repo.
- Do not edit `base.yaml` for every experiment; copy/create a variant.
- Discover configs with `python core/tools/configs.py list`; map runs to configs
  with `python core/tools/runs.py`.
- `output_root` (default `output`) is a **workspace path**, not an experiment
  variable: it controls where runs/sweeps are written. Relative values
  resolve against the project root. It does not change what is compared. Tools
  default to `DLEF_OUTPUT_ROOT` or `output`; pass `--runs` / `OUTPUT=` when the
  root differs.
- `tensorboard` (`enabled`, `subdir`, `flush_secs`) is an optional **mirror**:
  events go under `<run_dir>/<subdir>/`. RunStore, `metrics.jsonl` and
  `logs/train.log` remain the source of truth; never make TensorBoard the only
  record.
- Dataset bytes live under `$DLEF_DATA_ROOT`; config selects logical names and
  versions, not absolute data paths.
- Secrets go through environment variables; never config or logs.
- For a debug run, create a separate debug config (tiny data, 1–2 steps); do not
  add `if debug` branches in model/task code.
- A run is inspected from its run directory: `manifest.json` +
  `config.resolved.json` + eval records. `core/tools/run_info.py --run <id>` prints
  the config-to-source map. The manifest records the original config source and
  code version, so a name cannot silently drift to different source.

---

## 5. Experiment workflow

Use the IDs consistently:

```text
project      research line / repo
experiment   one question or comparison group; carries a registry id (#3)
run          one resolved config × one seed
eval         one checkpoint × one eval spec × one split
candidate    one shortlisted run set worth studying
claim        one reported number/table/figure
```

### 5.1 Experiment numbers

Every experiment carries a positive numeric id in `input/experiments.yaml`
(append-only). The owner says "experiment 3"; resolve it, never guess:

```bash
python core/tools/experiments.py resolve 3     # -> full experiment name
python core/tools/runs.py --id 3               # that experiment's runs
python core/tools/experiments.py               # list #id | name | status | runs
```

Rules:

- `make new-experiment` allocates the next id and writes the config under
  `input/configs/experiments/<NNNN>-<experiment>/`; `configs.py rename --apply`
  migrates unprefixed directories. Ids are `max + 1`: **never reused, never
  renumbered**; archiving changes `status`, it does not delete the entry.
- `train.py` records the id as the `experiment_id` manifest tag; eval runs
  inherit it from their parent. Old runs resolve through the registry by name.
- `make check` / `configs.py --check` fail when a config's experiment is not
  registered (or is archived), and `--check` also rejects a config directory
  whose `NNNN-` prefix is missing or does not match the registry id. Ad-hoc
  `--set experiment=...` runs are allowed but warn.
- `experiments.py backfill --apply` assigns ids to experiments that already
  have runs (ordered by first run); `<experiment>-eval` groups are covered by
  their parent and skipped.
- Never edit an id in place. Renaming/merging experiments is an archive + a new
  entry, so old run ids keep their meaning.

Recommended order:

0. Run `make status`; read `PROJECT.yaml`, `STATE.md` and `DECISIONS.md`; if
   STATE is stale, fix it first. Pick the top item from the `STATE.md` §4.1
   backlog; one active experiment at a time. `make check` must pass before a
   real baseline.
1. Write the baseline config (`make new-experiment NAME=<variant>`).
2. Replace `data/` + model/loss/metrics.
3. Run the smoke test.
4. Run baseline; inspect `manifest.json` + `config.resolved.json` + checkpoint.
   Tag it at launch (`--tag baseline`) if it must survive cleanup.
5. Evaluate on val; keep test for the final claim.
6. Use `core/tools/runs.py` for the experiment-level index; do not scan
   `output/runs` by hand. `--experiment <name>` drills into one experiment.
7. For variants, use sweep; do not write nested loops.
8. For a 3-seed result, add `seed` to the sweep params:
   ```python
   params={"optim.lr": Choice((...)), "seed": Choice((1, 2, 3))}
   # core/commands/sweep.py maps every param with set_dotted; one seed = one run.
   ```
9. Create a claim for each reported number.
10. Run `dlef gc` dry-run; tag runs that must survive (`reported`, `baseline`)
    at launch, not after deletion.
11. Archive manifest/config/report/key checkpoints.
12. Update `STATE.md` with the run/eval ids and metrics; append a
    `DECISIONS.md` entry if the choice is hard to reverse; run `make handoff`.

Phase gates (enforced by `make check`):

- `setup` / `data`: brief, config, data root and benchmark metadata are valid.
- `baseline`: at least one completed run tagged `baseline`.
- `ablation`: at least one completed non-baseline, non-debug run.
- `benchmark`: frozen manifest exists and `STATE.md` names its id.
- `report`: at least one claim and `output/reports/report.md`.

Do not advance `STATE.md.phase` before the gate is met.

Rules:

- One active experiment at a time. Do not start the next backlog item until the
  current one has a run, an eval (if applicable), and a `STATE.md` entry.
- Use `make new-experiment` and `make new-benchmark`; do not hand-write their
  paths/names.
- One seed per run. Never loop seeds inside a run.
- Never tune on test.
- Failed runs are still recorded; do not delete them manually.
- Use `LocalSweep` only for lightweight in-process tasks; use `SubprocessSweep`
  for real GPU work.
- One trial = one run; one config file per trial is generated by `sweep.py`.

---

## 6. Training / policy rules

- Call `dlef.seed.seed_everything(config.seed)` in any new entry point before
  building data/models. `Runner.fit` re-seeds before training, but it cannot
  make already-created model parameters deterministic.
- `Task.train_step` returns `StepOutput(loss=...)`; it does **not** call
  `backward`, `optimizer.step`, or `zero_grad`.
- AMP / accumulation / clipping / DDP are configured via
  `TorchTrainingPolicy` in `runtime.py` / `train.py`.
- `custom_train_step` is only for genuine escapes (GAN, multi-optimizer,
  custom backward). Document why.
- Checkpoints are written by `Runner` + `TorchCheckpointCodec`; do not hand-write
  `.pt` files. Every save also updates `checkpoints/digests.json`
  (name → sha256); do not edit or delete it.
- Provenance records are automatic — never bypass them: `manifest.env` carries
  torch/cuda/cudnn/gpu (via `build_runner` → `policy.env_extra()`) and the
  `git_dirty` fingerprint of uncommitted changes; `model_structure.json`
  records the network that actually ran. Commit before official runs so the
  dirty fingerprint stays quiet.
- Resume must restore model, optimizer, scheduler, scaler, RNG, epoch/step,
  policy state. Loading only model weights is not a resume.
- DDP training: `torchrun --nproc_per_node=N core/commands/train.py ...`; rank 0 writes
  the run. Multi-rank eval/resume is not built into this template.

### 6.1 TensorBoard contract

TensorBoard is the **human-readable view** of a run. RunStore remains the
source of truth. A completed run should be understandable from TensorBoard
without opening `metrics.jsonl` or JSON files.

**Framework-owned tags (do not rename; extend only):**

```text
train/loss
train/loss/<loss_term>
train/lr
train/grad_norm
train/step_time_ms
train/samples_per_s
train/step/<task_metric>
train/meta/<task_scalar>
train/epoch/<epoch_stat>

val/<metric>
val/ema/<metric>

select/<selection_key>
run/config
run/manifest
hparams/*
```

The eval entry point writes its own eval run:

```text
eval/<split>/<metric>
eval/test_access
eval/eval_id
eval/split
eval/benchmark_id
eval/test_set_id
eval/checkpoint_digest
eval/record
```

**Project-owned additions:**

The project must add the domain-specific signals that matter for its own
research question. At minimum, define and log:

- the primary validation metric and its comparison groups;
- per-benchmark or per-cohort test metrics (in eval runs, never train runs);
- the chosen checkpoint and selection score;
- any domain-specific bins, groups or error slices;
- optional prediction/error previews and input/augmentation samples;
- system/resource scalars available in the project.

Use stable hierarchical names:

```text
val/<metric>
eval/<split>/<metric>
project/<domain_group>/<name>
system/<resource>/<name>
```

Do not rename framework tags. Do not put task-specific logic in
`dlef/`; put it in a project callback, `core/tensorboard.py` extension, or
`core/visuals/`.

**Frequency:**

- every step: loss, loss terms, LR, gradient norm, step time, throughput;
- every N steps: histograms, images, prediction/error samples;
- every epoch: validation metrics, best/early-stop/selection state;
- each eval run: test metrics, benchmark/test-access/checkpoint metadata;
- once per run: config, manifest, HParams, dataset/model summary.

Do not log full tensors, full datasets or every image every step. Sample them.

**Definition of done for visualization:**

After one training run, a human can see status, config, loss, LR, gradient
health, validation primary metric, best epoch, selected checkpoint, early-stop
state and throughput. After test eval, they can see benchmark metrics, benchmark
id, test access and checkpoint digest. If any of these requires opening a JSON
file, the project's TensorBoard integration is incomplete.

TensorBoard is a mirror, not a new record source. Never edit event files by
hand, never make TensorBoard the only record, and never tune on test metrics.

---

## 7. Eval / claim rules

- Train/val evaluation is for model selection.
- Final test evaluation is a separate run. It must use a frozen benchmark:
  ```bash
  python core/commands/eval.py \
    --checkpoint ... \
    --split test \
    --benchmark input/benchmarks/synthetic-test-v1.json
  ```
  `eval.py` verifies the current test membership/metric protocol against the
  manifest and refuses to run on a mismatch. `--config` is only a fallback when
  the original run directory is gone.
- Eval runs record `parent_run_id` = the training run (read from the manifest
  embedded in the checkpoint), so `run_info` walks back and `dlef gc` keeps the
  training run alive with its eval record.
- Eval saves per-batch predictions by default into
  `predictions/<eval_id>.jsonl`; `EvalRecord.predictions` keeps the relative
  path. Pass `--no-save-predictions` only for throwaway checks. Never re-export
  numbers by hand — the predictions file is the product.
- "Which weights produced this number" is a lookup, not a script:
  ```bash
  python core/tools/digests.py --find <checkpoint-digest-prefix>
  python core/tools/digests.py --run <run_id>
  ```
- Test access is counted under `output/test_access/` by `test_set_id`; report
  shows `WARN` when the same test set is accessed more than once.
- A `Claim` must reference at least one eval id, should pin the benchmark
  id it belongs to, and **requires the owner's approval** in `approved_by`:
  ```python
  from dlef.claim import Claim, ClaimStore
  ClaimStore("output/claims").add(
      Claim(
          claim_id="main-result",
          text="...",
          eval_ids=("eval-id",),
          metric="mae",
          benchmark_id="sha256:...",
          approved_by="<owner, date: approval quote>",
      )
  )
  ```
  `ClaimStore.add` refuses a claim without `approved_by`. Agents propose the
  claim and wait; the owner's yes goes into the record.
- Generate the report, do not hand-copy numbers:
  ```bash
  make report   # also regenerates output/INDEX.md
  # or: python -m dlef.cli report --runs output/runs --claims output/claims \
  #     --candidates output/candidates --out output/reports/report.md
  ```

### 7.1 Candidate / shortlist rules

A `Candidate` is the triage layer between runs and claims. It points at one or
more runs and records **why** they are worth studying and **what to do next**.
It is not a claim: claims require eval ids and report numbers; candidates are
evaluated on val and may never reach test.

Use it whenever a batch or sweep produces more runs than you can hold in your
head:

```bash
python core/tools/candidates.py add \
  --id <candidate-id> \
  --title "<one line>" \
  --run <run1> --run <run2> \
  --metric <val-metric> \
  --reason "<why this is worth keeping>" \
  --next "<what to inspect next>" \
  --approved-by "<owner, date: approval quote>"

python core/tools/candidates.py            # active shortlist
python core/tools/candidates.py show <id>  # runs + claims + approver
python core/tools/candidates.py reject <id> --reason "<why not>" \
  --approved-by "<owner, date: approval quote>"
python core/tools/candidates.py promote <id> --claim <claim-id> \
  --approved-by "<owner, date: approval quote>"
```

Rules:

- **Owner approval is mandatory.** `add` / `promote` / `reject` / `archive`
  refuse to run without `--approved-by`, and claims refuse to be created
  without `approved_by`. An agent may *propose* — prepare the exact command and
  the expected record — but it must ask the owner first and quote the owner's
  answer. **Never write `--approved-by` from your own judgment.** The report
  and INDEX render the approver; unapproved records are flagged and locked.
- Shortlist after reading results; never auto-create candidates from a metric
  ranking. A candidate is a judgment, not a leaderboard position.
- `run_ids` is a snapshot: one configuration across seeds. Do not silently add
  runs to an existing candidate; create a new one.
- Evaluate candidates on val. Spend test eval only after a candidate is chosen.
  Promotions should be rare; repeated test access is reported as `WARN`.
- Promotion order is fixed: owner approval → test eval → `Claim` (with
  `approved_by`) → `promote` with the claim ids. `promote` refuses claim ids
  that do not exist.
- Every `candidate` and `rejected` record needs a real `reason`. "good" is not
  a reason.
- Keep rejected candidates: their reason is the memory of a dead end.
- `candidate` and `promoted` runs are protected by `dlef gc`; `rejected` and
  `archived` are not.
- Never edit run directories or claims from the candidate store; candidates only
  point at them.
- `make report` renders the shortlist above the claims; `make index`
  regenerates the front door.

---

## 8. Cleanup rules

```bash
make gc-dry
# inspect the plan; then:
python -m dlef.cli gc \
  --runs output/runs --sweeps output/sweeps --candidates output/candidates \
  --keep-last 3 --keep-best 1 --metric-key <your-metric> \
  --keep-tag reported --keep-tag baseline \
  --sweep-ttl-days 30 --apply
```

- Default is dry-run; `--apply` is explicit.
- Never `rm -rf output/runs/...` manually.
- Tag at launch (`train.py ... --tag baseline`); `--keep-tag` reads manifest
  tags and protects those runs.
- Keep `reported`/`baseline` runs; the plan protects parent lineage,
  sweep-referenced runs and active candidates.
- Reject/archive a candidate to release its runs to normal retention; do not
  bypass `gc`.
- Checkpoints, eval records and predictions live inside the run directory;
  there is no second artifact copy to clean up.

---

## 9. Testing

Every project should have:

- `tests/test_smoke.py`: 1–2 steps on tiny data, asserts a manifest/checkpoint;
- a shape/contract test for data/model/loss;
- `tests/test_benchmark.py`: test membership stable across train changes;
  benchmark id changes with membership/metric protocol;
- `tests/test_config_contract.py`: every config selector resolves to a builder;
- `tests/test_command_surface.py`: `core/commands/` stays train/eval/sweep only;
- a golden test for each metric;
- a checkpoint round-trip test if you touch checkpoints.

Run:

```bash
python -m unittest discover -s tests -v
```

If the change touches the framework itself, stop: make the core change in the
DLEF repo (with tests), release/upgrade the core, then update this project.
Do not edit the installed `dlef` package in place.

---

## 10. Forbidden

- Do not create, promote, reject, archive or remove candidates or claims
  without the owner's explicit approval recorded in `approved_by` /
  `--approved-by`. Propose, wait, then quote the approval. Never approve
  your own.
- Do not hand-edit `output/INDEX.md` or `output/reports/`; they are generated
  (`make index` / `make report`).
- Do not park evidence outside the chain: no eval-number JSON exports or copied
  stdout in `reports/`; numbers come from eval records and claims.
- Do not put anything a claim/candidate/INDEX cites into `scratch/`.
- Do not reuse, renumber or delete an entry in `input/experiments.yaml`; archive
  with `status: archived` and start a new id. Do not invent an experiment id
  in a manifest tag — the registry allocates it.
- Do not copy `dlef` core code into this project.
- Do not call `loss.backward()` / `optimizer.step()` inside a Task.
- Do not write to `output/runs/...` by hand.
- Do not edit completed manifests/metrics/eval records.
- Do not delete runs/sweeps manually.
- Do not create one experiment per smoke test; use a `debug`/`smoke`
  experiment or `--tag debug`.
- Do not tune on test; do not report a single lucky seed.
- Do not edit a frozen benchmark manifest; create a new benchmark version.
- Do not run `--split test` without `--benchmark`.
- Do not compare numbers from different `benchmark_id`s as if they were one result.
- Do not make TensorBoard / W&B / MLflow the only record.
- Do not put secrets in config/logs.
- Do not commit dataset bytes or absolute data paths.
- Do not overwrite data under an existing dataset version or bypass its card;
  create a new version + card instead. Do not edit `data_spec.json` /
  `data_digests` in a completed run.
- Do not edit a split manifest in place or point old configs at a new
  `split_version`; write a new split version and create a new run/config.
- Do not add ad-hoc scripts to `core/commands/`; `core/commands/` is only train/eval/sweep.
- Project-specific automation goes under `scripts/` (intentionally unstructured).
  `core/tools/` is only for the template's generic maintenance utilities.
  Promote reusable logic to `core/` or core/adapters.
- Do not add project-specific code to the installed core.
- Do not rewrite or delete an entry in `DECISIONS.md`; supersede it with a new
  entry and link the old id.
- Do not leave `STATE.md` stale after a run; a task is not done until it is
  updated.
- Do not put secrets or absolute data paths in `STATE.md` / `DECISIONS.md`.

---

## 11. Definition of done

1. Config validates; unknown keys fail; the experiment is registered in
   `input/experiments.yaml` and the config sits under
   `input/configs/experiments/<NNNN>-<experiment>/`.
2. `DataSpec` exists; train/val/test membership materialized; one batch validated.
3. Model/loss/metrics implement the contracts; loss terms named.
4. `make audit` reviewed: sample ids, labels, split sizes, group overlap.
5. Smoke test + benchmark identity test + `make check` pass.
6. Train produces manifest + resolved config + metrics + checkpoint.
7. Test eval uses a frozen benchmark and produces an eval record bound to the
   checkpoint digest + benchmark id.
8. Sweep (if used) produces one run per trial and a sweep record.
9. Claim (if reported) resolves to eval → checkpoint → run and names its
   benchmark.
10. `gc` dry-run shows only intended deletions.
11. No project-specific changes in the installed core.
12. `STATE.md` is current; `DECISIONS.md` has an entry for every
    hard-to-reverse choice.
13. No secrets or absolute data paths in project memory.

---

## 12. Quick recipes

**New experiment** → `make new-experiment NAME=<variant> EXPERIMENT=<group>`;
then add a row to `STATE.md` §4.1 backlog / §4.2 completed. **New benchmark** →
`make new-benchmark NAME=<name>`; update `PROJECT.yaml` and the training config,
then run `make check`. **New decision** → append `D-00X` to `DECISIONS.md` with
context, decision, alternatives, consequences and evidence
(config/run/eval/benchmark ids); never edit an old entry. **New run** → update
`STATE.md` with the run/eval ids and metrics; do not turn STATE into a log.

**New dataset** → add `data/datasets/<name>.py` returning
`DataBundle(dataset=..., spec=DataSpec(...))`; register it in `data/build.py`;
allow the name in `DataConfig`; validate one batch; add a smoke test. Resolve
bytes with `data/paths.py` (`$DLEF_DATA_ROOT`), never with a path in config.
Update `input/configs/*.yaml`.

**New transform** → add `data/transforms/<name>.py` returning a named
`Transform`; register it in `data/build.py`; allow the name in `DataConfig`;
keep train and eval transforms separate; add a test.

**New split strategy** → add a function in `data/splits.py` returning
`role -> list[int]`; register it in `SPLITTERS`; allow the name in
`DataConfig.split`; record the membership digest in `DataSpec.splits`; add a
test that the same split name + seed yields the same membership.

**New benchmark** → change the test membership, label version, eval transform
or metric protocol, then create a new manifest:
```bash
python core/tools/benchmark.py create \
  --config input/configs/base.yaml \
  --out input/benchmarks/my-benchmark-v2.json
```
Never edit the old manifest. Test eval must pass `--benchmark`; `compare` /
`report` show the benchmark id.

**New model** → add `models/<name>.py`; register it in `models/build.py`; allow
the name in `ModelConfig`; add a forward-shape test; set `model.name`.

**New loss term** → add `losses/<name>.py`; register it in `losses/build.py`;
allow the name in `LossConfig`; return `LossOutput(total, terms={...})`; add a
golden test.

**New metric** → add `metrics/<name>.py`; register it in `metrics/build.py`;
add a golden test; add the name to `metrics` in YAML.

**New optimizer/scheduler** → add a file under `optimizers/` or `schedulers/`;
register it in that package's `build.py`; allow the name in the matching config.

**New config field** → edit `config.py`, add validation, update YAML, run a
config test.

**New sweep parameter** → edit `core/commands/sweep.py`:
1. add it to `SweepSpec.params`;
2. map it into `trial_raw` in `command_fn`;
3. ensure `train.py` sees it in the trial config.

**New candidate** → after a batch/sweep, shortlist the runs worth studying:
`python core/tools/candidates.py add --id <id> --title ... --run <run> ...
--reason ...`; compare on val.

**New claim** → create `output/claims/<id>.json` via `ClaimStore`; reference eval id(s);
run `dlef report`. If the claim came from a candidate, promote it with
`candidates.py promote <id> --claim <claim-id>`.

**New adapter** → if reusable, add it to the DLEF repo under `adapters/<stack>/`;
if project-specific, keep it under `core/`.
