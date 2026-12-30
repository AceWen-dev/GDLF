# Project template

A copyable project skeleton for DLEF. It imports the `dlef` core; it does **not**
vendor or copy the core.

**Agent guide:** [`AGENTS.md`](AGENTS.md) — read this before editing, or before
asking a coding agent to edit.

**Framework tutorial:** see `docs/TUTORIAL.md` in the DLEF checkout. It is not
copied into the project; write a project-specific runbook when needed.

**Project memory:** [`PROJECT.yaml`](PROJECT.yaml) is the stable brief;
[`STATE.md`](STATE.md) is the current snapshot (read and update it);
[`DECISIONS.md`](DECISIONS.md) is the append-only decision log.

## Start a new project

Install the core once, then let `dlef init` copy the template and fill metadata:

```bash
pip install -e /path/to/DLEF
dlef init ~/code/my-project --project my-project
cd ~/code/my-project
pip install -e .               # this project
export DLEF_DATA_ROOT=/path/to/data
make test
```

`dlef init` copies only the template contents, runs `git init`, and writes
project metadata into `PROJECT.yaml`, `STATE.md`, `pyproject.toml` and
`base.yaml`. It does not install packages or fill the research fields
(question/data/split/benchmark/metric).

Fallback (older core, or if you want a custom copy):

```bash
mkdir -p ~/code/my-project
git -C /path/to/DLEF archive HEAD templates/research-project \
  | tar -x -C ~/code/my-project --strip-components=2 --exclude=TUTORIAL.md
cd ~/code/my-project
git init
pip install -e /path/to/DLEF
pip install -e .
export DLEF_DATA_ROOT=/path/to/data
make test
```

Then read [`AGENTS.md`](AGENTS.md), [`STATE.md`](STATE.md),
[`DECISIONS.md`](DECISIONS.md) and [`PROJECT.yaml`](PROJECT.yaml), or give them
to your coding agent. `AGENTS.md` contains the framework orientation, the
one-time init/verify steps, the placement matrix, and the "plan before code"
protocol. The framework runbook lives in the DLEF checkout
(`docs/TUTORIAL.md`), not in the project. Fill `PROJECT.yaml` and `STATE.md`
with the real project question/data before the first real run; do not leave
placeholders.

`dlef/` and `adapters/` are installed, not copied. Data bytes stay outside the
repo under `$DLEF_DATA_ROOT`.

## What is here

```text
input/                    # layer 1: immutable inputs
  configs/base.yaml       # shared baseline / smoke config
  configs/experiments/    # one YAML per experiment variant
  configs/sweeps/         # optional parameter-space specs
  benchmarks/             # one frozen JSON per benchmark
  datasets/               # dataset cards: version, manifest hash, split counts
  weights/                # provenance cards for warm-start weight files
  experiments.yaml        # append-only experiment ids (#1, #2, ...)
  README.md

core/                     # layer 2: project source
  config.py               # typed config schema
  data/                   # datasets, splits, transforms, loaders
    datasets/
    splits.py
    transforms/
    paths.py              # $DLEF_DATA_ROOT
    spec.py
    loaders.py
    benchmark.py
    build.py
  models/                 # one file per architecture + build.py
  losses/                 # one file per loss + build.py
  optimizers/
  schedulers/
  metrics/
  task.py                 # composition root
  runtime.py              # policy / runner / sweep result helper
  tensorboard.py          # optional TensorBoard mirror callback
  commands/
    train.py
    eval.py
    sweep.py
  tools/                  # generic maintenance utilities
    check.py
    audit_data.py
    runs.py
    run_info.py
    candidates.py
    configs.py
    benchmark.py
    new_experiment.py
    new_benchmark.py
    status.py
  README.md

tests/                    # project tests
  test_smoke.py
  test_components.py
  test_benchmark.py
  test_config_contract.py
  test_command_surface.py

scripts/                  # project-specific scripts, intentionally free-form
  README.md

output/                   # layer 3: generated results
  INDEX.md                # generated front door (make index)
  runs/
  sweeps/
  test_access/
  candidates/             # human-authored shortlist (owner-approved)
  claims/                 # owner-approved reported claims
  reports/                # generated Markdown reports (rebuildable)
  scratch/                # disposable drafts; never cited
  README.md

AGENTS.md                 # project-local agent guide
PROJECT.yaml              # stable project brief (what we are doing)
STATE.md                  # current project snapshot (read + update)
DECISIONS.md              # append-only decision log
README.md
pyproject.toml
Makefile
```

The placeholder is synthetic 1-D regression. Replace/extend the component
packages; keep `task.py` as the composition root and keep the entry points thin.

## Components

Each component is one file plus a small registry:

| Registry | Selects by | Implementation |
|---|---|---|
| `data/build.py` | `data.name` | `data/datasets/<name>.py` |
| `data/build.py` | `data.train_transform` / `data.eval_transform` | `data/transforms/<name>.py` |
| `data/splits.py` | `data.split` | `data/splits.py` |
| `models/build.py` | `model.name` | `models/<name>.py` |
| `losses/build.py` | `loss.name` | `losses/<name>.py` |
| `optimizers/build.py` | `optim.name` | `optimizers/<name>.py` |
| `schedulers/build.py` | `scheduler.name` | `schedulers/<name>.py` |
| `metrics/build.py` | `metrics[]` | `metrics/<name>.py` |

`data/build.py` is the data composition root; `task.py` composes the trainable
task. `core/commands/train.py` wires both into a run, so data, model, loss and
metrics are all selectable from the same config.

To add a dataset:

```python
# core/data/datasets/my_dataset.py
def build_my_dataset(config, role, transform):
    ...
    return DataBundle(dataset=..., spec=DataSpec(...))

# core/data/build.py
from .datasets.my_dataset import build_my_dataset
DATASETS = {"regression": build_regression, "my_dataset": build_my_dataset}
```

Then allow `"my_dataset"` in `DataConfig.validate` and set
`data.name: my_dataset`. Splits are materialized in `data/splits.py`; the
runtime loader never calls `random_split`.

To add a model:

```python
# core/models/resnet.py
def build_resnet(config, device):
    return TorchModel(ResNet(config.depth), lambda m, b: m(b["x"]), device=device)

# core/models/build.py
from .resnet import build_resnet
BUILDERS = {"mlp": build_mlp, "linear": build_linear, "resnet": build_resnet}
```

Then allow `"resnet"` in `ModelConfig.validate` and set `model.name: resnet`
in the config. The run's `config.resolved.json` records exactly which name was
used; `models/build.py` gets you to the file.

## External data

Do not put dataset bytes in this repository. Set `DLEF_DATA_ROOT` to a
directory outside the repo:

```bash
export DLEF_DATA_ROOT=/path/to/datasets
```

Standard layout:

```text
$DLEF_DATA_ROOT/
  raw/<source>/...
  curated/<dataset>/<version>/...
  splits/<dataset>/<version>/<split>/<split_id>.json
```

`core/data/paths.py` resolves these paths. A real dataset builder uses
`curated_dir(config.name, config.version)` and `split_version_path(...)` (the
legacy `split_manifest_path(...)` remains for unversioned split files). The
project keeps code and small manifests; the images/tables themselves stay
outside git. A split manifest stores membership (sample ids or relative paths),
not a copied `train/` `val/` `test/` tree — one curated copy serves every split.

Add a small dataset card at `input/datasets/<name>/<version>.yaml` with the
manifest path, its SHA-256, row/split counts and provenance. The card is
metadata; the full manifest stays on `$DLEF_DATA_ROOT`. `build_dataset`
verifies the card and manifest hash on every load (fail fast on mismatch), and
runs record the DataSpec content hash in `manifest.data_digests` plus a
`data_spec.json` snapshot. Never overwrite a dataset version in place — create
a new version and a new card.

`core/tools/datasets.py` manages the lifecycle:

```bash
python core/tools/datasets.py create --name frames --version 2026-12-30.1 \
  --rows 3206 --source "curated export" --split-counts train=2044,val=205,test=746
python core/tools/datasets.py list
python core/tools/datasets.py verify --name frames --version 2026-12-30.1
python core/tools/datasets.py diff --name frames 2026-12-30.1 2026-12-30.2
python core/tools/datasets.py deprecate --name frames --version 2026-12-30.1
python core/tools/datasets.py split --name frames --version 2026-12-30.1 \
  --split fivefold --roles-json roles.json   # prints split_id
```

`create` hashes every file under the curated directory into `manifest.json`
and writes the card; `verify` rechecks card → manifest → every listed file
(missing/changed/unlisted); `deprecate` sets the card `status: deprecated`
(old runs stay valid; `make audit` warns). Splits are immutable, content-
addressed membership manifests: `split_id = sha256(dataset, dataset_version,
split, role ids)`. Set `data.split_version: "sha256:..."` in the config; the
loader verifies the id and dataset/version/split, and `make audit` rechecks
current and historical split manifests. Changing split membership means writing
a new split version and a new config/run.

The project `.gitignore` blocks `/data/`, `/datasets/` and `/raw/` at the
project root, so accidental copies do not get committed. `core/data/`
(code) is not ignored.

## Frozen benchmark / test set

A benchmark is the unit of comparison:

```text
benchmark = test membership + labels
          + eval transform (+ source digest)
          + metric implementation/version (+ source digest)
          + aggregation + thresholds
```

Freeze it once and commit the small manifest:

```bash
python core/tools/benchmark.py create \
  --config input/configs/base.yaml \
  --out input/benchmarks/synthetic-test-v1.json

python core/tools/benchmark.py verify \
  --config input/configs/base.yaml \
  --benchmark input/benchmarks/synthetic-test-v1.json
```

Test evaluation must go through the frozen manifest:

```bash
python core/commands/eval.py \
  --checkpoint output/runs/.../checkpoints/last.pt \
  --split test \
  --benchmark input/benchmarks/synthetic-test-v1.json
```

Eval runs record `parent_run_id` back to the training run and save per-batch
predictions by default (`predictions/<eval_id>.jsonl`; disable with
`--no-save-predictions`). To answer "which weights produced this number":

```bash
python core/tools/digests.py --find <checkpoint-digest-prefix>
```

If the test membership, labels, eval transform, metric protocol or evaluator
code changes, the benchmark id changes. `build_benchmark` records
`transform_digest` and `metric_digests` (content hashes of the implementation
modules plus project-local imports, via `core/source_digest.py`), so editing
`core/metrics/mae.py` or a transform without bumping a version string still
produces a new id. `make check` and `make audit` compare the frozen manifest's
digests with current source and report drift; `eval.py` rejects an old
manifest. Create a new benchmark file; do not edit or overwrite the old one.
Old manifests without digest fields still load for historical records, but
re-freeze them before new test evals. Old runs keep their original benchmark
id, and `dlef compare` warns when records come from different benchmarks.

The template config has `data.seed` (dataset content) separate from the
top-level `seed` (run seed), so changing the training seed does not move the
test set.

## Install

The core is a separate package. Install it first; the project can live anywhere
on disk.

```bash
pip install -e /path/to/DLEF   # core + adapters
pip install -e .               # this project
```

Special case: if you are running the template **in place** inside the DLEF repo
(`DLEF/templates/research-project`), the relative core path is `../..`:

```bash
pip install -e ../..
pip install -e .
```

For a copied project, always use the absolute path (or a wheel/git URL) for the
core.

## Run

```bash
python core/commands/train.py --config input/configs/base.yaml
python core/commands/train.py --config input/configs/base.yaml \
  --tag baseline --tag reported   # tags protect runs from gc
python core/commands/eval.py \
  --checkpoint output/runs/<project>/<experiment>/<run_id>/checkpoints/last.pt
python core/tools/runs.py                    # experiment summary
python core/tools/runs.py --experiment <name>
python core/tools/run_info.py --run <run_id>
python core/tools/digests.py --find <sha256-prefix>   # digest -> run/weights/evals
python core/tools/experiments.py            # experiment ids (#1, #2, ...)
python core/tools/experiments.py resolve 3  # "experiment 3" -> full name
python core/tools/datasets.py list          # dataset version cards
python core/tools/candidates.py              # the shortlist
python core/tools/configs.py list
python core/commands/sweep.py --config input/configs/base.yaml
make status                                 # phase / runs / next actions / git
make audit                                  # data / split / leakage first pass
make check                                  # initialization + config gate
python -m unittest discover -s tests -v
python -m dlef.cli report --runs output/runs --claims output/claims \
  --candidates output/candidates --out output/reports/report.md
make index                                  # regenerate output/INDEX.md
tensorboard --logdir output/runs --port 6006
```

Or `make train`, `make runs`, `make runs-all`, `make configs`, `make experiments`, `make datasets`, `make index`,
`make new-experiment`, `make new-benchmark`, `make sweep`, `make report`,
`make gc-dry`, `make audit`, `make check`, `make status`, `make handoff`,
`make test`, `make doctor`.
`OUTPUT=<path>` overrides the output root for the tools (`make runs OUTPUT=...`).
`make eval CHECKPOINT=...` needs the checkpoint path explicitly;
`make inspect RUN=<run_id>` prints the run card. `make gc-dry` is a dry-run;
change `--metric-key` to your primary metric before using `--apply`.

## Command surface

Keep the command surface small:

```text
core/commands/   train.py / eval.py / sweep.py   # core experiment execution
core/tools/      benchmark / configs / runs / run_info  # generic project maintenance
scripts/    project-specific scripts        # intentionally unstructured
```

`scripts/` is the escape hatch for project-specific automation: organize it
however the current task needs. `core/tools/` is for the template's generic
maintenance utilities; don't turn it into a project script dump. If a script's
logic becomes reusable, move it to `core/` or DLEF core/adapters.
`tests/test_command_surface.py` enforces the small `core/commands/` surface.

## Config organization

One config file per **experiment variant**, not per run or seed:

```text
input/configs/
  base.yaml
  experiments/<NNNN>-<experiment>/<variant>.yaml
  sweeps/<sweep>.yaml          # optional parameter space
```

See [`input/configs/README.md`](input/configs/README.md). Use `core/tools/configs.py list` to
validate the catalog and `core/tools/runs.py` to see which config produced each
run. Seeds and sweep trials are runs, not extra config files.

Experiments are numbered in `input/experiments.yaml` (append-only): the owner
can say "experiment 3" instead of the full name.

```bash
python core/tools/experiments.py            # #id | name | status | runs
python core/tools/experiments.py resolve 3  # -> full experiment name
python core/tools/runs.py --id 3            # that experiment's runs
```

`make new-experiment` allocates the next id and writes the config under
`input/configs/experiments/<NNNN>-<experiment>/`; `configs.py rename --apply`
migrates old unprefixed directories. Ids are never reused or renumbered;
`make check` fails when a config points at an unregistered (or archived)
experiment, and `configs.py list --check` also requires the directory prefix.

Training knobs are in two places:

```yaml
seed: 7
epochs: 10
max_steps: null
log_every: 10
checkpoint_every: 0

selection:
  monitor: mae      # empty -> fall back to early_stopping.monitor
  mode: min
  smooth_window: 1
  checkpoint: best_raw   # best_raw | best_ema | final_ema | last

early_stopping:
  enabled: false  # stopping policy; independent of selection
  monitor: mae
  mode: min
  patience: 5
  min_delta: 0.0
  min_epochs: 0

# Workspace path: where runs/sweeps are written.
# Relative paths resolve against the project root.
output_root: output

tensorboard:
  enabled: true
  subdir: tensorboard
  flush_secs: 10

data:
  batch_size: 32
```

`selection` chooses the best validation checkpoint and is independent of early
stopping. Even with `early_stopping.enabled: false`, the runner still tracks
`best.pt` when a selection monitor is available. The training entry point loads
the checkpoint named by `selection.checkpoint` for its final val eval.

The resolved run config is `output/runs/.../config.resolved.json`; the training
log header prints the same summary.

`output_root` is a workspace path, not an experiment variable. It defaults to
`output`; a relative value resolves against the project root. If you change it,
set `OUTPUT=<path>` for `make runs`/`make gc-dry` or export
`DLEF_OUTPUT_ROOT=<path>` for the tools' defaults.

## TensorBoard

When `tensorboard.enabled` is true, each run writes an event file under:

```text
output/runs/<project>/<experiment>/<run_id>/tensorboard/
```

Start TensorBoard:

```bash
make tensorboard
# equivalent to:
python -m tensorboard.main --logdir output/runs --port 6006
# open http://localhost:6006
```

Remote machine:

```bash
make tensorboard TENSORBOARD_ARGS=--bind_all
# or keep it local and tunnel from your laptop:
ssh -L 6006:localhost:6006 user@host
```

The callback logs:

- `train/loss` and `train/loss/<term>` per step;
- `train/lr`, `train/grad_norm`, `train/step_time_ms`,
  `train/samples_per_s`;
- `train/epoch/train_loss`, `train/epoch/duration_s`,
  `train/epoch/grad_norm_median`, `train/epoch/grad_norm_max`;
- `val/<metric>` and `val/ema/<metric>` per epoch;
- `select/best_raw_epoch`, `select/best_raw_score`, `select/bad_epochs`,
  `select/checkpoint`;
- `run/config`, `run/manifest` and HParams;
- eval runs add `eval/<split>/<metric>` plus benchmark/checkpoint text.

TensorBoard is a **mirror**, not the record: `manifest.json`,
`config.resolved.json`, `metrics.jsonl` and `logs/train.log` remain the source
of truth. Set `tensorboard.enabled: false` to disable it, or change `subdir` if
you do not want `tensorboard/` inside each run.

## New experiment / benchmark

Create variants from a template instead of hand-writing paths:

```bash
make new-experiment NAME=lr-0.005 EXPERIMENT=ablation-lr
# or with dotted overrides:
python core/tools/new_experiment.py --name lr-0.005 --experiment ablation-lr \
  --set optim.lr=0.005
```

It writes `input/configs/experiments/<NNNN>-<experiment>/<variant>.yaml`, validates it
with `ProjectConfig`, and refuses to overwrite unless `--force`.

A new benchmark is a new frozen test contract:

```bash
make new-benchmark NAME=polyp-test-v1
```

It writes `input/benchmarks/polyp-test-v1.json`, prints `benchmark_id` /
`test_set_id`, and does not overwrite an existing manifest. Then set the same
`benchmark.name` in `PROJECT.yaml` and the training config; `make check` verifies
they agree.

## Session status

```bash
make status    # project, phase, runs, next actions, git
make handoff   # status + handoff checklist
```

Run `make status` at session start and `make handoff` before handing the project
to another agent or human. Both are read-only.

## Project brief, audit and check

`PROJECT.yaml` is the stable brief: question, unit, data contract, splits,
benchmark, primary metric, success criterion. Fill it before a real baseline.
If it changes, append a `DECISIONS.md` entry.

```bash
make audit    # data/split/leakage first pass
make check    # brief + config + benchmark + STATE/DECISIONS + tests
```

`make audit` is generic: it reports split sizes, numeric stats, NaNs/infs,
duplicate sample ids and group overlap when the batches expose the keys named
in `PROJECT.yaml`. If `sample_id` / `group_by` are missing it warns; add those
keys or audit the membership manifest manually.

`make check` is intentionally stricter than `make test`: it fails while
`PROJECT.yaml`, the config or the benchmark still contain template placeholders.
The template's tests pass before initialization; `make check` should not.

It also enforces the `STATE.md` phase:

| phase | gate |
|---|---|
| `setup` / `data` | brief, config, data root, benchmark metadata |
| `baseline` | at least one completed run tagged `baseline` |
| `ablation` | at least one completed non-baseline, non-debug run |
| `benchmark` | frozen manifest + `STATE.md` benchmark id |
| `report` | at least one claim and `output/reports/report.md` |

Set `phase:` in `STATE.md` only when the gate is actually met.

## Inspect a run

Start with the experiment-level index; it keeps a long run list readable:

```bash
make runs                                      # one row per experiment
python core/tools/runs.py --experiment <name>  # runs inside one experiment
python core/tools/runs.py --status completed --since 2026-10-01
python core/tools/runs.py --tag baseline
```

Then open one run; the run directory is the entry point and the config is the
first file to read:

```bash
python core/tools/run_info.py --run <run_id>
# or: make inspect RUN=<run_id>
```

The run card prints:

- `manifest.json`: status, code version, config digest, seed, data versions;
- `config.resolved.json`: data recipe, model/loss/optimizer/scheduler/metrics,
  benchmark config;
- eval records: benchmark id, test set id, metrics, test access;
- source files: `core/data/datasets/<name>.py`,
  `core/models/<name>.py`, `core/losses/<name>.py`, etc.

The config selects implementations; the `build.py` registries map names to
files. The manifest records the exact code version and data versions, so a
config name cannot silently drift to different source.

## Shortlist: candidates before claims

When runs outnumber the ones you can actually think about, shortlist the few
that matter. **Every registry write needs the owner's approval** — the tool
refuses without `--approved-by`, and an agent may only propose the command and
wait:

```bash
python core/tools/candidates.py add \
  --id ranksim-g20 \
  --title "RankSim + log target, 3 seeds" \
  --run <run1> --run <run2> --run <run3> \
  --metric <val-metric> \
  --reason "best val score; verify the worst cohort" \
  --next "inspect per-bin errors, then decide on test eval" \
  --approved-by "<owner, date: approval quote>"

python core/tools/candidates.py           # active shortlist with val metrics
python core/tools/candidates.py show ranksim-g20
python core/tools/candidates.py reject ranksim-g20 --reason "worst cohort regressed" \
  --approved-by "<owner, date: approval quote>"
python core/tools/candidates.py promote ranksim-g20 --claim <claim-id> \
  --approved-by "<owner, date: approval quote>"
```

Candidates are evaluated on val and are protected from `dlef gc` while
`candidate`/`promoted`. Test eval and `Claim` creation happen only after
promotion (claims need `approved_by` too). `make report` renders the shortlist
above the claims and `make index` regenerates the front door; see
`output/candidates/README.md` for the full contract.

## Changing data / model / loss mid-experiment

A running job cannot swap data, architecture or loss. Start a new run; old runs
stay immutable. The template is config-driven:

```bash
python core/commands/train.py --config input/configs/base.yaml \
  --set data.name=regression \
  --set data.version=synthetic \
  --set data.split=holdout \
  --set model.name=linear \
  --set loss.name=huber \
  --set experiment=data-linear-huber
```

`data.name` / `data.split` / `data.*_transform`, `model.name` and `loss.name`
select builders in `data/build.py`, `data/splits.py`, `models/build.py` and
`losses/build.py`. Add a new component file, register it in the corresponding
registry, extend the config validation, add a shape/golden test, and commit the
code.

For data, the key rule is: **new data or a new split is a new run, not an edit
to a previous run.** The loader reads a materialized membership and records the
resulting `DataSpec.version` in the run manifest, so old runs remain
reproducible even after the dataset grows.

For evaluation, just point at the checkpoint. `eval.py` reads the training
run's `config.resolved.json` via the checkpoint manifest, so the architecture
and loss match automatically; the eval run stays grouped under the training
experiment. `--config` is only a fallback if the original run directory is gone.

For a comparison, sweep `data.name`, `data.split`, `data.*_transform`,
`model.name`, `loss.name`, and `seed` in `core/commands/sweep.py`; one trial = one
new run. Commit code before official runs; dirty runs are exploratory.

## What you get

Each run writes:

```text
output/runs/<project>/<experiment>/<run_id>/
  manifest.json            # config digest, code version, env (torch/cuda, git-dirty), data versions + digests
  config.resolved.json     # the config snapshot this run executed
  data_spec.json           # per-role DataSpec snapshot (splits, transform, provenance)
  metrics.jsonl
  logs/train.log
  checkpoints/last.pt
  checkpoints/digests.json # name -> sha256; digest lookups stay O(1)
  evals/<eval_id>.json
  predictions/<eval_id>.jsonl   # eval runs only; what the model actually predicted
```

Each sweep writes:

```text
output/sweeps/<sweep_id>/
  sweep.json
  configs/<trial_id>.json
  trials/<trial_id>.log
  trials/<trial_id>.result.json
```

`core/commands/train.py` writes a `TrialResult` when it runs under
`SubprocessSweep`; that is how the sweep gets `run_id` and metrics.

## Rules

- Core stays domain-agnostic; all project-specific words live here.
- One run = one resolved config × one seed. Entry points call
  `seed_everything(config.seed)` before building data/models.
- Eval is a separate run; every number links to a checkpoint.
- Use the sweep backend for variants; don't write nested loops in a single run.
- Keep failed runs; retention is reference-checked (`dlef gc`).

## DDP

`core/commands/train.py` supports `torchrun`:

```bash
torchrun --nproc_per_node=N core/commands/train.py --config input/configs/base.yaml
```

Rank 0 writes the run; other ranks train without writing. DDP evaluation and
distributed checkpoint resume are outside this template's v0 scope.
