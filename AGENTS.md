# AGENTS.md — DLEF

This file is for coding agents working in this repository. Read it before editing.

DLEF is a **domain-agnostic experiment framework**. It is not a model zoo and not
a training engine. The core owns contracts, run records, evaluation, sweeps,
retention and reports; training stacks live in adapters.

---

## 0. Two modes

### Mode A — start a new experiment project

Do **not** modify `dlef/` for project-specific needs.

1. Initialize with `python init_dlef.py <project-dir> --project <name>` (one-file
   bootstrap; installs core if needed, then copies the template, runs `git init`,
   fills `PROJECT.yaml` / `STATE.md` / metadata). If core is already installed:
   `dlef init <project-dir> --project <name>`. Manual fallback: copy
   `templates/research-project/` and `git init`.
2. Read `templates/research-project/AGENTS.md` — it is the project-local guide.
3. Install core: `pip install -e /path/to/DLEF`.
4. Install project: `pip install -e .`.
5. Replace/extend the component packages:
   - `core/data/` (`datasets/`, `transforms/`, `splits.py`, `loaders.py`,
     `benchmark.py`)
   - `core/models/` + `models/build.py`
   - `core/losses/` + `losses/build.py`
   - `core/optimizers/`、`core/schedulers/`
   - `core/metrics/` + `metrics/build.py`
6. Keep `core/task.py` as the composition root; keep
   `core/runtime.py`, `core/config.py` and `core/commands/` as the wiring
   unless the experiment genuinely needs a new seam.

### Mode B — change the framework itself

1. Read `docs/design/contracts-v0.md` and the ADRs in `docs/adr/`.
2. Keep the core domain-agnostic (see hard rules).
3. Add or update contract tests.
4. Update `README.md` / `REPORT.md` if user-facing behavior changed.
5. Add an ADR if the decision is hard to reverse and surprising later.

---

## 1. Hard rules

1. **No domain words in `dlef/`.** No image/text/audio/video, no bbox/depth/mm,
   no classification/detection/segmentation, no RL/LLM, no case/lesion.
   Domain code belongs in `adapters/`, the project `core/`, or `examples/`.
2. **Dependency direction:** `core ← adapters ← examples / templates`.
   `dlef/` must never import `adapters/`, `examples/` or `templates/`.
3. **One run = one resolved config × one seed.** Seeds are separate runs, not an
   inner loop.
4. **Manifest before the first step.** Status is `running / completed / failed /
   killed`. Completed runs are immutable.
5. **Eval is a separate run.** A train run does not own test numbers.
6. **RunStore is the source of truth.** W&B / MLflow / TensorBoard, if added,
   are indexes/mirrors only.
7. **No writes outside the run directory.** Checkpoints, eval records and
   predictions all live inside the run directory; scripts do not hand-write
   into `runs/`.
8. **No manual deletion.** Use `dlef gc` (dry-run first). It checks references,
   lineage, sweep references, candidates and claims.
9. **Do not edit completed `manifest.json` / metrics / eval records.** Create a
   new run or an append-only annotation.
10. **Training mechanics go through `TrainingPolicy`.** Do not call
    `loss.backward()` / `optimizer.step()` inside a Task unless you are writing a
    deliberate `custom_train_step` escape hatch.
11. **Every loss has `total` + named `terms`.** Every metric is bound to a split
    by `EvalSpec`/`EvalRecord`.
12. **Project code never goes into `dlef/`.** If it is reusable across projects,
    it belongs in `adapters/`; otherwise it stays in the project.
13. **A benchmark is frozen.** Test membership + labels + eval transform +
    metric protocol + implementation source digests are one `benchmark_id`;
    changing any of them creates a new benchmark. Compare numbers only within
    the same `benchmark_id`.
14. **Config is the single declaration of choices.** Every behavior-affecting
    knob/selector is a typed config field; builders receive config instead of
    branching on names. The run manifest records config digest, config source
    and code version; `run_info` resolves config → source.
15. **One command surface; scripts are project-specific.** `core/commands/` contains
    only the core experiment entries: train, eval, sweep. `core/tools/` contains only
    generic template maintenance utilities. `scripts/` is intentionally
    unstructured for project-specific automation; promote reusable logic to
    the project `core/` package or DLEF core/adapters. Do not use
    `core/commands/` or `core/tools/` as a dump.

---

## 2. Repository map

| Path | What it is | Agent should |
|---|---|---|
| `dlef/` | domain-agnostic core | change only for framework work, with tests |
| `adapters/torch/` | optional PyTorch adapter (includes the structure fingerprint) | change only for reusable torch behavior |
| `examples/toy/` | stdlib linear regression | use for contract smoke tests |
| `examples/torch_regression/` | torch example + subprocess sweep | use as a reference, not as project code |
| `templates/research-project/` | copyable project skeleton | copy for new experiments |
| `tests/` | core + adapter tests | keep green; add tests with changes |
| `docs/design/contracts-v0.md` | contract map / invariants | read before changing interfaces |
| `docs/adr/` | architecture decisions | read; add one for hard-to-reverse choices |
| `REPORT.md` | final report | read for the big picture |

Useful commands:

```bash
make test                       # core tests (torch tests skip if absent)
make template-smoke             # template smoke test
python examples/toy/run.py      # stdlib end-to-end
python -m dlef.cli doctor
python -m dlef.cli report --help
```

If a torch Python is available, run the full suite and torch examples with it:

```bash
make test PYTHON=/path/to/torch/python
make template-smoke PYTHON=/path/to/torch/python
python examples/torch_regression/run.py
python examples/torch_regression/sweep.py
```

---

## 3. Starting a project: exact file placement

A project has this shape (from `templates/research-project/`):

```text
<project>/
  input/                   # layer 1: immutable inputs
    configs/
      base.yaml            # shared baseline / smoke
      experiments/<NNNN>-<experiment>/<variant>.yaml
      sweeps/<sweep>.yaml  # optional parameter space
    benchmarks/            # one frozen JSON per benchmark
    datasets/              # dataset cards: version, manifest path/hash, split counts
    README.md
  core/                    # layer 2: project source
    config.py              # typed dataclass schema
    data/
      datasets/            # one file per dataset + build.py registry
      splits.py            # split strategies (materialized indices)
      transforms/          # one file per transform
      paths.py             # $DLEF_DATA_ROOT + external layout
      spec.py              # DataSpec + recipe digest
      loaders.py           # DataLoader assembly
      benchmark.py         # frozen test set + metric protocol
      build.py             # data composition root
    models/                # one file per architecture + build.py registry
    losses/                # one file per loss + build.py registry
    optimizers/            # one file per optimizer + build.py registry
    schedulers/            # one file per scheduler + build.py registry
    metrics/               # one file per metric + build.py registry
    task.py                # composition root only
    runtime.py             # policy/runner/sweep result helper
    commands/
      train.py             # thin entry: train + eval
      eval.py              # thin entry: separate eval run (val or sealed test)
      sweep.py             # subprocess grid/random sweep
    tools/                 # generic maintenance: benchmark/config/run inspection
      benchmark.py
      configs.py
      runs.py
      run_info.py
      variants.py
      _bootstrap.py
  tests/                   # project tests
    test_smoke.py
    test_components.py
    test_benchmark.py
    test_config_contract.py
    test_command_surface.py
  scripts/                 # project-specific scripts, intentionally unstructured
  output/                  # layer 3: generated results
    runs/
    sweeps/
    test_access/
    candidates/            # one JSON per shortlisted run set
    claims/                # one JSON per reported claim
    reports/
    README.md
  AGENTS.md                # project-local guide (from the template)
  README.md
  pyproject.toml
  Makefile
```

Placement rules:

- **Dataset / transforms / split / collate** → `core/data/` package:
  `datasets/<name>.py`, `transforms/<name>.py`, `splits.py`, `loaders.py`.
  Always produce a `DataSpec`; materialize splits, never `random_split` at
  runtime.
- **Dataset card** → `input/datasets/<name>/<version>.yaml`; record the
  manifest path/hash, split counts and provenance. Bytes stay under
  `$DLEF_DATA_ROOT`.
- **Architecture** → `core/models/<name>.py`; register in
  `models/build.py`.
- **Loss / named terms** → `core/losses/<name>.py`; register in
  `losses/build.py`.
- **Optimizer / scheduler** → `core/optimizers/<name>.py` /
  `core/schedulers/<name>.py`; register in their `build.py`.
- **Metrics** → `core/metrics/<name>.py`; register in
  `metrics/build.py`.
- **Wiring only** → `core/task.py`. It is the composition root; it should
  only call `build_model` / `build_loss` / `build_optimizer` /
  `build_scheduler` / `build_metrics`.
- **Config schema** → `core/config.py`; values →
  `input/configs/experiments/<NNNN>-<experiment>/<variant>.yaml`.
- **Core experiment entries** → `core/commands/` only: `train`, `eval`, `sweep`.
- **Project-specific automation** → `scripts/` (intentionally unstructured;
  no task-specific subdirectory assumptions).
- **Generic maintenance utilities** → `core/tools/` (template-provided only).
- **Reusable script logic** → `core/` or core/adapters; keep the script a
  thin CLI. No `utils.py` at project root.
- **Project tests** → `tests/`.
- **Candidates** → `output/candidates/<candidate_id>.json` via `CandidateStore`
  or `core/tools/candidates.py`; one candidate = one run set + reason/next.
- **Claims** → `output/claims/<claim_id>.json` via `ClaimStore`.
- **Generated outputs** → `output/`; never edit by hand. Candidates and claims
  are the small, human-authored exceptions.
- **Reusable adapter** → `adapters/<stack>/` in the DLEF repo, not in a project.
- **Project-specific adapter** → project `core/`; do not force it into the DLEF core.

---

## 4. Experiment organization

Use the six IDs consistently:

| ID | Meaning | Example |
|---|---|---|
| `project` | research line / repo | `my-project` |
| `experiment` | one question or comparison group | `baseline`, `ablation-lr` |
| `run` | one resolved config × one seed | generated run_id |
| `eval` | one checkpoint × one eval spec × one split | generated eval_id |
| `candidate` | one shortlisted run set worth studying | `ranksim-g20` |
| `claim` | one reported number/table/figure | `main-result` |

Rules:

- One config file per **experiment variant** under
  `input/configs/experiments/<NNNN>-<experiment>/<variant>.yaml`; do not create a
  config per run or per seed. Seeds are run dimensions, not config files.
- Every experiment has an append-only numeric id in `input/experiments.yaml`
  (`make new-experiment` allocates it). Ids are never reused or renumbered;
  archive with `status: archived`. Config directories carry the zero-padded id
  prefix (`0002-ablation-lr/`); `experiments.py resolve 3` maps "experiment 3"
  to its full name, and runs record the id as the `experiment_id` tag.
- Do not mutate `input/configs/base.yaml` for every experiment; create a variant.
- Sweeps describe a parameter space; generated per-trial configs live under
  `output/sweeps/<sweep_id>/configs/`, not in the repo.
- The run manifest records `config_source` and `config_digest`; use
  `core/tools/runs.py` to see which config produced each run and
  `core/tools/run_info.py` for one run's config → source map.
- One seed per run. For a 3-seed result, add `seed` to the sweep params and
  compare the resulting runs; do not loop seeds inside a run.
- Never tune on the test split. Use val for model selection; test belongs to a
  claim.
- Tag runs that must survive cleanup: `baseline`, `reported`, `debug`.
- A failed run/trial is still recorded (`failed` / `partial`); do not delete it.
- To compare variants, use `core/commands/sweep.py` (subprocess) or `LocalSweep`
  (thread/in-process for lightweight cases); one trial = one run.
- When runs outnumber what you can inspect, shortlist the promising ones as
  `Candidate`s (run ids + reason + next); compare candidates on val, not test.
- `candidates/` and `claims/` are **owner-approved registries**: an agent
  proposes (exact command + expected record) and waits; only the owner's
  explicit approval — recorded in `approved_by` — lets a run set enter the
  shortlist or a number become a claim. Agents never approve their own.
- To report a number, create a `Claim` with the eval id(s), then run
  `dlef report`. Promotion order: test eval → claim → `candidates.py promote`.
- To clean up, run `dlef gc` (dry-run first); active candidates, claims and
  `reported` tagged runs are protected.

Multi-seed sweep example (edit the template’s `core/commands/sweep.py`):

```python
params={
    "optim.lr": Choice((0.02, 0.005)),
    "seed": Choice((1, 2, 3)),
}
# one trial = one run; the template's sweep maps dotted keys into trial configs.
```

Changing data/model/loss mid-experiment:

- A new dataset, split, transform, architecture or loss is a **new run**, never
  an edit to an old run.
- Core never knows datasets/architectures/losses. The project template is
  config-driven: `data.name` / `data.split` / `data.*_transform` select
  `core/data/build.py` + `data/splits.py`; `model.name` selects
  `core/models/build.py`; `loss.name` selects `core/losses/build.py`;
  optimizer/scheduler/metrics have their own registries; `task.py` stays
  unchanged.
- Materialize splits; never call `random_split` at runtime. A new data version
  or split version produces a new `DataSpec.version`, recorded in the run
  manifest; old runs keep their original version.
- One-off variant:
  ```bash
  python core/commands/train.py --config input/configs/base.yaml \
    --set data.name=regression --set data.version=synthetic \
    --set data.split=holdout --set model.name=linear --set loss.name=huber \
    --set experiment=data-linear-loss-huber
  ```
  For evaluation, point at the checkpoint; it reads the training run's resolved
  config, so architecture/loss match automatically:
  ```bash
  python core/commands/eval.py --checkpoint output/runs/.../checkpoints/last.pt
  ```
- Add the component file, register it in the matching `build.py`, extend config
  validation, add a smoke/shape test, and commit the code before official runs.
- For a comparison, sweep `model.name` / `loss.name` / `seed`; one trial = one
  run. The template’s `core/commands/sweep.py` has a `set_dotted` helper.
- Compare old vs new through `dlef compare` or `dlef report`; old runs remain
  valid because each has its own config digest and code version.

---

## 5. Config conventions

- Config is a **typed dataclass tree** (`ConfigSchema` / `TrainConfig`).
- **Every behavior-affecting choice is a config field**: data recipe, split,
  transforms, model, loss, optimizer, scheduler, metrics, benchmark, policy.
  Do not hide switches in module globals, environment variables or `if name ==`
  branches. Environment variables are only for paths (`DLEF_DATA_ROOT`) and
  secrets.
- Builders receive config objects. `task.py` / `data/build.py` / `core/commands/`
  only wire; they do not branch on implementation names.
- Unknown keys are errors. Do not add ad-hoc dict keys.
- Validation belongs in `validate()` / `__post_init__`.
- Every run dumps `config.resolved.json`; its SHA-256 and original
  `config_source` go into the manifest.
- Inspect a run from its directory: `manifest.json` + `config.resolved.json` +
  eval records. `core/tools/run_info.py --run <id>` prints the config-to-source
  map.
- Secrets go through environment variables, never config files.
- `output_root` is a workspace path (where runs/sweeps live), not an experiment
  choice; the per-run directory is still derived. Do not put individual run
  paths in config.
- Do not use `if debug` branches inside model/task code; use a separate debug
  config with tiny data and few steps.
- YAML is optional; JSON always works. The template uses YAML.

---

## 6. Data conventions

- Every dataset exposes a `DataSpec`: name, version, schema, splits, transform,
  stats, provenance.
- Dataset / split / transform implementations live in `core/data/`;
  `data/build.py` selects them by config, `task.py` does not load data.
- Dataset **bytes** live outside the repo under `DLEF_DATA_ROOT`; the project
  holds code and small manifests only. Do not commit images/tables or absolute
  data paths.
- A split is a membership view over one curated copy (sample ids or relative
  paths), not a second `train/` `val/` `test/` copy of the data.
- A run pins a **data recipe** (dataset + split + transform). New data, a new
  split or a new transform is a new version and a new run; never overwrite an
  old version.
- Dataset versions are immutable: `input/datasets/<name>/<version>.yaml` cards
  pin the manifest hash; the template's `build_dataset` verifies it on every
  load and fails fast on mismatch. Runs record both `data_versions` (labels)
  and `data_digests` (DataSpec content hash) plus a `data_spec.json` snapshot;
  eval records carry `data_digest`.
- `Dataset` is an **iterable of batches** (`Mapping[str, Any]`); batching,
  shuffling, padding and collation belong to the data adapter.
- Data is read-only. Preprocessing writes a new versioned copy, not an in-place
  mutation.
- Split must be materialized; never do random splitting inside `__getitem__`.
  Loaders read a recorded membership (`role -> indices`), not a fresh seed.
  Real splits are content-addressed manifests selected by `data.split_version`
  (`split_id = sha256(dataset, dataset_version, split, role ids)`); loaders
  verify the id and `make audit` checks historical split manifests.
- The template's `core/tools/datasets.py` creates dataset versions (manifest
  + card), `verify`s every listed file, `diff`s versions, deprecates cards
  (`status: deprecated`) and writes split versions from a roles JSON.
- Test membership is frozen per benchmark and must not depend on the run seed.
  A new test set, label version, eval transform or metric protocol means a new
  benchmark version, not an edit to the old one.
- Train and eval transforms are separate declarations.
- Validate one batch before training (keys, dtypes, shapes).
- Check leakage before a new split: case/group overlap, duplicates, temporal
  leakage. DLEF does not do this automatically.
- Record data version/hash in the manifest; do not rely on directory names.

---

## 7. Model / loss / metric conventions

Model:

- Wrap an `nn.Module` with `TorchModel` and an explicit `forward_fn`.
- Models do no I/O, do not read config, do not move devices, do not compute loss.
- Device placement belongs to `TorchTask` / `TorchModel`.
- Initialization must be reproducible; record the scheme if non-standard.
- Warm-start weights are provable inputs: declare them as a path relative to
  `$DLEF_DATA_ROOT` (e.g. `model.init_checkpoint`) and pin them with a card in
  `input/weights/` (path + sha256). `make audit` verifies the bytes match.
- **A topology change is a new `model.name` and a new file, never a new boolean
  flag.** N booleans describe 2**N structures but only N names, and the run
  record cannot tell them apart. Size knobs (width/depth/hidden) may stay in one
  variant; a new field's default must reproduce the old behavior. See
  `docs/adr/0005-model-variants-over-flags.md`.
- Declare the fields that make two runs *different models* in
  `ModelConfig.structural_signature()`; leave size knobs, calibration constants
  and checkpoint paths out. Freezing belongs to the optimizer / policy, not the
  model, and must not be controlled from two config fields.
- `adapters/torch/structure.py` records `<run_dir>/model_structure.json` on
  every run (`digest` = full structure, `topology_digest` = names+types only).
  Use it to prove a refactor is structure-preserving, and
  `core/tools/variants.py` to count variants and detect in-place model edits.

Loss:

- Return `LossOutput(total=..., terms={...})`.
- Name every term; log every term.
- Make reduction/normalization explicit (per-sample / per-token / sum / mean).
- Loss weights come from config.
- Do not hide the loss inside the model.

Metric:

- Use `TorchMetric` or a custom `Metric` with `update` / `compute` / `reset`.
- Metric implementations do not know the split; `EvalSpec` binds it.
- Add a golden test: a known tiny input gives a known value.
- The template pins eval transform / metric implementation source into
  `BenchmarkSpec.transform_digest` / `metric_digests` (via
  `core/source_digest.py`); editing evaluator code changes `benchmark_id`, so
  re-freeze a new benchmark manifest instead of editing an old one.

---

## 8. Training / policy conventions

- `Task.train_step(batch)` returns `StepOutput(loss=...)`; it does not call
  `backward`/`step`.
- Standard path: Runner owns backward/step/zero; policy owns AMP/accum/clip/DDP.
- `custom_train_step` is an explicit escape hatch for GANs, multi-optimizer,
  custom backward, etc. Document why it is needed.
- AMP/accumulation/clipping/DDP are configured via `TorchTrainingPolicy`
  (`amp`, `grad_accum_steps`, `grad_clip`, `ddp`).
- Checkpoints go through `CheckpointCodec`; do not hand-write `.pt` files.
- Checkpoint must include model/optimizer/scheduler/scaler/RNG/epoch/step and
  policy state.
- Do not resume by loading only model weights; optimizer/RNG matter.

---

## 9. Eval / claim conventions

- Training eval is for model selection. Final evaluation is a separate run and
  must use a frozen benchmark. Eval runs set `parent_run_id` to the training
  run they evaluated, so lineage/gc closure reaches the training run too.
- `EvalRecord` carries split, checkpoint digest, data version, data digest,
  eval spec digest, metrics, test access, `benchmark_id` and `test_set_id`. With
  `EvalSpec.save_predictions`, the runner writes per-batch
  `predictions/<eval_id>.jsonl` into the eval run and records the relative path;
  the flag is covered by the eval spec digest.
- Checkpoint saves maintain `checkpoints/digests.json` (name → sha256); the
  template's `core/tools/digests.py --find <prefix>` resolves a digest to its
  run, file and referencing evals without re-hashing the store.
- Test split access is counted per `test_set_id` in `output/test_access/`;
  report shows `WARN` when count > 1. Changing the eval transform must not reset
  the count.
- A `Claim` must reference at least one eval id and should pin its
  `benchmark_id`. Compare only records with the same `benchmark_id`.
- A `Candidate` is the triage layer before claims: it references run ids, keeps
  a `reason`/`next`, and is compared on val. Promote it only after test eval and
  claim creation; see `docs/adr/0006-candidates-between-runs-and-claims.md`.
- Claims and candidates require `approved_by` (the owner's recorded approval);
  `ClaimStore.add` and `CandidateStore.add` refuse records without it, and the
  report/INDEX render the approver so unaudited records stand out.
- Report generation (shortlist first, then claims):

```bash
python -m dlef.cli report \
  --runs output/runs \
  --claims output/claims \
  --candidates output/candidates \
  --out report.md
```

- Do not hand-copy numbers into a paper/report. Let the claim/report tool
  resolve them.

---

## 10. Sweep / run / cleanup conventions

- One trial = one run. Use `SweepSpec` (`grid` or `random`).
- `LocalSweep` is thread-based and in-process; `SubprocessSweep` is the default
  for real GPU work.
- Subprocess contract:
  - `CUDA_VISIBLE_DEVICES`, `DLEF_SWEEP_ID`, `DLEF_TRIAL_ID`,
    `DLEF_TRIAL_INDEX`, `DLEF_GPU_IDS`, `DLEF_TRIAL_RESULT` are set.
  - The child writes `TrialResult.to_dict()` JSON to `DLEF_TRIAL_RESULT`.
  - Logs go to `sweeps/<sweep_id>/trials/<trial_id>.log`.
- Do not run nested loops in a single process for variants.
- RunStore is canonical; do not rely on logs alone.
- Retention: `dlef gc` (dry-run default). Protect `reported`/`baseline` tags,
  parents of kept runs, sweep references, active candidate runs and claim
  evidence.
- Never `rm -rf runs/...` manually.
- Reject/archive a candidate to release its runs to normal retention; do not
  delete the candidate JSON to bypass `gc`.

---

## 11. Testing and verification

For framework changes:

```bash
make test
make template-smoke
python -m compileall -q dlef adapters examples templates tests
```

With torch:

```bash
make test PYTHON=/path/to/torch/python
make template-smoke PYTHON=/path/to/torch/python
python examples/torch_regression/run.py
python examples/torch_regression/sweep.py
```

For project changes:

```bash
python -m unittest discover -s tests -v
python core/commands/train.py --config input/configs/base.yaml
```

Every project should have:

- a smoke test that runs 1–2 steps on tiny data;
- a shape/contract test for data/model/loss/metric;
- a benchmark identity test: test membership stable across train changes,
  benchmark id changes with membership/metric protocol/evaluator source;
- a config-contract test: every selector in the config resolves to a builder;
- a command-surface test: `core/commands/` stays train/eval/sweep only;
- a golden metric test;
- a checkpoint round-trip test if you touch checkpoints.

---

## 12. What a coding agent must not do

- Do not add domain words to `dlef/`.
- Do not copy `dlef/` into a project template.
- Do not write a bare training loop outside `Runner`/`TrainingPolicy`.
- Do not write `runs/` / `manifest.json` by hand.
- Do not edit completed metrics/manifests/eval records.
- Do not delete runs/sweeps without `dlef gc`.
- Do not add a candidate or claim, or change its status, without the owner's
  recorded approval (`approved_by`); agents propose, the owner approves.
- Do not tune on test; do not report a single lucky seed as the result.
- Do not make W&B/MLflow/TensorBoard the only record.
- Do not store secrets in config or logs.
- Do not commit dataset bytes or absolute data paths; use `DLEF_DATA_ROOT`.
- Do not duplicate dataset bytes per split; store one curated copy + membership.
- Do not edit a frozen benchmark or run test eval without one.
- Do not compare numbers across different `benchmark_id`s.
- Do not change a contract without updating tests and the design doc.

---

## 13. Definition of done

A project task is done when:

1. `input/configs/*.yaml` is typed, strict, and validated.
2. `DataSpec` exists; one batch is validated; split provenance is recorded.
3. Model/loss/metric contracts are implemented; loss terms are named.
4. `tests/` smoke test passes on tiny data.
5. `core/commands/train.py` produces a run with manifest, resolved config, metrics,
   checkpoint.
6. `core/commands/eval.py` produces an eval record bound to a checkpoint digest.
7. Sweep (if used) produces one run per trial and a sweep record.
8. A claim (if reported) resolves to eval → checkpoint → run.
9. `dlef gc` dry-run shows only intended deletions.
10. No core changes were needed, or core changes have tests + docs.

---

## 14. Where to look next

- `docs/TUTORIAL.md` — step-by-step: copy template → train → eval → sweep → report → gc.
- `REPORT.md` — the big picture and verified results.
- `README.md` — quickstart and commands.
- `init_dlef.py` — one-file project bootstrap (installs core, runs `dlef init`).
- `templates/research-project/AGENTS.md` — project-local rules.
- `templates/research-project/TUTORIAL.md` — project-local runbook (copied with the template).
- `templates/research-project/PROJECT.yaml` — stable project brief template (question/data/split/benchmark).
- `templates/research-project/STATE.md` — current-project snapshot template (read + update).
- `templates/research-project/DECISIONS.md` — append-only decision log template.
- `docs/design/contracts-v0.md` — contract map and invariants.
- `docs/adr/0001-thin-experiment-os.md` — why thin, domain-agnostic core.
- `docs/adr/0002-template-imports-core.md` — why the template does not vendor core.
- `docs/adr/0003-benchmark-identity.md` — why test set + metric protocol are a frozen benchmark.
- `docs/adr/0004-selection-vs-early-stopping.md` — why selection and early stopping are separate.
- `docs/adr/0005-model-variants-over-flags.md` — why a topology change needs a new model name, and why structure is fingerprinted.
- `docs/adr/0006-candidates-between-runs-and-claims.md` — why the shortlist is a separate layer, and why it is gc-protected.
- `docs/adr/0007-remove-artifact-store.md` — why all files live in the run directory and the artifact store was removed.
- `docs/adr/0010-output-provenance-classes.md` — why output is organized by provenance (recorded / judged / rendered / scratch) with a generated INDEX as the front door.
- `docs/adr/0011-owner-approved-registries.md` — why candidates and claims require the owner's recorded approval.
- `docs/adr/0012-close-provenance-gaps.md` — eval parent links, env dependency facts, dirty-tree fingerprints, predictions, weights/dataset card enforcement, digest lookup.
- `docs/adr/0013-experiment-ids.md` — append-only numeric experiment ids for short human/agent references.
- `docs/adr/0014-data-identity-and-card-verification.md` — hashed DataSpec identity, `data_digests`/`data_spec.json`, fail-fast dataset card verification.
- `docs/adr/0015-split-versions-and-dataset-tool.md` — content-addressed split versions (`data.split_version`) and the `datasets.py` lifecycle tool.
- `docs/adr/0016-benchmark-source-digests.md` — `benchmark_id` pins eval transform/metric implementation source digests.
- `examples/torch_regression/` — a complete torch + sweep example.

If a requirement is genuinely ambiguous, ask the human once, then follow the
rules above. Do not invent a new framework layer for a project-specific need.
