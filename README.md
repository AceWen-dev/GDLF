# GDLF / DLEF

General deep learning experiment framework. The Python package is `dlef`.

DLEF is domain-agnostic: it owns contracts, run records, evaluation, sweeps and
reports; training stacks live in adapters.

**Tutorial:** [`docs/TUTORIAL.md`](docs/TUTORIAL.md) (framework runbook; not copied into projects). **Final report:** [`REPORT.md`](REPORT.md). **Agent guide:** [`AGENTS.md`](AGENTS.md).

**One-file bootstrap:** [`init_dlef.py`](init_dlef.py) — run `python init_dlef.py` on any machine with Python 3.10+.

> **Hard rule:** the core never contains domain words.
> image / text / audio / video, bbox / depth / mm, classification / detection /
> segmentation, RL / LLM, case / lesion — all of these belong in adapters or
> examples, never in `dlef/`.

## What this is

A thin experiment OS skeleton:

- **Contracts**: Data, Model, Loss, Optimizer, Scheduler, Callback, Metric, Task/Runner, TrainingPolicy.
- **Services**: Config, Run, Eval, Sweep, Retention, CLI/Launcher, Registry.
- **Invariants**: one run = one resolved config × one seed; manifest before the
  first step; named loss terms; eval as a separate run; resumable checkpoints;
  local-first run store; tracker optional.

The core has **zero runtime dependencies**. The toy example uses only the
standard library.

## Layout

```text
dlef/
  contracts.py     # Protocol + dataclass contracts
  config.py        # typed schema, strict loader, digest
  registry.py      # name/class_path -> implementation
  run.py           # manifest, run store (all files live in the run directory)
  eval.py          # EvalSpec / EvalRecord
  benchmark.py     # test set + metric protocol -> benchmark id
  candidates.py    # Candidate / CandidateStore: shortlist between runs and claims
  claim.py         # Claim / ClaimStore / TestAccessLog
  runner.py        # minimal train/eval loop
  seed.py          # seed + capture/restore Python/NumPy/Torch RNG
  policy.py        # TrainingPolicy: AMP / accumulation / clipping / DDP seam
  checkpoint.py    # CheckpointCodec: JSON default, binary adapters
  sweep.py         # SweepSpec, trials, local GPU-aware queue
  retention.py     # reference-checked retention / gc
  report.py        # comparison table, shortlist, claim report
  cli.py           # init / doctor / compare / report / gc
  _template_data.py # embedded template for wheel installs (generated)
  launcher.py      # local launcher stub
adapters/torch/    # optional PyTorch adapter (not imported by core)
examples/toy/      # synthetic linear regression; proves the chain
examples/torch_regression/  # synthetic tensor example via the adapter
templates/research-project/ # copyable project skeleton; imports dlef, does not vendor it
init_dlef.py       # one-file bootstrap (installs dlef, then runs dlef init)
tools/             # framework maintenance scripts (template embedding)
tests/             # unittest suite (works with pytest too)
docs/              # ADR, contract draft
AGENTS.md          # agent guide: project setup, file placement, experiment rules
REPORT.md          # final report
```

## Quick start

```bash
python -m unittest discover -s tests -v
python examples/toy/run.py
python examples/toy/sweep.py
python -m dlef.cli doctor

# optional torch adapter
pip install -e .[torch]
python examples/torch_regression/run.py

# project template smoke test
make template-smoke
```

## One-file project bootstrap

On a new machine with Python 3.10+:

```bash
python init_dlef.py
```

It prompts for the destination and project id, installs the `dlef` core (from
the local source if run inside the DLEF repo, otherwise from `--repo`), then
runs `dlef init`.

Non-interactive:

```bash
python init_dlef.py ~/code/my-project --project my-project
```

Options: `--source /path/to/DLEF`, `--repo <git-url>`, `--ref main`,
`--install-project`, `--yes`, `--no-git`.

Package route:

```bash
pip install git+https://github.com/AceWen-dev/GDLF.git
dlef init ~/code/my-project --project my-project
```

The wheel embeds the template, so `dlef init` works without a DLEF checkout.
Build an offline wheel with `make wheel`; after publishing to PyPI it is just
`pip install dlef`. If the repository is private, use `git+ssh://...` or
`--source`.

The toy walks:

```text
Config -> Run -> Eval -> Compare
```

and writes:

```text
examples/toy/output/
  runs/<project>/<experiment>/<run_id>/
    manifest.json
    metrics.jsonl
    checkpoints/last.*      # .json by default, .pt with the torch codec
    checkpoints/best.*      # best early-stopping checkpoint, when enabled
    evals/<eval_id>.json
  comparison.md
```

## What the toy proves

- The core is domain-agnostic: a batch is an opaque mapping.
- Config is typed, strict, resolved, hashed, and dumped into the run directory.
- The manifest is written before the first step; status is explicit.
- The manifest `env` records the interpreter/platform, adapter-declared
  dependency versions (torch/cuda via `Runner(env_extra=...)`), and a sha256
  fingerprint of uncommitted git changes — two `-dirty` runs can be compared.
- Experiments carry append-only numeric ids in `input/experiments.yaml`;
  `experiments.py resolve 3` turns the owner's "experiment 3" into the full
  name, and runs record the id as a tag.
- Every checkpoint save maintains `checkpoints/digests.json`, so
  "which weights produced this number" is `digests.py --find <prefix>`, not a
  re-hash of the store.
- Eval runs link back to their training run (`parent_run_id`) and, with
  `save_predictions`, write per-batch predictions into the eval run.
- Each run keeps `metrics.jsonl` plus a human-readable `logs/train.log`; sweep
  child stdout/stderr is captured in the sweep trial log.
- `dlef.seed.seed_everything` seeds Python, NumPy and Torch (including CUDA)
  when installed; entry points call it before building data/models, and the
  Runner calls it again before training.
- Loss terms are named and logged.
- Eval is a separate record linked to a checkpoint digest.
- `compare` reads eval records, not hand-copied numbers.
- Checkpoints round-trip model/optimizer/RNG state, including Python, NumPy,
  Torch and CUDA RNGs when those libraries are present.
- The Runner supports epoch-based or step-limited training (`epochs`, `max_steps`)
  and configurable early stopping on a validation metric. When early stopping is
  enabled, the best-scoring checkpoint is kept as `checkpoints/best.*`; `last.*`
  remains the final epoch.
- Callbacks and step/epoch schedulers are lifecycle-tested.
- Grid/random sweeps run one trial per run, with a local GPU-aware queue.
- A failed trial is recorded as `failed` without killing the sweep.
- Retention plans protect lineage, sweep references, candidates and claims;
  deletion is dry-run by default and reference-checked.
- The optional torch adapter implements the same contracts against real tensors,
  with a binary checkpoint codec; the core never imports torch.
- The training policy seam supports AMP, gradient accumulation, clipping and
  optional DDP without teaching the core about torch.
- Test-split evaluations are counted per test set; claims link reported numbers
  to eval records and surface test reuse as `WARN`.
- A benchmark pins test membership + labels + eval transform + metric protocol;
  different `benchmark_id`s are reported as not directly comparable.
- Config is the single declaration of choices; the manifest records config
  digest, original config source and code version. The template's
  `core/tools/runs.py` is the experiment-level index; `run_info.py` resolves a
  run's config to its source files.
- Every run also records a structure fingerprint (`model_structure.json`), so a
  run card answers "which network was built", not just "which config was
  declared". `core/tools/variants.py` counts declared and observed variants and
  flags in-place model edits: one config digest mapping to two structure
  digests.

It does **not** prove a good model, a real dataset pipeline, or distributed
training. Those are adapter concerns.

## Sweep (one trial = one run)

```python
from dlef.sweep import Choice, LocalSweep, SweepSpec, SweepStore

spec = SweepSpec(
    name="lr-batch",
    params={"lr": Choice((1e-3, 3e-4)), "batch_size": Choice((32, 64))},
    method="grid",
)
record = LocalSweep(
    SweepStore("output/sweeps"),
    gpu_ids=(0, 1),
    max_parallel=2,
).run(spec, trial_fn)
```

`trial_fn(trial, context)` builds the Task/Dataset from `trial.params` and
`context.gpu_ids`, runs `Runner.fit`, and returns `TrialResult`.

Two backends:

- `LocalSweep` + `LocalQueue`: thread-based, in-process `trial_fn`; good for
  the stdlib toy and lightweight tasks.
- `SubprocessSweep` + `SubprocessQueue`: one subprocess per trial,
  `CUDA_VISIBLE_DEVICES` isolation, captured logs, timeout support.

```python
from dlef.sweep import SubprocessSweep, TrialCommand, SweepStore

def command_fn(trial, context):
    return TrialCommand(
        argv=[sys.executable, "train.py", "--config", trial.params["config"]],
        cwd="/path/to/project",
    )

record = SubprocessSweep(
    SweepStore("output/sweeps"),
    gpu_ids=(0, 1),
    max_parallel=2,
).run(spec, command_fn)
```

The child receives:

```text
CUDA_VISIBLE_DEVICES
DLEF_SWEEP_ID
DLEF_TRIAL_ID
DLEF_TRIAL_INDEX
DLEF_GPU_IDS
DLEF_TRIAL_RESULT   # absolute path; write TrialResult.to_dict() JSON here
```

Logs go to `sweeps/<sweep_id>/trials/<trial_id>.log`; result files go next to
them. If the child writes no result file, exit code 0 means `completed` and a
non-zero exit means `failed`.

Run the torch subprocess demo:

```bash
python examples/torch_regression/sweep.py
```

## Retention / gc

```bash
python -m dlef.cli gc \
  --runs runs --sweeps sweeps \
  --keep-last 3 --keep-best 1 --metric-key val_loss \
  --keep-tag reported --keep-tag baseline \
  --sweep-ttl-days 30
```

Default is a dry-run; pass `--apply` to delete. Tag runs at launch
(`train.py ... --tag baseline`) so `--keep-tag` can protect them.
`--sweep-ttl-days` also removes expired sweep records whose runs are no longer
kept. The plan protects:

- last N per experiment;
- best N by an eval metric;
- every Nth run;
- runs with protected tags/status;
- parents of kept runs;
- runs referenced by sweeps (unless `--no-protect-sweep-runs`);
- runs referenced by active candidates and claims.

The plan is printed before anything is deleted. `--verbose` shows kept items too.

## Optional PyTorch adapter

`adapters/torch/` implements:

- `TorchDataLoader` — `DataLoader` → core `Dataset` (iterable of batches).
- `TorchModel` — `nn.Module` + explicit `forward_fn` → `ModelOutput`.
- `TorchLoss` — callable → `LossOutput`.
- `TorchOptimizer` / `TorchScheduler` — standard PyTorch wrappers.
- `TorchMetric` — accumulate predictions/targets → `MetricResult`.
- `TorchTask` — supervised-style Task; moves the batch to a device.
- `TorchTrainingPolicy` — AMP (`autocast` + `GradScaler`), gradient
  accumulation, gradient clipping, optional DDP.
- `TorchCheckpointCodec` — `torch.save`/`torch.load` for the core `Checkpoint`.

The core has no torch import. Tests skip when torch is absent; in an env with
torch, run the full suite.

## Training policy (AMP / accumulation / clipping / DDP)

The Runner delegates backward/step mechanics to a `TrainingPolicy`. The default
is a no-op; the torch adapter provides:

```python
from adapters.torch import TorchTrainingPolicy

policy = TorchTrainingPolicy(
    amp=True,
    grad_accum_steps=2,
    grad_clip=1.0,
    ddp=False,
)
runner = Runner(..., training_policy=policy)
```

DDP smoke test on CPU:

```bash
CUDA_VISIBLE_DEVICES="" python -m torch.distributed.run \
  --standalone --nproc_per_node=2 examples/torch_regression/run.py
```

Multi-GPU: `torchrun --nproc_per_node=N examples/torch_regression/run.py`.
Rank 0 writes the run, logs and checkpoint; other ranks train without writing.
DDP evaluation and distributed checkpoint resume are v0 gaps.

## Reproducibility / RNG

The run seed is applied, not only recorded. Entry points call
`seed_everything(config.schema.seed)` before constructing data and models:

```python
from dlef.seed import seed_everything

config = load_config(...)
seed_everything(config.schema.seed)
train_loader, val_loader = make_loaders(...)
task = build_task(...)
runner.fit(task, train_loader, val_loader, config)
```

`Runner.fit` calls it again before the first step, so direct `Runner` users get
deterministic training-time stochasticity even if they forget. To make model
initialization reproducible, call it *before* `build_task`; the Runner cannot
retroactively seed parameters that were already created.

Checkpoints store `capture_rng_state()` and `Runner.load_checkpoint` restores it
with `restore_rng_state()`. The snapshot includes Python, NumPy, Torch and CUDA
RNGs when available; absent libraries are skipped. `deterministic=True` is
available on `seed_everything` for cuDNN deterministic kernels.

## Project template

`templates/research-project/` is the copyable skeleton. Use `dlef init` to copy
**only its contents**; do not copy the DLEF repository. It imports `dlef`; it
does not vendor the core. The project is organized into three layers: `input/`
(configs and benchmarks), `core/` (project source), and `output/` (runs,
candidates, claims, reports).

```bash
pip install -e /path/to/DLEF
dlef init ~/my-experiment --project my-experiment
cd ~/my-experiment
pip install -e .
export DLEF_DATA_ROOT=/path/to/data
make test
```

Fill `PROJECT.yaml` / `STATE.md`, then run `make audit` and `make check` before
the first real baseline. The copied project includes `AGENTS.md` (rules),
`PROJECT.yaml` (brief), `STATE.md` (snapshot), `DECISIONS.md` (append-only log),
a configurable `output_root`, and an optional TensorBoard mirror. The framework
runbook stays in `docs/TUTORIAL.md` and is not copied into the project.
`make check` fails while the project still uses the synthetic placeholder. See
`templates/research-project/README.md` for the replace points and commands.

## Candidates / shortlist

Runs accumulate faster than reports. A `Candidate` is the triage layer between
the run store and claims: a named pointer to one or more runs, plus why it is
worth studying and what to inspect next. Candidates are compared on validation
metrics; test evaluation happens only after promotion.

Candidates and claims are **owner-approved registries**: the stores refuse
records without `approved_by`, and agents must propose and wait for the owner
instead of approving their own.

```python
from dlef.candidates import Candidate, CandidateStore

CandidateStore("output/candidates").add(
    Candidate(
        candidate_id="ranksim-g20",
        title="RankSim + log target, 3 seeds",
        run_ids=("run-1", "run-2", "run-3"),
        reason="best val worst-case score; verify the D cohort",
        next="inspect per-bin errors, then decide on test eval",
        metric="mae",
        approved_by="owner 2026-11-18: ranksim-g20 may enter the shortlist",
    )
)
```

The template ships `core/tools/candidates.py`:

```bash
python core/tools/candidates.py                 # active shortlist
python core/tools/candidates.py show <id>
python core/tools/candidates.py reject <id> --reason "..." --approved-by "owner: ..."
python core/tools/candidates.py promote <id> --claim <claim-id> --approved-by "owner: ..."
```

`candidate`/`promoted` runs are protected by `dlef gc`; `rejected`/`archived`
runs follow normal retention. The report renders the shortlist (with approvers)
above claims, and the template regenerates a one-glance `output/INDEX.md`:

```bash
python -m dlef.cli report --runs output/runs --claims output/claims \
  --candidates output/candidates --out output/reports/report.md
make index        # template tool: funnel + experiments + shortlist + claims
```

## Claims / report

A `Claim` links a reported number/table to one or more `EvalRecord`s, and
requires the owner's approval in `approved_by`.

```python
from dlef.claim import Claim, ClaimStore

ClaimStore("output/claims").add(
    Claim(
        claim_id="main-result",
        text="Our method improves the main metric",
        eval_ids=("eval-id-from-a-run",),
        metric="mae",
        benchmark_id="sha256:...",
        approved_by="owner 2026-11-18: ok to report",
    )
)
```

```bash
python -m dlef.cli report --runs output/runs --claims output/claims \
  --candidates output/candidates --out output/reports/report.md
```

Test-set access is logged under `runs/../test_access/`, keyed by `test_set_id`,
and shown as `test_access` in the report; access count > 1 is marked `WARN`.
Claims and comparison rows also carry the `benchmark_id`; rows from different
benchmarks are marked as not directly comparable. The report is file-based
Markdown; there is no web UI.

## What is intentionally missing

- Lightning / Accelerate adapters (the torch adapter is the reference).
- YAML configs — JSON works; YAML is optional via PyYAML.
- W&B / MLflow tracker adapters. The project template includes an optional
  TensorBoard mirror; the Run Store remains canonical.
- HPO adapters (Optuna / Ray Tune).
- Multi-rank DDP evaluation and distributed checkpoint resume.
- A full kill-resume test (checkpoint round-trip is covered).
- A hard claim policy (block vs warn) and a claim/report UI.

## Design docs

- `docs/design/contracts-v0.md` — contract map, invariants, boundaries.
- `docs/adr/0001-thin-experiment-os.md` — why a thin, domain-agnostic core.
- `docs/adr/0002-template-imports-core.md` — template imports the versioned core; no vendoring.
- `docs/adr/0003-benchmark-identity.md` — frozen benchmark: test set + metric protocol.
- `docs/adr/0004-selection-vs-early-stopping.md` — selection and early stopping are independent.
- `docs/adr/0005-model-variants-over-flags.md` — a topology change is a new model name, and runs record a structure fingerprint.
- `docs/adr/0006-candidates-between-runs-and-claims.md` — why the shortlist is a separate, gc-protected layer.
- `docs/adr/0007-remove-artifact-store.md` — why all files live in the run directory.
- `docs/adr/0010-output-provenance-classes.md` — output organized by provenance; INDEX.md as the generated front door.
- `docs/adr/0011-owner-approved-registries.md` — candidates and claims require the owner's recorded approval.
- `docs/adr/0012-close-provenance-gaps.md` — parent links, dependency env facts, dirty fingerprints, predictions, cards, digest lookup.
- `docs/adr/0013-experiment-ids.md` — append-only numeric experiment ids ("experiment 3").
- `docs/adr/0014-data-identity-and-card-verification.md` — hashed data identity and fail-fast dataset card verification.
- `docs/adr/0015-split-versions-and-dataset-tool.md` — content-addressed split versions and dataset version tooling.
- `docs/adr/0016-benchmark-source-digests.md` — evaluator source hashes inside `benchmark_id`.
