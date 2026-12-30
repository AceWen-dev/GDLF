"""Print a run card: manifest + resolved config + benchmark + source files.

This is the fast path from a run id to "what data/model/loss/metrics did this
run use, and where is the source?". It reads only the run directory and the
project conventions; it does not guess from logs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.tools._bootstrap import ensure_core  # noqa: E402

ensure_core()

from dlef.eval import EvalRecord  # noqa: E402
from dlef.run import Run, RunStore  # noqa: E402
from core.experiments import ExperimentError, ExperimentRegistry  # noqa: E402


def _experiment_id(run: Run) -> str:
    tag = run.manifest.tags.get("experiment_id")
    if tag:
        return str(tag)
    try:
        entry = ExperimentRegistry().by_name(run.manifest.experiment)
    except ExperimentError:
        return ""
    return str(entry.id) if entry is not None else ""


def _find_run(root: Path, selector: str) -> Run:
    candidate = Path(selector)
    if candidate.exists():
        return RunStore(root).open(candidate)

    store = RunStore(root)
    for run in store.iter_runs():
        if run.run_id == selector or run.dir.name == selector:
            return run
    raise SystemExit(f"run not found: {selector} (under {root})")


def _load_config(run: Run) -> dict[str, Any]:
    if not run.config_path.is_file():
        return {}
    return json.loads(run.config_path.read_text(encoding="utf-8"))


def _eval_records(run: Run) -> list[EvalRecord]:
    records: list[EvalRecord] = []
    for path in run.eval_paths():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            records.append(EvalRecord.from_dict(payload))
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return records


def _source(relative: str) -> str:
    path = ROOT / relative
    suffix = "" if path.exists() else "  (not found)"
    return f"{relative}{suffix}"


def _structure(run: Run) -> dict[str, Any]:
    """The recorded structure fingerprint, or {} for runs that predate it."""

    path = run.directory / "model_structure.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _print_source(label: str, relative: str) -> None:
    print(f"  {label}: {_source(relative)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs",
        default=str(Path(os.environ.get("DLEF_OUTPUT_ROOT", str(ROOT / "output"))) / "runs"),
    )
    parser.add_argument("--run", required=True, help="run id or run directory")
    args = parser.parse_args()

    run = _find_run(Path(args.runs), args.run)
    config = _load_config(run)
    data = config.get("data", {})
    model = config.get("model", {})
    loss = config.get("loss", {})
    optim = config.get("optim", {})
    scheduler = config.get("scheduler", {})
    benchmark = config.get("benchmark", {})
    metrics = config.get("metrics", [])

    print(f"run: {run.run_id}")
    print(f"status: {run.manifest.status}")
    print(f"project/experiment: {run.manifest.project} / {run.manifest.experiment}")
    exp_id = _experiment_id(run)
    if exp_id:
        print(f"experiment_id: #{exp_id}")
    print(f"seed: {run.manifest.seed}")
    print(f"code_version: {run.manifest.code_version}")
    if run.manifest.parent_run_id:
        print(f"parent_run: {run.manifest.parent_run_id}")
    print(f"config_digest: {run.manifest.config_digest}")
    print(f"config_source: {run.manifest.config_source or run.config_path}")
    print(f"config_resolved: {run.config_path}")
    print()

    print("data:")
    for key in ("name", "version", "seed", "split", "train_transform", "eval_transform"):
        print(f"  {key}: {data.get(key, '')}")
    print(f"  manifest data_versions: {dict(run.manifest.data_versions)}")
    print(f"  manifest data_digests: {dict(run.manifest.data_digests)}")
    _print_source(
        "dataset_source",
        f"core/data/datasets/{data.get('name', '<name>')}.py",
    )
    _print_source("split_source", "core/data/splits.py")
    for key in ("train_transform", "eval_transform"):
        _print_source(
            f"{key}_source",
            f"core/data/transforms/{data.get(key, '<name>')}.py",
        )
    _print_source("benchmark_source", "core/data/benchmark.py")
    print()

    print("training:")
    for key in ("seed", "epochs", "max_steps", "log_every", "checkpoint_every"):
        print(f"  {key}: {config.get(key, '')}")
    print(f"  batch_size: {data.get('batch_size', '')}")
    for key in ("amp", "grad_accum_steps", "grad_clip"):
        print(f"  {key}: {config.get(key, '')}")
    print(f"  early_stopping: {config.get('early_stopping', {})}")
    print()

    print("components:")
    print(f"  model: {model.get('name', '')} {model}")
    _print_source(
        "model_source", f"core/models/{model.get('name', '<name>')}.py"
    )
    structure = _structure(run)
    if structure:
        # The config above says what was asked for; this says what was built.
        # A shared config_digest with a differing struct# means the model code
        # changed in place, so those runs are not comparable.
        print(
            f"  model_structure: struct#{str(structure.get('digest', ''))[:12]} "
            f"topo#{str(structure.get('topology_digest', ''))[:12]} "
            f"layers={structure.get('n_layers')} "
            f"params={structure.get('n_params')} "
            f"trainable={structure.get('n_trainable')}"
        )
        print(f"    record: {run.directory / 'model_structure.json'}")
    else:
        print("  model_structure: (none recorded)")
    print(f"  loss: {loss.get('name', '')} {loss}")
    _print_source("loss_source", f"core/losses/{loss.get('name', '<name>')}.py")
    print(f"  optimizer: {optim.get('name', '')} {optim}")
    _print_source(
        "optimizer_source",
        f"core/optimizers/{optim.get('name', '<name>')}.py",
    )
    print(f"  scheduler: {scheduler.get('name', '')} {scheduler}")
    _print_source(
        "scheduler_source",
        f"core/schedulers/{scheduler.get('name', '<name>')}.py",
    )
    print(f"  metrics: {list(metrics)}")
    for name in metrics:
        _print_source(f"metric_source[{name}]", f"core/metrics/{name}.py")
    print(f"  benchmark: {benchmark}")
    print()

    records = _eval_records(run)
    print("evals:")
    if not records:
        print("  (none)")
    for record in records:
        print(
            f"  {record.eval_id}: split={record.split} "
            f"benchmark={record.benchmark_id or '-'} "
            f"test_set={record.test_set_id or '-'} "
            f"metrics={dict(record.metrics)} test_access={record.test_access}"
        )
        if record.predictions:
            print(f"    predictions: {run.directory / record.predictions}")
    print()

    print("files:")
    checkpoint = run.checkpoint_path
    if checkpoint.is_file():
        print(f"  checkpoint: {checkpoint}")
    else:
        print("  checkpoint: (none)")
    digests = run.directory / "checkpoints" / "digests.json"
    if digests.is_file():
        print(f"  checkpoint_digests: {digests}")
    data_spec = run.directory / "data_spec.json"
    if data_spec.is_file():
        print(f"  data_spec: {data_spec}")
    if run.log_path.is_file():
        print(f"  training_log: {run.log_path}")
    else:
        print("  training_log: (none)")
    print(f"  evals_dir: {run.directory / 'evals'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
