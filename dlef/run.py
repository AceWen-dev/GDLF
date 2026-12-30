"""Run identity and the local run store.

The Run Store is the source of truth. A tracker, if any, is only an index.
All run files (checkpoints, eval records, predictions) live inside the run
directory; there is no second artifact copy.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_version(cwd: str | Path | None = None) -> str:
    """Return ``<short-sha>[-dirty]`` or ``no-git``."""

    cwd = Path(cwd or Path.cwd())
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if not commit:
            return "no-git"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        return f"{commit}{'-dirty' if dirty else ''}"
    except Exception:  # noqa: BLE001 - code version must not block a run
        return "no-git"


def env_snapshot(extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Base environment record; adapters may add dependency versions via ``extra``."""

    snapshot: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "cwd": os.getcwd(),
    }
    snapshot.update(dict(extra or {}))
    return snapshot


def git_dirty_state(cwd: str | Path | None = None) -> dict[str, Any]:
    """Fingerprint the uncommitted changes, without storing the diff itself.

    ``diff_sha256`` hashes ``git status --porcelain`` + ``git diff HEAD``, so
    two dirty runs can be checked for "same working tree?". It is ``None``
    when the tree is clean, and the whole record is ``dirty=None`` without git.
    """

    cwd = Path(cwd or Path.cwd())
    empty = {"dirty": None, "diff_sha256": None, "diff_bytes": 0, "untracked": 0}
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return empty
    if status.returncode != 0:
        return empty
    lines = [line for line in status.stdout.splitlines() if line.strip()]
    if not lines:
        return {"dirty": False, "diff_sha256": None, "diff_bytes": 0, "untracked": 0}
    diff = subprocess.run(
        ["git", "diff", "HEAD"],
        cwd=cwd,
        capture_output=True,
        check=False,
    ).stdout
    blob = ("\n".join(lines) + "\n--\n").encode("utf-8", "replace") + diff
    untracked = sum(1 for line in lines if line.startswith("??"))
    return {
        "dirty": True,
        "diff_sha256": hashlib.sha256(blob).hexdigest(),
        "diff_bytes": len(diff),
        "untracked": untracked,
    }


@dataclass
class RunManifest:
    run_id: str
    project: str
    experiment: str
    config_digest: str
    code_version: str
    env: Mapping[str, Any]
    seed: int
    data_versions: Mapping[str, str] = field(default_factory=dict)
    # role -> content digest of the DataSpec actually loaded (version strings can
    # be reused; this hash cannot). Empty for runs that predate the field.
    data_digests: Mapping[str, str] = field(default_factory=dict)
    status: str = "running"
    # Legacy field from the removed artifact store. It is accepted when reading
    # old manifests but never written again; files live in the run directory.
    artifacts: Mapping[str, str] = field(default_factory=dict)
    started_at: str = field(default_factory=utc_now)
    ended_at: str | None = None
    parent_run_id: str | None = None
    tags: Mapping[str, str] = field(default_factory=dict)
    error: str | None = None
    config_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("artifacts", None)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunManifest":
        data = dict(payload)
        data.pop("artifacts", None)
        return cls(**data)


class ArtifactStore:
    """Deprecated compatibility shim; the artifact store was removed.

    Checkpoints, eval records and other files live in the run directory.
    This class stays importable so older project wiring keeps working; it
    never writes a second copy.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def put(self, path: str | Path, name: str | None = None) -> str:
        raise RuntimeError(
            "artifact store was removed; keep files in the run directory"
        )


class Run:
    """A single immutable run directory."""

    def __init__(self, directory: Path, manifest: RunManifest) -> None:
        self.directory = Path(directory)
        self.manifest = manifest
        self.directory.mkdir(parents=True, exist_ok=True)

    @property
    def dir(self) -> Path:
        return self.directory

    @property
    def run_id(self) -> str:
        return self.manifest.run_id

    @property
    def manifest_path(self) -> Path:
        return self.directory / "manifest.json"

    @property
    def metrics_path(self) -> Path:
        return self.directory / "metrics.jsonl"

    @property
    def config_path(self) -> Path:
        return self.directory / "config.resolved.json"

    @property
    def checkpoint_path(self) -> Path:
        candidates = sorted(
            (self.directory / "checkpoints").glob("last.*"),
            key=lambda path: path.stat().st_mtime,
        )
        return candidates[-1] if candidates else self.directory / "checkpoints" / "last.json"

    @property
    def best_checkpoint_path(self) -> Path:
        """首选 checkpoint，**EMA 优先**（D-0024）。

        顺序：final_ema（训练末轮 EMA）→ best_ema（按 ema/ 指标选）→ best（原始权重）。
        没有 EMA 产物的实验自动回落到 best.pt，对旧 run 完全兼容。
        """
        root = self.directory / "checkpoints"
        for stem in ("final_ema", "best_ema", "best"):
            candidates = sorted(
                (p for p in root.glob(f"{stem}.*") if p.stem == stem),
                key=lambda p: p.stat().st_mtime,
            )
            if candidates:
                return candidates[-1]
        return root / "best.json"

    def checkpoint_path_for(self, policy: str) -> Path:
        """Return the checkpoint path requested by ``selection.checkpoint``.

        The path may not exist if the policy was not produced by this run; the
        caller should fall back to another available checkpoint.
        """
        stems = {
            "best_raw": "best",
            "best_ema": "best_ema",
            "final_ema": "final_ema",
            "last": "last",
        }
        if policy not in stems:
            raise ValueError(
                f"unknown checkpoint policy {policy!r}; "
                f"expected one of {sorted(stems)}"
            )
        stem = stems[policy]
        candidates = sorted(
            (p for p in (self.directory / "checkpoints").glob(f"{stem}.*") if p.stem == stem),
            key=lambda path: path.stat().st_mtime,
        )
        return candidates[-1] if candidates else self.directory / "checkpoints" / f"{stem}.json"

    @property
    def log_path(self) -> Path:
        return self.directory / "logs" / "train.log"

    def log(self, message: str) -> None:
        """Append readable, timestamped lines to this run's training log."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%m/%d %H:%M:%S")
        lines = str(message).splitlines() or [""]
        with self.log_path.open("a", encoding="utf-8") as handle:
            for line in lines:
                handle.write(f"{timestamp} - dlef - INFO - {line}\n")

    def write_manifest(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(self.manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def log_metrics(self, record: Mapping[str, Any]) -> None:
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(record), ensure_ascii=False, default=str) + "\n")

    def read_metrics(self) -> list[dict[str, Any]]:
        """Read ``metrics.jsonl``; malformed lines are skipped, not fatal."""

        if not self.metrics_path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for line in self.metrics_path.read_text(encoding="utf-8").splitlines():
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                records.append(payload)
        return records

    def latest_metrics(self, phase: str = "val") -> dict[str, Any]:
        """Return the latest metrics record for ``phase`` (empty if absent)."""

        for record in reversed(self.read_metrics()):
            if record.get("phase", "") == phase:
                return dict(record)
        return {}

    def save_json(self, relative_path: str, payload: Any) -> Path:
        if dataclasses.is_dataclass(payload):
            payload = dataclasses.asdict(payload)
        path = self.directory / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        return path

    def finalize(self, status: str = "completed", *, error: str | None = None) -> None:
        if status not in {"completed", "failed", "killed"}:
            raise ValueError(f"invalid final status: {status}")
        self.manifest.status = status
        self.manifest.ended_at = utc_now()
        self.manifest.error = error
        self.write_manifest()

    def size_bytes(self) -> int:
        return sum(path.stat().st_size for path in self.directory.rglob("*") if path.is_file())

    def eval_paths(self) -> list[Path]:
        return sorted((self.directory / "evals").glob("*.json"))

    def __repr__(self) -> str:
        return f"Run({self.run_id!r}, status={self.manifest.status!r})"


class RunStore:
    """Local-first run store: ``<root>/<project>/<experiment>/<run_id>/``."""

    MANIFEST = "manifest.json"

    def __init__(
        self,
        root: str | Path,
        artifact_store: ArtifactStore | None = None,
        code_root: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        # Kept only so older project wiring keeps working; nothing writes here.
        self.artifact_store = artifact_store
        self.code_root = Path(code_root) if code_root is not None else Path.cwd()

    def create(
        self,
        *,
        project: str,
        experiment: str,
        config_digest: str,
        seed: int,
        data_versions: Mapping[str, str] | None = None,
        data_digests: Mapping[str, str] | None = None,
        tags: Mapping[str, str] | None = None,
        parent_run_id: str | None = None,
        config_source: str = "",
        env_extra: Mapping[str, Any] | None = None,
    ) -> Run:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_id = f"{timestamp}_{config_digest[:8]}_s{seed}_{uuid.uuid4().hex[:6]}"
        directory = self.root / _safe(project) / _safe(experiment) / run_id
        manifest = RunManifest(
            run_id=run_id,
            project=project,
            experiment=experiment,
            config_digest=config_digest,
            code_version=git_version(self.code_root),
            env={**env_snapshot(env_extra), "git_dirty": git_dirty_state(self.code_root)},
            seed=seed,
            data_versions=dict(data_versions or {}),
            data_digests=dict(data_digests or {}),
            tags=dict(tags or {}),
            parent_run_id=parent_run_id,
            config_source=config_source,
        )
        run = Run(directory, manifest)
        run.write_manifest()
        return run

    def open(self, path: str | Path) -> Run:
        directory = Path(path)
        if directory.name == self.MANIFEST:
            directory = directory.parent
        manifest_path = directory / self.MANIFEST
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        return Run(directory, RunManifest.from_dict(payload))

    def iter_runs(self) -> list[Run]:
        return [self.open(path) for path in sorted(self.root.rglob(self.MANIFEST))]

    def iter_evals(self) -> list[tuple[Run, Any]]:
        from .eval import EvalRecord

        results: list[tuple[Run, EvalRecord]] = []
        for run in self.iter_runs():
            for path in run.eval_paths():
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    record = EvalRecord.from_dict(payload)
                except (OSError, ValueError, TypeError):
                    continue
                results.append((run, record))
        return results

    def find_eval(self, eval_id: str) -> tuple[Run, Any] | None:
        for run, record in self.iter_evals():
            if record.eval_id == eval_id:
                return run, record
        return None

    def list(
        self,
        *,
        project: str | None = None,
        experiment: str | None = None,
    ) -> list[RunManifest]:
        manifests: list[RunManifest] = []
        for run in self.iter_runs():
            manifest = run.manifest
            if project is not None and manifest.project != project:
                continue
            if experiment is not None and manifest.experiment != experiment:
                continue
            manifests.append(manifest)
        return manifests


def _safe(name: str) -> str:
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"invalid path segment: {name!r}")
    return name
