"""Append-only experiment registry: short numeric ids for long experiment names.

The owner says "experiment 3"; an agent resolves it to the full name without
typing it. Numbers are allocated once (max + 1), never reused and never
renumbered. The registry file (``input/experiments.yaml``) is the authority for
the mapping; new runs also record the id as a manifest tag
(``experiment_id``) so the historical record keeps the number even if the
registry later archives the entry.

This module is project-level (not DLEF core): the file format and the workflow
belong to the research project.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "input" / "experiments.yaml"

STATUSES = ("active", "archived")


class ExperimentError(ValueError):
    pass


@dataclass
class Experiment:
    id: int
    name: str
    status: str = "active"
    created: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def directory_name(self) -> str:
        """Config directory name: zero-padded id keeps lexicographic order."""

        return f"{self.id:04d}-{self.name}"


class ExperimentRegistry:
    """One append-only YAML file: ``experiments: [{id, name, status, ...}]``."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_PATH

    def load(self) -> list[Experiment]:
        if not self.path.is_file():
            return []
        try:
            payload = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ExperimentError(f"cannot read {self.path}: {exc}") from exc
        raw = payload.get("experiments", []) if isinstance(payload, dict) else []
        if not isinstance(raw, list):
            raise ExperimentError(f"{self.path}: 'experiments' must be a list")
        entries: list[Experiment] = []
        for item in raw:
            if not isinstance(item, dict):
                raise ExperimentError(f"{self.path}: every entry must be a mapping")
            try:
                entry = Experiment(
                    id=int(item["id"]),
                    name=str(item["name"]),
                    status=str(item.get("status", "active")),
                    created=str(item.get("created", "")),
                    note=str(item.get("note", "")),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ExperimentError(f"{self.path}: invalid entry {item!r}") from exc
            entries.append(entry)
        self._validate(entries)
        return entries

    def save(self, entries: Iterable[Experiment]) -> None:
        ordered = sorted(entries, key=lambda entry: entry.id)
        self._validate(ordered)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"experiments": [entry.to_dict() for entry in ordered]}
        self.path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    def by_id(self, experiment_id: int) -> Experiment | None:
        return next((entry for entry in self.load() if entry.id == experiment_id), None)

    def by_name(self, name: str) -> Experiment | None:
        return next((entry for entry in self.load() if entry.name == name), None)

    def next_id(self) -> int:
        entries = self.load()
        return max((entry.id for entry in entries), default=0) + 1

    def add(
        self,
        name: str,
        *,
        note: str = "",
        status: str = "active",
    ) -> Experiment:
        name = name.strip()
        if not name or "/" in name or "\\" in name:
            raise ExperimentError(f"invalid experiment name: {name!r}")
        entries = self.load()
        existing = next((entry for entry in entries if entry.name == name), None)
        if existing is not None:
            raise ExperimentError(
                f"experiment already registered: {name} (#{existing.id})"
            )
        entry = Experiment(
            id=self.next_id(),
            name=name,
            status=status,
            created=date.today().isoformat(),
            note=note,
        )
        entries.append(entry)
        self.save(entries)
        return entry

    def resolve(self, selector: str) -> Experiment:
        """Resolve ``3``, ``#3`` or a full experiment name."""

        text = str(selector).strip()
        if not text:
            raise ExperimentError("empty experiment selector")
        if text.startswith("#"):
            text = text[1:]
        if text.isdigit():
            entry = self.by_id(int(text))
            if entry is None:
                raise ExperimentError(f"no experiment with id #{text}")
            return entry
        entry = self.by_name(text)
        if entry is None:
            raise ExperimentError(f"experiment not registered: {text}")
        return entry

    @staticmethod
    def _validate(entries: Iterable[Experiment]) -> None:
        ids: set[int] = set()
        names: set[str] = set()
        for entry in entries:
            if entry.id <= 0:
                raise ExperimentError(f"experiment id must be positive: {entry.id}")
            if entry.id in ids:
                raise ExperimentError(f"duplicate experiment id: {entry.id}")
            if not entry.name:
                raise ExperimentError(f"experiment #{entry.id} has an empty name")
            if entry.name in names:
                raise ExperimentError(f"duplicate experiment name: {entry.name}")
            if entry.status not in STATUSES:
                raise ExperimentError(
                    f"experiment {entry.name}: invalid status {entry.status!r}; "
                    f"expected one of {list(STATUSES)}"
                )
            ids.add(entry.id)
            names.add(entry.name)
