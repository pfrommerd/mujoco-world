"""Compile JSX robot worlds for the upstream MuJoCo Python bindings."""

from __future__ import annotations

import json
from _thread import LockType
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike, fspath
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import Literal, TypeAlias, TypedDict

import mujoco

from . import _native, obstore
from .obstore.store import ObjectStore
from .task import Rendering, Task

__all__ = [
    "AssetRepository",
    "Bundle",
    "CompiledWorld",
    "Parameter",
    "Task",
    "Rendering",
    "obstore",
]

ParameterValue: TypeAlias = str | float | bool
Source: TypeAlias = str | PathLike[str]


class _ParameterType(TypedDict):
    type: Literal["string", "number", "bool"]


class Parameter(_ParameterType, total=False):
    default: ParameterValue


@dataclass(frozen=True)
class CompiledWorld:
    """Standard MJCF plus the asset bytes required to load it."""

    xml: str
    assets: Mapping[str, bytes]
    parameters: Mapping[str, ParameterValue]
    exports: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    _task_json: str | None = field(default=None, repr=False)

    _task_model: mujoco.MjModel | None = field(default=None, init=False, repr=False, compare=False)
    _bound_task: Task | None = field(default=None, init=False, repr=False, compare=False)
    _task_lock: LockType = field(default_factory=Lock, init=False, repr=False, compare=False)

    @property
    def task(self) -> Task | None:
        """Task associated with this world’s MuJoCo model, if declared."""
        if self._task_json is None:
            return None
        model = self.model
        with self._task_lock:
            if self._bound_task is None:
                task = Task(model, json.loads(self._task_json), self.exports)
                object.__setattr__(self, "_bound_task", task)
            return self._bound_task

    @property
    def model(self) -> mujoco.MjModel:
        """Load the MuJoCo model, sharing it with the task when present."""
        if self._task_json is None:
            return self._new_model()
        with self._task_lock:
            if self._task_model is None:
                object.__setattr__(self, "_task_model", self._new_model())
            return self._task_model

    def _new_model(self) -> mujoco.MjModel:
        with mujoco.MjVfs() as vfs:
            vfs["model.xml"] = self.xml.encode()
            for name, data in self.assets.items():
                vfs[name] = data
            return mujoco.MjModel.from_xml_path("model.xml", vfs=vfs)

    def write(self, directory: Source, *, include_task: bool = False) -> Path:
        """Export to a new directory and return the path to model.xml.

        Include task declarations and exported names for browser resets and observations.
        """
        directory = Path(directory)
        directory.mkdir()
        created = []
        try:
            for name, data in self.assets.items():
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Invalid bundle path {name!r}")
                asset = directory / relative
                asset.parent.mkdir(parents=True, exist_ok=True)
                with asset.open("xb") as stream:
                    created.append(asset)
                    stream.write(data)
            model = directory / "model.xml"
            with model.open("xb") as stream:
                created.append(model)
                stream.write(self.xml.encode())
            if include_task and self._task_json is not None:
                metadata = directory / "task.json"
                with metadata.open("x", encoding="utf-8") as stream:
                    created.append(metadata)
                    json.dump({"task": json.loads(self._task_json), "exports": dict(self.exports)}, stream)
        except BaseException:
            for path in reversed(created):
                path.unlink()
            for path in sorted(directory.rglob("*"), key=lambda path: len(path.parts), reverse=True):
                if path.is_dir():
                    path.rmdir()
            directory.rmdir()
            raise
        return model


class Bundle:
    """A loaded world entry and its captured asset mounts."""

    def __init__(self, bundle: _native.Bundle) -> None:
        self._bundle = bundle

    @property
    def schema(self) -> dict[str, Parameter]:
        """Read the declared parameters without executing the world."""
        return json.loads(self._bundle.schema())

    def compile(
        self, *, seed: int = 0, parameters: Mapping[str, ParameterValue] | None = None
    ) -> CompiledWorld:
        """Evaluate the retained world entry and bundle its MJCF dependencies."""
        xml, assets, resolved, exports, task = self._bundle.compile(
            json.dumps(dict(parameters or {}), allow_nan=False), seed
        )
        return CompiledWorld(
            xml, MappingProxyType(assets), MappingProxyType(json.loads(resolved)),
            MappingProxyType(exports), task,
        )


class AssetRepository:
    """Named object stores used to resolve world entries and dependencies."""

    def __init__(self) -> None:
        self._repository = _native.AssetRepository()

    @classmethod
    def discover(cls, start: Source = ".") -> AssetRepository:
        """Load the nearest sources.toml above a file or directory."""
        repo = cls()
        repo._repository = _native.AssetRepository.discover(fspath(start))
        return repo

    @classmethod
    def from_sources(cls, path: Source) -> AssetRepository:
        """Load mounts from an explicit sources.toml file."""
        repo = cls()
        repo._repository = _native.AssetRepository.from_sources(fspath(path))
        return repo

    @property
    def project_root(self) -> Path | None:
        """Directory of the repository configuration, if loaded from a file."""
        root = self._repository.project_root
        return None if root is None else Path(root)

    def __setitem__(self, name: str, store: ObjectStore) -> None:
        self.mount(name, store)

    def mount(self, name: str, store: ObjectStore, *, prefix: str = "") -> None:
        """Mount a store, optionally under a prefix within the store."""
        self._repository.mount(name, store, prefix)

    def load(self, source: Source) -> Bundle:
        """Read an entry file and capture the current mounts."""
        return Bundle(self._repository.load(fspath(source)))

    def mirror_typescript(self, roots: Sequence[Source], directory: Source) -> Path:
        """Create or refresh a TypeScript project for the selected world entries."""
        if isinstance(roots, (str, PathLike)):
            raise TypeError("roots must be a sequence of world paths")
        return Path(
            self._repository.mirror_typescript([fspath(root) for root in roots], fspath(directory))
        )
