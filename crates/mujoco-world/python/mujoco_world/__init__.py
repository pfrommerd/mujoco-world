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
from typing import Literal, Protocol, TypeAlias, TypedDict

import mujoco
import numpy as np

from . import _native, obstore
from .obstore.store import ObjectStore

Task = _native.Task
"""A compiled task bound to a shared MuJoCo model, evaluated in Rust."""

ObservationMode: TypeAlias = Literal["state", "image", "both"]


class Rendering(Protocol):
    """Produce an image observation from the current MuJoCo state.

    Show geometry groups 0-2 and hide 3-5, MuJoCo's default `mjvOption`: the content
    keeps visual geoms in groups 0 and 1 and collision-only geoms in group 3.
    """

    def __call__(
        self, model: mujoco.MjModel, data: mujoco.MjData, *,
        camera: str | None, width: int, height: int,
    ) -> np.ndarray: ...


__all__ = [
    "AssetRepository",
    "Bundle",
    "CompiledWorld",
    "Parameter",
    "ObservationMode",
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
    """A compiled world backed by portable MJCF or an existing MuJoCo model."""

    xml: str | None
    assets: Mapping[str, bytes]
    parameters: Mapping[str, ParameterValue]
    exports: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    _task_json: str | None = field(default=None, repr=False)

    _task_model: mujoco.MjModel | None = field(default=None, init=False, repr=False, compare=False)
    _bound_task: Task | None = field(default=None, init=False, repr=False, compare=False)
    _task_lock: LockType = field(default_factory=Lock, init=False, repr=False, compare=False)

    @classmethod
    def from_model(cls, model: mujoco.MjModel) -> CompiledWorld:
        """Bind embedded task metadata to an existing MuJoCo model."""
        name = "mujoco_world.task"
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, name)
        if index < 0:
            raise ValueError(f"MuJoCo model has no {name} custom text")
        start, size = int(model.text_adr[index]), int(model.text_size[index])
        raw = model.text_data[start:start + size]
        try:
            if not raw.endswith(b"\0"):
                raise ValueError("custom text is missing its terminator")
            metadata = json.loads(raw[:-1])
            if not isinstance(metadata, dict) or type(metadata.get("version")) is not int:
                raise ValueError("expected a versioned object")
        except (UnicodeError, ValueError) as error:
            raise ValueError(f"Invalid {name} metadata: {error}") from error
        if metadata["version"] != 1:
            raise ValueError(f"Unsupported {name} version {metadata['version']}")
        task = metadata.get("task")
        parameters = metadata.get("parameters")
        exports = metadata.get("exports")
        if ("task" not in metadata or (task is not None and not isinstance(task, dict))
                or not isinstance(parameters, dict) or not isinstance(exports, dict)
                or not all(isinstance(value, str) for value in exports.values())):
            raise ValueError(f"Invalid {name} metadata fields")
        world = cls(None, MappingProxyType({}), MappingProxyType(parameters), MappingProxyType(exports),
                    json.dumps(task) if task is not None else None)
        object.__setattr__(world, "_task_model", model)
        if task is not None:
            try:
                object.__setattr__(world, "_bound_task", Task(model, world._task_json, dict(world.exports)))
            except ValueError as error:
                raise ValueError(f"Invalid {name} task: {error}") from error
        return world

    @property
    def task(self) -> Task | None:
        """Task associated with this world’s MuJoCo model, if declared."""
        if self._task_json is None:
            return None
        model = self.model
        with self._task_lock:
            if self._bound_task is None:
                task = Task(model, self._task_json, dict(self.exports))
                object.__setattr__(self, "_bound_task", task)
            return self._bound_task

    @property
    def model(self) -> mujoco.MjModel:
        """Load the MuJoCo model, sharing it with the task when present."""
        if self._task_model is not None:
            return self._task_model
        if self._task_json is None:
            return self._new_model()
        with self._task_lock:
            if self._task_model is None:
                object.__setattr__(self, "_task_model", self._new_model())
            return self._task_model

    def _new_model(self) -> mujoco.MjModel:
        return self._load_mjcf(embed_assets=False)

    def _load_mjcf(self, *, embed_assets: bool) -> mujoco.MjModel:
        with mujoco.MjVfs() as vfs:
            vfs["model.xml"] = self._portable_xml()
            for name, data in self.assets.items():
                vfs[name] = data
            if embed_assets:
                spec = mujoco.MjSpec.from_file("model.xml", vfs=vfs)
                spec.compiler.passthrough = mujoco.mjtPassthrough.mjPASSTHROUGH_NONE
                for texture in spec.textures:
                    texture.embed = mujoco.mjtEmbed.mjEMBED_TRUE
                return spec.compile(vfs=vfs)
            return mujoco.MjModel.from_xml_path("model.xml", vfs=vfs)

    def _portable_xml(self) -> bytes:
        if self.xml is None:
            raise ValueError("Portable MJCF export requires the original XML and assets")
        return self.xml.encode()

    def to_mjb(self) -> bytes:
        """Serialize this upstream MuJoCo model with its assets embedded."""
        model = self.model
        if np.any(model.tex_adr < 0) and self.xml is not None:
            model = self._load_mjcf(embed_assets=True)
        model = mujoco.mj_embedAssets(model)
        buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
        mujoco.mj_saveModel(model, None, buffer)
        return buffer.tobytes()

    def write_mjz(self, path: Source) -> Path:
        """Write a standard MJZ containing the MJCF and its assets."""
        path = Path(path)
        data = _native.pack_mjz(self._portable_xml(), dict(self.assets))
        with path.open("xb") as stream:
            stream.write(data)
        return path

    def write(self, directory: Source) -> Path:
        """Export portable MJCF with embedded task metadata to a new directory."""
        xml = self._portable_xml()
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
                stream.write(xml)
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
