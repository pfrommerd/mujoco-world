"""Compile JSX robot worlds for the upstream MuJoCo Python bindings."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike, fspath
from pathlib import Path
from types import MappingProxyType
from typing import Literal, TypeAlias, TypedDict

import mujoco

from . import _native
from ._native import AssetRepository as AssetRepository

__all__ = [
    "AssetRepository",
    "CompiledWorld",
    "Parameter",
    "compile_world",
    "load_model",
    "parameter_schema",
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

    def to_model(self) -> mujoco.MjModel:
        """Compile the world using the official MuJoCo engine."""
        with mujoco.MjVfs() as vfs:
            vfs["model.xml"] = self.xml.encode()
            for name, data in self.assets.items():
                vfs[name] = data
            return mujoco.MjModel.from_xml_path("model.xml", vfs=vfs)

    def write(self, directory: Source) -> Path:
        """Export to a new directory and return the path to model.xml."""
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
        except BaseException:
            for path in reversed(created):
                path.unlink()
            for path in sorted(directory.rglob("*"), key=lambda path: len(path.parts), reverse=True):
                if path.is_dir():
                    path.rmdir()
            directory.rmdir()
            raise
        return model


def compile_world(
    source: Source,
    *,
    repositories: Mapping[str, AssetRepository] | None = None,
    parameters: Mapping[str, ParameterValue] | None = None,
    seed: int = 0,
) -> CompiledWorld:
    """Evaluate a local or mounted world and bundle its MJCF dependencies."""
    xml, assets, resolved = _native.compile(
        fspath(source),
        dict(repositories or {}),
        json.dumps(dict(parameters or {}), allow_nan=False),
        seed,
    )
    return CompiledWorld(xml, MappingProxyType(assets), MappingProxyType(json.loads(resolved)))


def load_model(
    source: Source,
    *,
    repositories: Mapping[str, AssetRepository] | None = None,
    parameters: Mapping[str, ParameterValue] | None = None,
    seed: int = 0,
) -> mujoco.MjModel:
    """Compile a world and return a native MuJoCo model ready for MjData."""
    return compile_world(
        source, repositories=repositories, parameters=parameters, seed=seed
    ).to_model()


def parameter_schema(
    source: Source, *, repositories: Mapping[str, AssetRepository] | None = None
) -> dict[str, Parameter]:
    """Read the declared parameter schema without executing the world."""
    return json.loads(_native.schema(fspath(source), dict(repositories or {})))
