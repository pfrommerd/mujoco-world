"""Export portable mujoco-world bundles as browser simulations."""

from __future__ import annotations

import json
import shutil
from importlib.resources import files
from pathlib import Path

from . import _native

__all__ = ["export"]

_RUNTIME = ("index.html", "viewer.css", "viewer.js", "mujoco_world_web.js", "mujoco_world_web_bg.wasm")


def export(world_dir: str | Path, output_dir: str | Path, *, task_seed: int = 0) -> Path:
    """Write a standalone WebGPU viewer directory and return its index.html."""
    _check_task_seed(task_seed)
    world = Path(world_dir).resolve(strict=True)
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    if output.resolve().is_relative_to(world):
        raise ValueError("Export destination must be outside the world bundle")

    xml = _read_regular(world / "model.xml")
    task_path = world / "task.json"
    metadata = _read_regular(task_path) if task_path.exists() or task_path.is_symlink() else None
    assets = _assets(world)
    name = _native.validate(xml.decode("utf-8"), assets, metadata.decode("utf-8") if metadata is not None else "", task_seed)

    viewer = _viewer_resources()
    output.mkdir()
    try:
        for filename in _RUNTIME:
            with viewer.joinpath(filename).open("rb") as source, (output / filename).open("xb") as destination:
                shutil.copyfileobj(source, destination)
        for filename in ("LICENSE", "NOTICE"):
            resource = viewer.joinpath(filename)
            if resource.is_file():
                (output / filename).write_bytes(resource.read_bytes())
        bundled = output / "world"
        bundled.mkdir()
        (bundled / "model.xml").write_bytes(xml)
        if metadata is not None:
            (bundled / "task.json").write_bytes(metadata)
        for asset, data in assets.items():
            destination = bundled / asset
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        manifest = {"name": name, "assets": sorted(assets), "task": metadata is not None, "taskSeed": str(task_seed)}
        (output / "world.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    except BaseException:
        shutil.rmtree(output)
        raise
    return output / "index.html"


def _check_task_seed(task_seed: int) -> None:
    if type(task_seed) is not int or not 0 <= task_seed < 2**64:
        raise ValueError("Task seed must be an unsigned 64-bit integer")


def _viewer_resources():
    viewer = files(__package__).joinpath("viewer")
    if any(not viewer.joinpath(name).is_file() for name in _RUNTIME):
        raise FileNotFoundError("The package has no compiled browser runtime. Build it with build_viewer.py before building the wheel.")
    return viewer


def _assets(world: Path) -> dict[str, bytes]:
    root = world / "assets"
    if root.is_symlink():
        raise ValueError(f"Bundle assets must be a real directory: {root}")
    if not root.exists():
        return {}
    if not root.is_dir():
        raise ValueError(f"Bundle assets must be a directory: {root}")
    result = {}
    pending = [root]
    while pending:
        for path in sorted(pending.pop().iterdir()):
            if not path.is_symlink() and path.is_dir():
                pending.append(path)
            else:
                result[path.relative_to(world).as_posix()] = _read_regular(path)
    return result


def _read_regular(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular bundle file: {path}")
    return path.read_bytes()
