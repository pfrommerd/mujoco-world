"""A disk cache of compiled worlds.

Compiling a procedurally generated world takes about a second; loading the same world
from MuJoCo's binary model format takes milliseconds. `WorldCache` stores each compiled
world as MJB (with textures embedded and the task in the model's custom text) keyed by
(source, content version, seed, parameters). The content version is a hash of
the source files under the entry's mount (or a caller-supplied string), so editing the
content invalidates its entries.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
import zipfile
from pathlib import Path
from typing import Any

import mujoco

from . import AssetRepository, CompiledWorld

_SOURCE_SUFFIXES = {".tsx", ".ts", ".jsx", ".js", ".json", ".yaml", ".yml", ".xml"}


def content_version(*directories: str | os.PathLike[str]) -> str:
    """Hash every source file (not binary assets) under `directories`."""
    h = hashlib.sha256()
    for directory in directories:
        root = Path(directory)
        for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in _SOURCE_SUFFIXES and "assets" not in p.parts):
            h.update(str(path.relative_to(root)).encode())
            h.update(path.read_bytes())
    return h.hexdigest()[:16]


def load_mjz(path: str | os.PathLike[str]) -> CompiledWorld:
    """Load an MJZ archive written by `CompiledWorld.write_mjz` with its task."""
    with zipfile.ZipFile(path) as archive, mujoco.MjVfs() as vfs:
        names = archive.namelist()
        root = "model.xml" if "model.xml" in names else next(n for n in names if n.endswith(".xml"))
        for name in names:
            if not name.endswith("/"):
                vfs[name] = archive.read(name)
        model = mujoco.MjModel.from_xml_path(root, vfs=vfs)
    return CompiledWorld.from_model(model)


class WorldCache:
    """Compiled worlds on disk, keyed by source, version, seed and parameters."""

    def __init__(self, directory: str | os.PathLike[str], version: str | None = None) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.version = version
        self._bundles: dict[str, Any] = {}
        self.hits = self.misses = 0

    def _version(self, repository: AssetRepository, source: str) -> str:
        if self.version is not None:
            return self.version
        root = repository.project_root
        if root is None or not source.startswith("@"):
            return "unversioned"
        # Hash the entry's own mount and the shared robots mount.
        mount = source[1:].split("/", 1)[0]
        dirs = [d for d in (root / "content" / mount, root / "content" / "robots") if d.is_dir()]
        self.version = content_version(*dirs) if dirs else "unversioned"
        return self.version

    def key(self, repository: AssetRepository, source: str, seed: int, parameters: dict) -> str:
        payload = json.dumps({"source": source, "version": self._version(repository, source), "seed": seed,
                              "parameters": parameters}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:24]

    def path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.mjb"

    def get(self, repository: AssetRepository, source: str, *, seed: int = 0, parameters: dict | None = None) -> CompiledWorld:
        parameters = dict(parameters or {})
        key = self.key(repository, source, seed, parameters)
        path = self.path(key)
        if path.exists():
            self.hits += 1
            return CompiledWorld.from_model(mujoco.MjModel.from_binary_path(str(path)))
        self.misses += 1
        bundle = self._bundles.get(source)
        if bundle is None:
            bundle = self._bundles[source] = repository.load(source)
        world = bundle.compile(seed=seed, parameters=parameters)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a fresh name and rename into place, so readers never see partial files.
        temp = path.parent / f".{key}.{uuid.uuid4().hex}.tmp"
        try:
            temp.write_bytes(world.to_mjb())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        return world
