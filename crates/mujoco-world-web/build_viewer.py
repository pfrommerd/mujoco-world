"""Build the Rust WASM assets before building the web Python wheel."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    package = Path(__file__).resolve().parent
    root = package.parents[1]
    version = re.search(r'(?m)^name = "wasm-bindgen"\nversion = "([\d.]+)"', (root / "Cargo.lock").read_text())
    if version is None:
        raise SystemExit("Missing wasm-bindgen version in Cargo.lock")
    expected = version[1]
    tool = os.environ.get("MUJOCO_WORLD_WASM_BINDGEN", "wasm-bindgen")
    try:
        found = subprocess.check_output([tool, "--version"], text=True).strip()
    except FileNotFoundError:
        found = "no wasm-bindgen CLI"
    if found != f"wasm-bindgen {expected}":
        raise SystemExit(
            f"Found {found}. Install the locked CLI with cargo install --locked wasm-bindgen-cli --version {expected}"
        )
    subprocess.run(
        ["cargo", "build", "--locked", "--release", "--target", "wasm32-unknown-unknown", "-p", "mujoco-world-web"],
        cwd=root,
        check=True,
    )
    target = Path(json.loads(subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], cwd=root))["target_directory"])
    module = target / "wasm32-unknown-unknown" / "release" / "mujoco_world_web.wasm"
    viewer = package / "python" / "mujoco_world_web" / "viewer"
    subprocess.run([tool, "--target", "web", "--no-typescript", "--out-dir", viewer, module], check=True)
    for filename in ("LICENSE", "NOTICE"):
        shutil.copyfile(root / filename, viewer / filename)


if __name__ == "__main__":
    main()
