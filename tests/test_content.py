import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest


def test_fetch_local_archive_is_verified_and_reusable(tmp_path):
    module = Path(__file__).resolve().parents[1] / "content" / "_fetch.py"
    spec = importlib.util.spec_from_file_location("content_fetch", module)
    fetcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetcher)
    package = tmp_path / "package"
    package.mkdir()
    archives = tmp_path / "archives"
    archives.mkdir()
    archive = archives / "scene.zip"

    def zip_pack(member):
        with ZipFile(archive, "w") as output:
            output.writestr(member, "<mujoco/>")
        return {
            "file": archive.name,
            "size": archive.stat().st_size,
            "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "urls": [],
        }

    manifest = package / "assets.json"
    invalid_path = zip_pack("../escape.xml")
    manifest.write_text(json.dumps({"scene": invalid_path}))
    with pytest.raises(ValueError, match="Unsafe ZIP member"):
        fetcher.fetch(package, archives)
    destination = package / "assets" / "scene"
    assert not destination.exists()
    assert not list((package / "assets").iterdir())

    valid = zip_pack("subdir/model.xml")
    manifest.write_text(json.dumps({"scene": {**valid, "sha256": "0" * 64}}))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetcher.fetch(package, archives)
    assert not destination.exists()

    manifest.write_text(json.dumps({"scene": valid}))
    fetcher.fetch(package, archives)
    assert (destination / "subdir" / "model.xml").read_text() == "<mujoco/>"
    archive.unlink()
    fetcher.fetch(package, archives)


def test_yaml_layout_mapping_keeps_fixture_order(tmp_path):
    from mujoco_world import AssetRepository

    (tmp_path / "layout.yaml").write_text("room:\n  walls: []\n  wall_accessories: []\n")
    entry = tmp_path / "layout.tsx"
    entry.write_text("""
import layout from "./layout.yaml";
export default () => <mujoco model={Object.keys(layout.room).join(",")}/>;
""")
    world = AssetRepository().load(entry).compile()
    assert 'model="walls,wall_accessories"' in world.xml
