from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Thread
from xml.etree import ElementTree

import pytest

from mujoco_world import AssetRepository
from mujoco_world.obstore import LocalStore


def test_discover_nearest_sources(tmp_path):
    project = tmp_path / "project"
    nearest = project / "parts"
    package = nearest / "robot"
    package.mkdir(parents=True)
    (project / "sources.toml").write_text('[sources.outer]\npath = "."\n')
    config = nearest / "sources.toml"
    config.write_text('[sources.robot]\npath = "./robot"\n')
    (package / "main.tsx").write_text('export default () => <mujoco model="nearest"/>;')
    repo = AssetRepository.discover(package / "main.tsx")
    assert repo.project_root == nearest
    model = ElementTree.fromstring(repo.load("@robot/main").compile().xml)
    assert model.tag == "mujoco" and model.attrib["model"] == "nearest"
    assert AssetRepository.from_sources(config).project_root == nearest
    with pytest.raises(ValueError, match="unknown asset repository"):
        repo.load("@outer/main")
    with pytest.raises(ValueError, match="Invalid object key"):
        repo.load("@robot/../main")
    with pytest.raises(ValueError, match="Unsupported source URI"):
        repo.load("asset://robot/main.tsx")


def test_alias_shorthand_is_tsx_only(tmp_path):
    (tmp_path / "main.tsx").write_text("""
        import Part from "@robot/part";
        export default () => <mujoco><worldbody><Part/></worldbody></mujoco>;
    """)
    (tmp_path / "part.tsx").write_text('export default () => <geom size={0.2}/>;')
    (tmp_path / "part.ts").write_text('throw new Error("should not try .ts");')
    repo = AssetRepository()
    repo["robot"] = LocalStore(tmp_path)
    assert repo.load("@robot/main").compile().model.geom(0).size[0] == pytest.approx(0.2)
    (tmp_path / "part.tsx").unlink()
    with pytest.raises(ValueError, match="@robot/part.tsx: file not found"):
        repo.load("@robot/main").compile()
    (tmp_path / "legacy.tsx").write_text('import "asset://robot/part.ts";')
    with pytest.raises(ValueError, match="Unsupported import"):
        repo.load("@robot/legacy").compile()


def test_cli_mirrors_reachable_sources_and_links_local_mounts(tmp_path):
    root = tmp_path / "project"
    local = root / "local" / "release"
    local.mkdir(parents=True)
    cwd = local / "nested"
    cwd.mkdir()
    world = local / "foo.tsx"
    world.write_text("""
        import Robot from "./robot.xml";
        import {size} from "@panda/baz/bar";
        import options from "@panda/options.json";
        import flags from "@panda/flags.yaml";
        const label: string = "editable";
        function Part(self: {props: {radius: number}}) {
          return <geom name="sized" size={self.props.radius}/>;
        }
        export default () => <mujoco model={label}><worldbody>
          <Robot name="robot"/>
          <Part name="part" radius={size + options.margin + (flags as number)}/>
        </worldbody></mujoco>;
    """)
    (local / "robot.xml").write_text('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')

    web = tmp_path / "web"
    stored = web / "assets" / "v2"
    (stored / "baz").mkdir(parents=True)
    (stored / "baz" / "bar.tsx").write_text("""
        import type {Size} from "../shape.d.ts";
        import {unit} from "../unit.ts";
        export const size: Size = unit;
    """)
    (stored / "baz" / "bar.ts").write_text('export const size = "wrong extension";')
    (stored / "shape.d.ts").write_text('export type Size = import("./unit.ts").Unit;')
    (stored / "unit.ts").write_text("""
        import type {Size} from "./shape.d.ts";
        export type Unit = number;
        export const unit: Size = 0.2;
    """)
    (stored / "options.json").write_text('{"margin": 0.3}')
    (stored / "flags.yaml").write_text('0.1')
    (stored / "unreachable.tsx").write_text('throw new Error("unreachable");')
    reads = []

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            reads.append(self.path)
            super().do_GET()

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(web))) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            (root / "sources.toml").write_text(f"""
                [sources.robot]
                path = "./local"
                prefix = "release"

                [sources.panda]
                url = "http://127.0.0.1:{server.server_port}/assets"
                prefix = "v2"
            """)
            command = [sys.executable, "-m", "mujoco_world", "mirror", "@robot/foo", "@panda/baz/bar"]
            result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=25)
            assert result.returncode == 0, result.stderr
            config = Path(result.stdout.strip())
            assert config == root / ".mujoco-types" / "tsconfig.json"
            assert sorted(reads) == [
                "/assets/v2/baz/bar.tsx", "/assets/v2/flags.yaml", "/assets/v2/options.json",
                "/assets/v2/shape.d.ts", "/assets/v2/unit.ts",
            ]
            assert (config.parent / "mounts" / "robot").is_symlink()
            assert (config.parent / "mounts" / "robot" / "foo.tsx").resolve() == world
            settings = json.loads(config.read_text())
            assert settings["compilerOptions"]["paths"]["@panda/baz/bar"] == [
                "./mounts/panda/baz/bar.tsx"
            ]
            repo = AssetRepository.discover(cwd)
            model = repo.load("@robot/foo").compile().model
            assert model.geom("part/sized").size[0] == pytest.approx(0.6)

            tsc = os.environ.get("MUJOCO_WORLD_TSC") or shutil.which("tsc")
            if tsc:
                result = subprocess.run([tsc, "-p", config], capture_output=True, text=True, timeout=25)
                assert result.returncode == 0, result.stdout + result.stderr
                initial = world.read_text()
                world.write_text(initial.replace('"editable"', "1"))
                result = subprocess.run([tsc, "-p", config], capture_output=True, text=True, timeout=25)
                assert result.returncode != 0
                assert "not assignable to type 'string'" in result.stdout + result.stderr
                world.write_text(initial)

            config_bytes = config.read_bytes()
            (stored / "shape.d.ts").unlink()
            result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=25)
            assert result.returncode == 1
            assert "@panda/shape.d.ts" in result.stderr
            assert config.read_bytes() == config_bytes
            (stored / "shape.d.ts").write_text('export type Size = import("./unit.ts").Unit;')
            refreshed = repo.mirror_typescript(["@robot/foo"], config.parent)
            assert refreshed == config
            assert settings["files"] != json.loads(refreshed.read_text())["files"]
            assert (config.parent / "mounts" / "robot").is_symlink()

            user_dir = root / "user-data"
            user_dir.mkdir()
            note = user_dir / "keep"
            note.write_text("untouched")
            with pytest.raises(ValueError, match="generated TypeScript mirror"):
                repo.mirror_typescript(["@robot/foo"], user_dir)
            assert note.read_text() == "untouched"
        finally:
            server.shutdown()
            thread.join()
