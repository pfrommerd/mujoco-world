import asyncio
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import struct
from threading import Thread
import zlib

import mujoco
import pytest

from mujoco_world import AssetRepository, obstore
from mujoco_world.obstore import HTTPStore, LocalStore, MemoryStore

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
WEDGE = (EXAMPLES / "assets" / "meshes" / "wedge.obj").read_bytes()


def test_example_exports_and_steps(tmp_path):
    repo = AssetRepository()
    repo["examples"] = LocalStore(EXAMPLES)
    bundle = repo.load("@examples/world.tsx")
    assert bundle.schema == {"spacing": {"type": "number", "default": 0.25}}
    world = bundle.compile(seed=2)
    assert bundle.compile(seed=2) == world
    assert bundle.compile(seed=3).parameters != world.parameters
    assert len(world.assets) == 1
    with pytest.raises(TypeError):
        world.assets["foreign"] = b""
    exported = world.write(tmp_path / "bundle")
    disk = mujoco.MjModel.from_xml_path(str(exported))
    memory = world.model
    assert world.model is not memory
    assert disk.nbody == memory.nbody == 5
    assert memory.nu == 2
    data = mujoco.MjData(memory)
    data.actuator(world.exports["left/drive"]).ctrl[0] = 0.3
    for _ in range(100):
        mujoco.mj_step(memory, data)
    assert data.joint(world.exports["left/travel"]).qpos[0] > 0.1
    override = {"spacing": 0.2}
    assert bundle.compile(parameters=override).parameters == override
    with pytest.raises(ValueError, match="unknown supplied"):
        bundle.compile(parameters={"unknown": True})
    with pytest.raises(ValueError, match="not a number"):
        bundle.compile(parameters={"spacing": True})


def test_repositories_precedence_and_snapshot_memory(tmp_path, monkeypatch):
    store = MemoryStore()
    repo = AssetRepository()
    repo.mount("repo", store, prefix="version")
    for name, data in {
        "root/world.jsx": """
            import Component from "./components/box.jsx";
            import config from "../settings.json";
            import {exists, load} from "mjcf";
            export default () => <mujoco><worldbody>
                <Component name="box" size={config.size}/>
                {exists("@repo/settings.json") &&
                  <geom name="from_load" size={load("@repo/settings.json").size}/>}
            </worldbody></mujoco>;
        """,
        "root/components/box.jsx": """
            export default self => <geom name="from_import" size={self.props.size}/>;
        """,
        "settings.json": '{"size":0.5}',
    }.items():
        obstore.put(store, f"version/{name}", data.encode())

    def unexpected_python_read(*args, **kwargs):
        pytest.fail("asset reads must use the native store")

    monkeypatch.setattr(obstore, "get", unexpected_python_read)
    bundle = repo.load("@repo/root/world.jsx")
    world = bundle.compile()
    model = world.model
    assert model.ngeom == 2
    assert model.geom(world.exports["box/from_import"]).size[0] == pytest.approx(0.5)
    # A bundle is a snapshot of its sources; loading again picks up store changes.
    obstore.put(store, "version/settings.json", b'{"size":0.8}')
    model = bundle.compile().model
    assert model.geom("from_load").size[0] == pytest.approx(0.5)
    model = repo.load("@repo/root/world.jsx").compile().model
    assert model.geom("from_load").size[0] == pytest.approx(0.8)
    obstore.delete(store, "version/root/world.jsx")
    assert bundle.compile().model.ngeom == 2

    with pytest.raises(ValueError, match="unknown asset repository"):
        repo.load("@unmounted/world.jsx")
    with pytest.raises(ValueError, match="file not found"):
        repo.load("@repo/missing.jsx")

    obstore.put(store, "version/root/escape.jsx", b'import "../../outside.js";')
    with pytest.raises(ValueError, match="escapes repository"):
        repo.load("@repo/root/escape.jsx").compile()

    replacement = MemoryStore()
    repo["repo"] = replacement
    obstore.put(replacement, "root/world.jsx", b'export default () => <mujoco/>;')
    assert repo.load("@repo/root/world.jsx").compile().model.ngeom == 0
    assert bundle.compile().model.geom("from_load").size[0] == pytest.approx(0.5)
    source_root = tmp_path / "project"
    source_root.mkdir()
    external = tmp_path / "external.jsx"
    external.write_text("export default () => <mujoco/>;")
    (source_root / "link.jsx").symlink_to(external)
    entry = source_root / "entry.jsx"
    entry.write_text('export {default} from "./link.jsx";')
    with pytest.raises(ValueError, match="escapes the entry directory"):
        repo.load(entry).compile()


def test_static_schema_does_not_evaluate(tmp_path):
    path = tmp_path / "header.jsx"
    path.write_text("""
        export const parameters = {enabled: {type: "bool", default: true}};
        throw new Error("executed");
    """)
    bundle = AssetRepository().load(path)
    path.unlink()
    assert bundle.schema["enabled"]["default"] is True
    with pytest.raises(AttributeError):
        bundle.schema = {}
    with pytest.raises(ValueError, match="executed"):
        bundle.compile()


@pytest.mark.parametrize("mounted", [False, True])
def test_typescript_world_and_schema(tmp_path, mounted):
    entry = tmp_path / "world.tsx"
    entry.write_text("""
        import type {RenderProps} from "./editor-only.d.ts";
        import {type Size, twice} from "./dimensions.ts";
        export {type Shape} from "./editor-only.d.ts";

        export interface NumericParameter {
          type: "number";
          default: number;
        }
        type Header = Record<"radius", NumericParameter>;
        export const parameters: Header = {
          radius: {type: "number", default: 0.2 as const} as const,
        } as const satisfies Header;

        export default function World(self: RenderProps<Size>) {
          const radius: number = twice(self.props.radius);
          return <mujoco><worldbody>
            <geom name="ball" type="sphere" size={radius}/>
          </worldbody></mujoco>;
        }
    """)
    (tmp_path / "dimensions.ts").write_text("""
        export type Size = {radius: number};
        export function twice(value: number): number {
          return value * 2;
        }
    """)
    repo = AssetRepository()
    repo["worlds"] = LocalStore(tmp_path)
    bundle = repo.load("@worlds/world.tsx" if mounted else entry)
    assert bundle.schema == {"radius": {"type": "number", "default": 0.2}}
    world = bundle.compile(parameters={"radius": 0.3})
    assert world.model.geom(world.exports["ball"]).size[0] == pytest.approx(0.6)


@pytest.mark.parametrize(("source", "error"), [
    (
        'export const parameters = {radius: {type: "number", default: (1 + 1) as number}} as const;',
        "must be a literal",
    ),
    (
        'enum Size { Small }\nexport const parameters = {} as const;',
        "must be the first statement",
    ),
])
def test_typescript_header_retains_literal_rules(tmp_path, source, error):
    entry = tmp_path / "world.tsx"
    entry.write_text(source)
    with pytest.raises(ValueError, match=error):
        _ = AssetRepository().load(entry).schema


def test_object_store_http_get_once(tmp_path):
    (tmp_path / "data.json").write_text('{"size":0.1}')
    (tmp_path / "model.jsx").write_text("""
        import config from "./data.json";
        import {load} from "mjcf";
        export default () => <mujoco><worldbody>
          <geom size={config.size + load("@http/data.json").size}/>
        </worldbody></mujoco>;
    """)
    reads = []

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            reads.append(self.path)
            super().do_GET()

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(tmp_path))) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            repo = AssetRepository()
            repo["http"] = HTTPStore(url, client_options={"allow_http": True})
            # Loading reads the entry and its static imports; compiles read the rest
            # once and reuse it.
            bundle = repo.load("@http/model.jsx")
            assert reads == ["/model.jsx", "/data.json"]
            model = bundle.compile().model
            bundle.compile()
        finally:
            server.shutdown()
            thread.join()
    assert model.geom_size[0, 0] == pytest.approx(0.2)
    assert reads == ["/model.jsx", "/data.json"]


def test_bundled_obstore_operations():
    assert LocalStore is obstore.store.LocalStore
    store = MemoryStore()
    obstore.put(store, "hello", b"world")
    assert b"".join(bytes(chunk) for chunk in obstore.get(store, "hello").stream()) == b"world"
    with pytest.raises(FileNotFoundError):
        obstore.get(store, "missing")
    assert issubclass(obstore.exceptions.AlreadyExistsError, obstore.exceptions.BaseError)

    async def round_trip():
        await obstore.put_async(store, "other", b"data")
        result = await obstore.get_async(store, "other")
        assert bytes(await result.bytes_async()) == b"data"

    asyncio.run(asyncio.wait_for(round_trip(), timeout=5))
    assert {entry["path"] for chunk in obstore.list(store) for entry in chunk} == {"hello", "other"}

    repo = AssetRepository()
    with pytest.raises(TypeError, match=r"mujoco_world\.obstore"):
        repo["invalid"] = object()
    with pytest.raises(ValueError, match="Invalid repository name"):
        repo["invalid/name"] = store


def png():
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0)
    pixels = zlib.compress((b"\0" + b"\x90\x60\x30" * 4) * 4)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
            chunk(b"IDAT", pixels) + chunk(b"IEND", b""))


def test_attached_models_and_distinct_same_basename_assets(tmp_path):
    a, b = MemoryStore(), MemoryStore()
    obstore.put(a, "robot/model.xml", b"""
        <mujoco model="assembly">
          <asset><model name="part" file="../detail/part.xml"/></asset>
          <worldbody><body name="base"><attach model="part" body="part_body" prefix="p_"/></body></worldbody>
        </mujoco>
    """)
    obstore.put(a, "detail/part.xml", b"""
        <mujoco><include file="inc/assets.xml"/>
          <worldbody><body name="part_body"><geom type="mesh" mesh="shape"/></body></worldbody>
        </mujoco>
    """)
    obstore.put(a, "detail/inc/assets.xml", b'<mujocoinclude><asset><mesh file="shape.obj"/></asset></mujocoinclude>')
    obstore.put(a, "detail/inc/shape.obj", WEDGE)
    obstore.put(b, "shape.obj", WEDGE.replace(b"0.045", b"0.055"))
    obstore.put(b, "cube.png", png())
    entry = tmp_path / "scene.jsx"
    entry.write_text("""
        export default () => <mujoco>
          <asset>
            <model file="@a/robot/model.xml"/>
            <mesh name="second" file="@b/shape.obj"/>
            <texture name="cube" type="cube" fileup="@b/cube.png"/>
          </asset>
          <worldbody>
            <attach model="assembly" body="base" prefix="a_"/>
            <geom type="mesh" mesh="second" pos={[0, 0, 0.3]}/>
          </worldbody>
        </mujoco>;
    """)
    repo = AssetRepository()
    repo["a"] = a
    repo["b"] = b
    world = repo.load(entry).compile()
    shapes = [data for name, data in world.assets.items() if name.endswith("/shape.obj")]
    assert len(shapes) == 2 and shapes[0] != shapes[1]
    memory = world.model
    disk = mujoco.MjModel.from_xml_path(str(world.write(tmp_path / "bundle")))
    assert memory.nmesh == disk.nmesh == 2
    assert memory.ntex == disk.ntex == 1
    assert memory.body("a_p_part_body").id == disk.body("a_p_part_body").id


def test_xml_include_cycles(tmp_path):
    model = tmp_path / "model.xml"
    model.write_text('<mujoco><include file="inc.xml"/></mujoco>')
    (tmp_path / "inc.xml").write_text('<mujocoinclude><include file="model.xml"/></mujocoinclude>')
    with pytest.raises(ValueError, match="include cycle"):
        AssetRepository().load(model).compile()


def test_jsx_include_uses_compiler_directories(tmp_path):
    directory = tmp_path / "parts" / "meshes"
    directory.mkdir(parents=True)
    (directory / "wedge.obj").write_bytes(WEDGE)
    (directory.parent / "part.xml").write_text(
        '<mujocoinclude><asset><mesh file="wedge.obj"/></asset></mujocoinclude>'
    )
    entry = tmp_path / "include.jsx"
    entry.write_text("""
        export default () => <mujoco>
          <compiler meshdir="meshes"/>
          <include file="parts/part.xml"/>
          <worldbody><geom type="mesh" mesh="wedge"/></worldbody>
        </mujoco>;
    """)
    assert AssetRepository().load(entry).compile().model.nmesh == 1
