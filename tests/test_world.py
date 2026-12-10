from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import struct
from threading import Thread
import zlib

import mujoco
import obstore
import pytest
from obstore.store import HTTPStore, LocalStore, MemoryStore

from mujoco_world import AssetRepository, compile_world, load_model, parameter_schema

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
WEDGE = (EXAMPLES / "assets" / "meshes" / "wedge.obj").read_bytes()


def test_example_exports_and_steps(tmp_path):
    source = EXAMPLES / "world.jsx"
    mounts = {"robots": AssetRepository(LocalStore(EXAMPLES / "assets"))}
    assert parameter_schema(source) == {"spacing": {"type": "number", "default": 0.25}}
    world = compile_world(source, repositories=mounts, seed=2)
    assert compile_world(source, repositories=mounts, seed=2) == world
    assert compile_world(source, repositories=mounts, seed=3).parameters != world.parameters
    assert len(world.assets) == 1
    with pytest.raises(TypeError):
        world.assets["foreign"] = b""
    exported = world.write(tmp_path / "bundle")
    disk = mujoco.MjModel.from_xml_path(str(exported))
    memory = world.to_model()
    assert disk.nbody == memory.nbody == 5
    assert memory.nu == 2
    data = mujoco.MjData(memory)
    data.actuator("left_drive").ctrl[0] = 0.3
    for _ in range(100):
        mujoco.mj_step(memory, data)
    assert data.joint("left_travel").qpos[0] > 0.1
    override = {"spacing": 0.2}
    assert compile_world(source, repositories=mounts, parameters=override).parameters == override
    with pytest.raises(ValueError, match="unknown supplied"):
        compile_world(source, repositories=mounts, parameters={"unknown": True})
    with pytest.raises(ValueError, match="not a number"):
        compile_world(source, repositories=mounts, parameters={"spacing": True})


def test_repositories_precedence_and_live_memory(tmp_path):
    store = MemoryStore()
    repository = AssetRepository(store, prefix="version")
    for name, data in {
        "root/world.jsx": """
            import Component from "./components/box.jsx";
            import config from "../settings.json";
            import {exists, load} from "mjcf";
            export default () => <mujoco><worldbody>
                <Component size={config.size}/>
                {exists("asset://repo/settings.json") &&
                  <geom name="from_load" size={load("asset://repo/settings.json").size}/>}
            </worldbody></mujoco>;
        """,
        "root/components/box.jsx": """
            export default ({size}) => <geom name="from_import" size={size}/>;
        """,
        "settings.json": '{"size":0.5}',
    }.items():
        obstore.put(store, f"version/{name}", data.encode())
    model = load_model("asset://repo/root/world.jsx", repositories={"repo": repository})
    assert model.ngeom == 2
    assert model.geom("from_import").size[0] == pytest.approx(0.5)
    obstore.put(store, "version/settings.json", b'{"size":0.8}')
    model = load_model("asset://repo/root/world.jsx", repositories={"repo": repository})
    assert model.geom("from_load").size[0] == pytest.approx(0.8)

    with pytest.raises(ValueError, match="unknown asset repository"):
        compile_world("asset://unmounted/world.jsx")
    with pytest.raises(ValueError, match="file not found"):
        compile_world("asset://repo/missing.jsx", repositories={"repo": repository})

    obstore.put(store, "version/root/escape.jsx", b'import "../../outside.js";')
    with pytest.raises(ValueError, match="escapes repository"):
        compile_world("asset://repo/root/escape.jsx", repositories={"repo": repository})
    source_root = tmp_path / "project"
    source_root.mkdir()
    external = tmp_path / "external.jsx"
    external.write_text("export default () => <mujoco/>;")
    (source_root / "link.jsx").symlink_to(external)
    entry = source_root / "entry.jsx"
    entry.write_text('export {default} from "./link.jsx";')
    with pytest.raises(ValueError, match="escapes the entry directory"):
        compile_world(entry)


def test_static_schema_does_not_evaluate(tmp_path):
    path = tmp_path / "header.jsx"
    path.write_text("""
        export const parameters = {enabled: {type: "bool", default: true}};
        throw new Error("executed");
    """)
    assert parameter_schema(path)["enabled"]["default"] is True
    with pytest.raises(ValueError, match="executed"):
        compile_world(path)


def test_object_store_http_get_once(tmp_path):
    (tmp_path / "data.json").write_text('{"size":0.1}')
    (tmp_path / "model.jsx").write_text("""
        import config from "./data.json";
        import {load} from "mjcf";
        export default () => <mujoco><worldbody>
          <geom size={config.size + load("asset://http/data.json").size}/>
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
            repo = AssetRepository(HTTPStore(url, client_options={"allow_http": True}))
            model = load_model("asset://http/model.jsx", repositories={"http": repo})
        finally:
            server.shutdown()
            thread.join()
    assert model.geom_size[0, 0] == pytest.approx(0.2)
    assert reads == ["/model.jsx", "/data.json"]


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
            <model file="asset://a/robot/model.xml"/>
            <mesh name="second" file="asset://b/shape.obj"/>
            <texture name="cube" type="cube" fileup="asset://b/cube.png"/>
          </asset>
          <worldbody>
            <attach model="assembly" body="base" prefix="a_"/>
            <geom type="mesh" mesh="second" pos={[0, 0, 0.3]}/>
          </worldbody>
        </mujoco>;
    """)
    world = compile_world(entry, repositories={"a": AssetRepository(a), "b": AssetRepository(b)})
    shapes = [data for name, data in world.assets.items() if name.endswith("/shape.obj")]
    assert len(shapes) == 2 and shapes[0] != shapes[1]
    memory = world.to_model()
    disk = mujoco.MjModel.from_xml_path(str(world.write(tmp_path / "bundle")))
    assert memory.nmesh == disk.nmesh == 2
    assert memory.ntex == disk.ntex == 1
    assert memory.body("a_p_part_body").id == disk.body("a_p_part_body").id


def test_xml_include_cycles(tmp_path):
    model = tmp_path / "model.xml"
    model.write_text('<mujoco><include file="inc.xml"/></mujoco>')
    (tmp_path / "inc.xml").write_text('<mujocoinclude><include file="model.xml"/></mujocoinclude>')
    with pytest.raises(ValueError, match="include cycle"):
        compile_world(model)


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
    assert load_model(entry).nmesh == 1
