"""Exercise the standalone Rust viewer in Chromium over a static URL prefix."""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree

import mujoco
from websockets.sync.client import connect

VIEWER = Path(os.environ.get("MUJOCO_WORLD_WEB", Path(__file__).resolve().parents[3] / "dist/mujoco-world-web")).resolve()


def export(source, output, *, task_seed=0, format="mjb"):
    subprocess.run([VIEWER, "export", source, output, "--task-seed", str(task_seed), "--format", format],
                   stdout=subprocess.DEVNULL, check=True)


def slow_download(path, *, known_size=True):
    return f"""(() => {{
        const original = window.fetch;
        window.fetch = async (url, options) => {{
            if (url !== {json.dumps(path)}) return original(url, options);
            window.fetch = original;
            await new Promise(resolve => {{ window.startWorldDownload = resolve; }});
            const response = await original(url, options);
            const bytes = new Uint8Array(await response.arrayBuffer());
            const headers = new Headers(response.headers);
            if (!{json.dumps(known_size)}) headers.delete("Content-Length");
            const midpoint = Math.floor(bytes.length / 2);
            const body = new ReadableStream({{
                start(controller) {{
                    controller.enqueue(bytes.subarray(0, midpoint));
                    window.finishWorldDownload = () => {{
                        controller.enqueue(bytes.subarray(midpoint));
                        controller.close();
                    }};
                }},
            }});
            return new Response(body, {{status: response.status, headers}});
        }};
    }})()"""


class Chrome:
    def __init__(self, socket):
        self.socket = socket
        self.message_id = 0
        self.failures = []

    def call(self, method, **params):
        self.message_id += 1
        self.socket.send(json.dumps({"id": self.message_id, "method": method, "params": params}))
        while True:
            response = json.loads(self.socket.recv(timeout=30))
            if response.get("method") == "Runtime.exceptionThrown":
                self.failures.append(response["params"]["exceptionDetails"])
            if response.get("id") == self.message_id:
                if "error" in response:
                    raise AssertionError(response["error"])
                return response["result"]

    def eval(self, expression):
        response = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in response:
            raise AssertionError(response["exceptionDetails"])
        return response["result"].get("value")

    def wait(self, expression):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            result = self.eval(expression)
            if result:
                return result
            time.sleep(0.05)
        raise AssertionError((expression, self.eval("[location.href, document.body.innerText]"), self.failures))

    def click(self, id):
        self.eval(f"document.getElementById({json.dumps(id)}).click()")

    def mouse(self, kind, x, y, **options):
        self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, **options)

    def keys(self, *events):
        self.eval(f"""(() => {{
            for (const [type, code] of {json.dumps(events)}) {{
                document.activeElement.dispatchEvent(new KeyboardEvent(type, {{
                    code, bubbles: true, cancelable: true,
                }}));
            }}
        }})()""")

    def control(self, name):
        return self.eval(f"""Array.from(document.querySelectorAll("#inputs label"))
            .find(label => label.querySelector("span").textContent === {json.dumps(name)})
            .querySelector("input").valueAsNumber""")

    def time(self):
        return self.eval('parseFloat(document.getElementById("time").value)')

    def observation(self):
        return self.eval('JSON.parse(document.getElementById("observation").textContent)')

    def canvas_rect(self):
        return self.eval(
            '(() => { const r = document.getElementById("view").getBoundingClientRect(); return [r.left,r.top,r.width,r.height]; })()')

    def pixel(self, x, y):
        screenshot = self.call("Page.captureScreenshot", format="png")["data"]
        return self.eval(f"""(async () => {{
            const bytes = Uint8Array.from(atob({json.dumps(screenshot)}), c => c.charCodeAt(0));
            const bitmap = await createImageBitmap(new Blob([bytes], {{type: "image/png"}}));
            const ctx = new OffscreenCanvas(1, 1).getContext("2d");
            ctx.drawImage(bitmap, Math.round({x} * bitmap.width / innerWidth),
                          Math.round({y} * bitmap.height / innerHeight), 1, 1, 0, 0, 1, 1);
            return Array.from(ctx.getImageData(0, 0, 1, 1).data).slice(0, 3);
        }})()""")

    def load(self, url, title):
        navigation = self.call("Page.navigate", url=url)
        assert "errorText" not in navigation, navigation
        self.wait(f'document.getElementById("title")?.textContent === {json.dumps(title)} && !document.getElementById("workspace").hidden')
        self.wait('document.getElementById("time")?.value')
        self.wait("performance.getEntriesByType('resource').some(entry => entry.name.endsWith('.wasm'))")
        # Wait for canvas sizing and presentation of the first WebGPU frame.
        self.eval("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))")
        assert self.eval("performance.getEntriesByType('resource').every(entry => new URL(entry.name).origin === location.origin)")

    def submit_path(self, path):
        self.eval(f'document.getElementById("world-path").value = {json.dumps(path)}')
        self.click("load-world")


@contextmanager
def source_server(cwd, *options):
    args = [VIEWER, "serve", "--port", "0", "--task-seed", "7", *options]
    with subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as local:
        try:
            url = local.stdout.readline().strip()
            if not url.startswith("http://127.0.0.1:"):
                raise AssertionError(local.communicate(timeout=5))
            yield url
        finally:
            local.terminate()


def request_world(url, path, *, origin=True, host=None):
    headers = {}
    if host is not None:
        headers["Host"] = host
    if origin:
        headers["Origin"] = url.rstrip("/") if origin is True else origin
    request = urllib.request.Request(f"{url}api/worlds/{quote(path, safe='')}", headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as response:
        body = response.read()
        assert len(body) == int(response.headers["Content-Length"])
        assert response.headers.get_content_type() == "application/octet-stream"
        return body


def model_name(binary):
    model = mujoco.MjModel.from_binary_path("world.mjb", {"world.mjb": binary})
    return model.names.split(b"\0", 1)[0].decode()


def verify_source_api(temporary, binary, archive, urdf):
    project = temporary / "project"
    nested = project / "inner"
    launch = nested / "child"
    launch.mkdir(parents=True)
    (project / "sources.toml").write_text('[sources.outer]\npath = "."\n')
    (nested / "sources.toml").write_text('[sources.near]\npath = "."\n')
    source = nested / "demo.tsx"
    source.write_text('export default () => <mujoco model="first"/>;')
    outside = project / "outside.xml"
    outside.write_text('<mujoco model="outside"/>')
    (nested / "escape.xml").symlink_to(outside)
    (nested / "demo.mjb").write_bytes(binary)
    (nested / "bad.mjb").write_bytes(binary[:32])
    (nested / "stock.mjz").write_bytes(archive)
    shutil.copytree(urdf, nested / "urdf")
    escaped_urdf = nested / "escape.urdf"
    escaped_urdf.write_text((urdf / "arm.urdf").read_text().replace(
        'filename="assets/tetra.obj"', 'filename="../outside.xml"'
    ))
    with source_server(temporary, "--root", str(launch)) as url:
        with urllib.request.urlopen(f"{url}world.json", timeout=5) as response:
            assert json.load(response) == {"loadPath": "./api/worlds", "taskSeed": "7"}
        request = urllib.request.Request(f"{url}world.json", headers={"Host": f"localhost:{urlsplit(url).port}"})
        with urllib.request.urlopen(request, timeout=5) as response:
            assert json.load(response) == {"loadPath": "./api/worlds", "taskSeed": "7"}
        assert model_name(request_world(url, "@near/demo", origin=False)) == "first"
        source.write_text('export default () => <mujoco model="updated"/>;')
        assert model_name(request_world(url, "demo.tsx")) == "updated"
        compiled = request_world(url, "demo.mjb")
        assert compiled == binary
        bundled = request_world(url, "stock.mjz")
        assert model_name(bundled) == "two_sliders"
        imported = request_world(url, "urdf/arm.urdf")
        assert model_name(imported) == "reference arm"
        model = mujoco.MjModel.from_binary_path("world.mjb", {"world.mjb": imported})
        assert model.geom("detail").type[0] == mujoco.mjtGeom.mjGEOM_MESH
        assert model.nmesh == 2
        expected = json.loads((urdf / "reference.json").read_text())["checkpoints"][0]
        data = mujoco.MjData(model)
        data.qpos[:] = expected["qpos"]
        data.qvel[:] = expected["qvel"]
        data.qfrc_applied[:] = [1.0, -0.2]
        mujoco.mj_forward(model, data)
        assert max(abs(data.qacc - expected["qacc"])) < 1e-7
        for path, origin, status, detail in (
            ("../outside.xml", True, 400, "outside the project root"),
            ("escape.xml", True, 400, "outside the project root"),
            (str(nested), True, 400, "must be a source file"),
            ("demo.tsx", "https://other.example", 403, "same-origin"),
            ("bad.mjb", True, 400, "MJB"),
            ("escape.urdf", True, 400, "outside the project root"),
        ):
            try:
                request_world(url, path, origin=origin)
            except urllib.error.HTTPError as error:
                assert error.code == status
                assert detail in json.load(error)["error"]
            else:
                raise AssertionError(f"Unexpectedly loaded {path}")

    with source_server(
        temporary, "--root", str(launch), "--ip", "0.0.0.0", "--host", "viewer.example", "--host", "proxy.example"
    ) as url:
        # Reach the same listener through a second local address.
        alternate = url.replace("127.0.0.1", "127.0.0.2")
        assert model_name(request_world(alternate, "demo.tsx")) == "updated"
        viewer_host = f"viewer.example:{urlsplit(url).port}"
        request = urllib.request.Request(f"{url}world.json", headers={"Host": viewer_host})
        with urllib.request.urlopen(request, timeout=5) as response:
            assert json.load(response) == {"loadPath": "./api/worlds", "taskSeed": "7"}
        assert model_name(request_world(
            url, "demo.tsx", host=viewer_host, origin=f"http://{viewer_host}"
        )) == "updated"
        assert model_name(request_world(
            url, "demo.tsx", host="proxy.example", origin="https://proxy.example"
        )) == "updated"
        forged_host = f"example.invalid:{urlsplit(url).port}"
        for host, origin in ((forged_host, f"http://{forged_host}"), ("proxy.example", "https://viewer.example")):
            try:
                request_world(url, "demo.tsx", host=host, origin=origin)
            except urllib.error.HTTPError as error:
                assert error.code == 403
            else:
                raise AssertionError(f"Accepted unexpected Host {host} and Origin {origin}")


def run(fixtures, temporary):
    binary = fixtures / "mixed-joints.mjb"
    urdf = fixtures / "urdf"
    verify_source_api(temporary, binary.read_bytes(), (fixtures / "stock.mjz").read_bytes(), urdf)
    panda = (fixtures / "panda").is_dir()
    for name in ("stock", "controllers", "pusht", *(["panda"] if panda else [])):
        export(fixtures / name, temporary / name, task_seed=7)
    export(binary, temporary / "mixed-joints-mjb")
    export(urdf / "arm.urdf", temporary / "urdf-mjb")
    export(urdf / "arm.urdf", temporary / "urdf-mjz", format="mjz")
    for strip_path in ("true", "false"):
        source = fixtures / "urdf-meshes" / f"strip-{strip_path}.urdf"
        target = temporary / f"urdf-meshes-{strip_path}"
        export(source, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        compiled = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        upstream = mujoco.MjModel.from_binary_path(str(source.with_suffix(".mjb")))
        assert [compiled.mesh(i).name for i in range(compiled.nmesh)] == [
            upstream.mesh(i).name for i in range(upstream.nmesh)
        ]
        assert compiled.geom_dataid.tolist() == upstream.geom_dataid.tolist()
    for integrator in ("Euler", "RK4", "implicitfast"):
        source = fixtures / "mocap" / f"{integrator}.xml"
        bundle = temporary / f"mocap-source-{integrator}"
        bundle.mkdir()
        shutil.copyfile(source, bundle / "model.xml")
        target = temporary / f"mocap-{integrator}"
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        compiled = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        upstream = mujoco.MjModel.from_binary_path(str(source.with_suffix(".mjb")))
        assert compiled.nmocap == upstream.nmocap == 2
        for field in ("body_mocapid", "body_parentid", "body_weldid"):
            assert getattr(compiled, field).tolist() == getattr(upstream, field).tolist(), (integrator, field)
        for field in ("key_mpos", "key_mquat"):
            assert max(abs(getattr(compiled, field) - getattr(upstream, field)).ravel()) < 1e-12, (integrator, field)
        data = mujoco.MjData(compiled)
        mujoco.mj_resetDataKeyframe(compiled, data, 1)
        for _ in range(9):
            mujoco.mj_step(compiled, data)
        samples = json.loads(source.with_suffix(".json").read_text())["samples"]
        checkpoint = next(item for item in samples if item["tick"] == 9)
        assert max(abs(data.qpos - checkpoint["qpos"])) < 1e-8
        assert max(abs(data.qvel - checkpoint["qvel"])) < 1e-8
    for case in ("degrees", "radians", "scaled"):
        source = fixtures / "rigid-frames" / f"{case}.xml"
        bundle = temporary / f"rigid-frames-source-{case}"
        bundle.mkdir()
        shutil.copyfile(source, bundle / "model.xml")
        target = temporary / f"rigid-frames-{case}"
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        compiled = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        upstream = mujoco.MjModel.from_binary_path(str(source.with_suffix(".mjb")))
        for field in (
            "qpos0", "body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_inertia",
            "jnt_pos", "jnt_axis", "dof_damping", "geom_pos", "geom_quat", "geom_size",
            "site_pos", "site_quat", "site_size", "cam_pos", "cam_quat", "light_pos", "light_dir",
            "actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange", "light_range",
        ):
            actual, expected = getattr(compiled, field), getattr(upstream, field)
            if field.endswith("quat"):
                error = max(min(max(abs(a - b)), max(abs(a + b))) for a, b in zip(actual, expected))
            else:
                error = max(abs(actual - expected).ravel())
            assert error < 1e-9, (case, field, error)
        data = mujoco.MjData(compiled)
        reference = json.loads(source.with_suffix(".json").read_text())
        data.qpos[:] = reference["state"]["qpos"]
        data.qvel[:] = reference["state"]["qvel"]
        data.ctrl[:] = reference["state"]["ctrl"]
        for _ in range(30):
            mujoco.mj_step(compiled, data)
        sample = reference["samples"][-1]
        assert max(abs(data.qpos - sample["qpos"])) < 1e-8
        assert max(abs(data.qvel - sample["qvel"])) < 1e-8

    source = fixtures / "rigid-frames" / "anisotropic.xml"
    bundle = temporary / "anisotropic-source"
    bundle.mkdir()
    shutil.copyfile(source, bundle / "model.xml")
    target = temporary / "anisotropic"
    export(bundle, target)
    compiled = mujoco.MjModel.from_binary_path(str(target / "world/model.mjb"))
    upstream = mujoco.MjModel.from_binary_path(str(source.with_suffix(".mjb")))
    for field in ("geom_size", "site_size", "body_ipos", "body_mass", "body_inertia", "key_qpos", "key_ctrl"):
        assert max(abs(getattr(compiled, field) - getattr(upstream, field)).ravel()) < 1e-9, field

    references = fixtures / "frame-references"
    export(references, temporary / "frame-references")
    compiled = mujoco.MjModel.from_binary_path(str(temporary / "frame-references/world/model.mjb"))
    upstream = mujoco.MjModel.from_binary_path(str(references / "upstream.mjb"))
    for field in (
        "wrap_prm", "tendon_range", "tendon_actfrcrange", "tendon_lengthspring", "tendon_stiffness",
        "tendon_stiffnesspoly", "tendon_damping", "tendon_dampingpoly", "tendon_armature",
        "tendon_frictionloss", "tendon_margin", "tendon_solimp_lim",
        "tendon_solimp_fri", "tendon_width", "actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange",
        "actuator_gear", "eq_data", "eq_solimp", "pair_friction", "pair_margin", "pair_gap", "pair_solimp",
    ):
        assert max(abs(getattr(compiled, field) - getattr(upstream, field)).ravel()) < 1e-8, field

    for fuse in ("false", "true"):
        source = fixtures / "view-tracking" / f"fuse-{fuse}.xml"
        bundle = temporary / f"view-tracking-source-{fuse}"
        bundle.mkdir()
        shutil.copyfile(source, bundle / "model.xml")
        target = temporary / f"view-tracking-{fuse}"
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        compiled = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        upstream = mujoco.MjModel.from_binary_path(str(source.with_suffix(".mjb")))
        for field in ("cam_mode", "cam_bodyid", "cam_targetbodyid", "light_mode", "light_bodyid",
                      "light_targetbodyid", "light_type", "light_active", "light_castshadow"):
            assert getattr(compiled, field).tolist() == getattr(upstream, field).tolist(), (fuse, field)
        for field in ("cam_pos0", "cam_poscom0", "cam_mat0", "light_pos0", "light_poscom0", "light_dir0"):
            assert max(abs(getattr(compiled, field) - getattr(upstream, field)).ravel()) < 1e-10, (fuse, field)
        data = mujoco.MjData(compiled)
        mujoco.mj_resetDataKeyframe(compiled, data, 0)
        mujoco.mj_forward(compiled, data)
        sample = json.loads(source.with_suffix(".json").read_text())[1]
        for field, values in (
            ("camera_positions", data.cam_xpos),
            ("camera_rotations", data.cam_xmat),
            ("light_positions", data.light_xpos[compiled.light_active]),
            ("light_directions", data.light_xdir[compiled.light_active]),
        ):
            assert max(abs(values - sample[field]).ravel()) < 1e-10, (fuse, field)

    aiming = temporary / "aiming-source"
    aiming.mkdir()
    (aiming / "model.xml").write_text("""<mujoco model="aiming camera and light">
      <worldbody>
        <camera name="Tracking camera" mode="targetbody" target="subject" pos="0 -2 .5" fovy="30"/>
        <light type="directional" mode="targetbody" target="subject"
          pos="0 -1 1.2" dir="0 -1 1" diffuse="1 1 1"/>
        <body name="subject" pos=".34 0 .18">
          <geom type="sphere" size=".19" rgba=".9 .04 .035 1"/>
        </body>
      </worldbody>
    </mujoco>""")
    export(aiming, temporary / "aiming")
    spatial_equalities = fixtures / "spatial-equalities"
    for case in ("body-connect", "site-connect", "body-weld", "relative-weld", "site-weld", "disabled", "inactive"):
        bundle = temporary / f"equality-source-{case}"
        bundle.mkdir()
        shutil.copyfile(spatial_equalities / f"{case}.xml", bundle / "model.xml")
        target = temporary / f"equality-{case}"
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        compiled = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        upstream = mujoco.MjModel.from_binary_path(str(spatial_equalities / f"{case}.mjb"))
        for field in ("eq_type", "eq_objtype", "eq_obj1id", "eq_obj2id", "eq_active0"):
            assert getattr(compiled, field).tolist() == getattr(upstream, field).tolist(), (case, field)
        assert compiled.opt.disableflags == upstream.opt.disableflags
        assert compiled.nemax == upstream.nemax
        for field in ("eq_data", "eq_solref", "eq_solimp"):
            assert max(abs(getattr(compiled, field) - getattr(upstream, field)).ravel()) < 1e-12, (case, field)
        data = mujoco.MjData(compiled)
        mujoco.mj_resetDataKeyframe(compiled, data, 0)
        for _ in range(16):
            mujoco.mj_step(compiled, data)
        samples = json.loads((spatial_equalities / f"{case}.json").read_text())
        checkpoint = next(item for item in samples if item["tick"] == 16)
        assert max(abs(data.qpos - checkpoint["qpos"])) < 1e-8
        assert max(abs(data.qvel - checkpoint["qvel"])) < 1e-8
    orientation_actuators = fixtures / "orientation-actuators"
    for integrator in ("Euler", "RK4", "implicitfast"):
        bundle = temporary / f"orientation-actuators-source-{integrator}"
        bundle.mkdir()
        shutil.copyfile(orientation_actuators / f"{integrator}.xml", bundle / "model.xml")
        target = temporary / f"orientation-actuators-{integrator}"
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        compiled = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        upstream = mujoco.MjModel.from_binary_path(str(orientation_actuators / f"{integrator}.mjb"))
        for field in (
            "actuator_trntype", "actuator_trnid", "actuator_ctrladr", "actuator_ctrlnum",
            "actuator_ctrlspec", "actuator_outadr", "actuator_outnum", "actuator_gear",
            "actuator_lengthrange", "sensor_dim", "sensor_adr",
        ):
            assert getattr(compiled, field).tolist() == getattr(upstream, field).tolist(), field
        assert compiled.nJmom == upstream.nJmom
        for field in ("actuator_acc0", "actuator_length0", "actuator_biasprm"):
            assert max(abs(getattr(compiled, field) - getattr(upstream, field)).ravel()) < 1e-10, field
        data = mujoco.MjData(compiled)
        mujoco.mj_resetDataKeyframe(compiled, data, 0)
        for _ in range(15):
            mujoco.mj_step(compiled, data)
        reference = json.loads((orientation_actuators / f"{integrator}.json").read_text())
        checkpoint = next(point for point in reference if point["tick"] == 15)
        assert max(abs(data.qpos - checkpoint["qpos"])) < 1e-8
        assert max(abs(data.qvel - checkpoint["qvel"])) < 1e-8
    site_actuators = fixtures / "site-actuators"
    for integrator in ("Euler", "RK4", "implicitfast"):
        bundle = temporary / f"site-actuators-source-{integrator}"
        bundle.mkdir()
        shutil.copyfile(site_actuators / f"{integrator}.xml", bundle / "model.xml")
        target = temporary / f"site-actuators-{integrator}"
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        model = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        upstream = mujoco.MjModel.from_binary_path(str(site_actuators / f"{integrator}.mjb"))
        for field in ("actuator_trntype", "actuator_trnid", "actuator_cranklength", "actuator_gear"):
            assert getattr(model, field).tolist() == getattr(upstream, field).tolist(), field
        assert model.nJmom == upstream.nJmom
        assert max(abs(model.actuator_acc0 - upstream.actuator_acc0)) < 1e-10
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        for _ in range(13):
            mujoco.mj_step(model, data)
        reference = json.loads((site_actuators / f"{integrator}.json").read_text())
        checkpoint = next(point for point in reference if point["tick"] == 13)
        assert max(abs(data.qpos - checkpoint["qpos"])) < 1e-8
        assert max(abs(data.qvel - checkpoint["qvel"])) < 1e-8
    joint_actuators = fixtures / "joint-actuators"
    for integrator in ("Euler", "RK4", "implicitfast"):
        bundle = temporary / f"joint-actuators-source-{integrator}"
        bundle.mkdir()
        shutil.copyfile(joint_actuators / f"{integrator}.xml", bundle / "model.xml")
        target = temporary / f"joint-actuators-{integrator}"
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        model = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        upstream = mujoco.MjModel.from_binary_path(str(joint_actuators / f"{integrator}.mjb"))
        for field in ("actuator_trntype", "actuator_gear", "body_simple", "dof_simplenum", "M_colind"):
            assert getattr(model, field).tolist() == getattr(upstream, field).tolist(), field
        assert max(abs(model.dof_M0 - upstream.dof_M0)) < 1e-10
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        for _ in range(15):
            mujoco.mj_step(model, data)
        reference = json.loads((joint_actuators / f"{integrator}.json").read_text())
        checkpoint = next(point for point in reference if point["tick"] == 15)
        assert max(abs(data.qpos - checkpoint["qpos"])) < 1e-8
        assert max(abs(data.qvel - checkpoint["qvel"])) < 1e-8
    actuator_cases = ("Euler", "RK4", "implicitfast", "Euler-scaled", "RK4-scaled", "implicitfast-scaled", "anisotropic")

    def check_actuator_export(model, path):
        upstream = mujoco.MjModel.from_binary_path(str(path))
        for field in (
            "actuator_gainprm", "actuator_biasprm", "actuator_dynprm", "actuator_ctrlrange",
            "actuator_actrange", "actuator_forcerange", "actuator_damping", "actuator_dampingpoly",
            "actuator_armature", "key_act", "key_ctrl",
        ):
            assert max(abs(getattr(model, field) - getattr(upstream, field)).ravel()) < 1e-9, (path, field)

    dc = fixtures / "dcmotor"
    for integrator in actuator_cases:
        bundle = temporary / f"dcmotor-source-{integrator}"
        bundle.mkdir()
        shutil.copyfile(dc / f"{integrator}.xml", bundle / "model.xml")
        target = temporary / f"dcmotor-{integrator}"
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        model = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        check_actuator_export(model, dc / f"{integrator}.mjb")
        assert model.actuator_ctrlnum.tolist() == [4, 0, 1, 1, 1]
        assert model.actuator_actnum.tolist() == [5, 0, 1, 0, 0]
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        for _ in range(16):
            mujoco.mj_step(model, data)
        reference = json.loads((dc / f"{integrator}.json").read_text())
        checkpoint = next(point for point in reference if point["tick"] == 16)
        assert max(abs(data.act - checkpoint["act"])) < 1e-9
        assert max(abs(data.qvel - checkpoint["qvel"])) < 1e-9
    pid = fixtures / "pid"
    for integrator in actuator_cases:
        bundle = temporary / f"pid-source-{integrator}"
        bundle.mkdir()
        shutil.copyfile(pid / f"{integrator}.xml", bundle / "model.xml")
        target = temporary / f"pid-{integrator}"
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        model = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        check_actuator_export(model, pid / f"{integrator}.mjb")
        assert model.actuator_ctrlnum.tolist() == [3, 2, 2, 1, 1]
        assert model.actuator_actnum.tolist() == [2, 0, 1, 0, 0]
        expected = json.loads((pid / f"{integrator}.json").read_text())
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        for _ in range(19):
            mujoco.mj_step(model, data)
        checkpoint = next(point for point in expected if point["tick"] == 19)
        assert max(abs(data.act - checkpoint["act"])) < 1e-10
        assert max(abs(data.qvel - checkpoint["qvel"])) < 1e-9
    muscles = fixtures / "muscles"
    for name in ("explicit", "limited", "automatic"):
        bundle = temporary / f"muscles-source-{name}"
        bundle.mkdir()
        shutil.copyfile(muscles / f"{name}.xml", bundle / "model.xml")
        target = temporary / f"muscles-{name}"
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        model = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        expected = json.loads((muscles / f"{name}.json").read_text())
        for actual, wanted in zip(model.actuator_lengthrange, expected["ranges"], strict=True):
            assert max(abs(a - b) for a, b in zip(actual, wanted, strict=True)) < 1e-8
        assert max(abs(model.actuator_acc0 - expected["acceleration"])) < 1e-10
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        checkpoint = expected["checkpoints"][0]
        assert max(abs(data.qacc - checkpoint["qacc"])) < 1e-8
        assert max(abs(data.sensordata - checkpoint["sensors"])) < 1e-8
    activation = fixtures / "activation"
    for integrator in ("Euler", "RK4", "implicitfast"):
        bundle = temporary / f"activation-source-{integrator}"
        bundle.mkdir()
        shutil.copyfile(activation / f"{integrator}.xml", bundle / "model.xml")
        target = temporary / f"activation-{integrator}"
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        model = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        expected = json.loads((activation / f"{integrator}.json").read_text())
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        for _ in range(20):
            mujoco.mj_step(model, data)
        checkpoint = next(point for point in expected if point["tick"] == 20)
        assert max(abs(data.act - checkpoint["act"])) < 1e-10
        assert max(abs(data.qvel - checkpoint["qvel"])) < 1e-9
    gravity = fixtures / "gravity"
    for entry in ("compensation.xml", "unpowered.xml", "negative.xml", "disabled.urdf"):
        source = gravity / entry
        target = temporary / f"gravity-{source.stem}"
        bundle = source
        if source.suffix == ".xml":
            bundle = temporary / f"gravity-source-{source.stem}"
            bundle.mkdir()
            shutil.copyfile(source, bundle / "model.xml")
        export(bundle, target)
        world = target / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        model = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        expected = json.loads(source.with_suffix(".json").read_text())
        assert model.opt.gravity.tolist() == expected["gravity"]
        assert model.opt.disableflags == expected["disableflags"]
        assert model.body_gravcomp.tolist() == expected["body_gravcomp"]
        assert model.jnt_actgravcomp.tolist() == expected["jnt_actgravcomp"]
        assert model.ngravcomp == expected["ngravcomp"]
        assert model.flg_gravcomp == expected["flg_gravcomp"]
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for a, b in zip(data.qacc, expected["checkpoints"][0]["qacc"], strict=True):
            assert abs(a - b) < 1e-7, (entry, a, b)
    urdf_inertia = fixtures / "urdf-inertia"
    for name in ("bounded", "welded", "balanced"):
        export(urdf_inertia / f"{name}.urdf", temporary / name)
        binaries = temporary / name / "world"
        assert {file.name for file in binaries.iterdir()} == {"model.mjb"}
        compiled = mujoco.MjModel.from_binary_path(str(binaries / "model.mjb"))
        reference = json.loads((urdf_inertia / f"{name}.json").read_text())
        assert [compiled.body(i).name for i in range(compiled.nbody)] == reference["names"]
        rotation = mujoco.MjData(compiled).xmat[0].copy()
        for i, (mass, center, expected_tensor) in enumerate(zip(
            reference["masses"], reference["centers"], reference["tensors"], strict=True
        )):
            assert abs(compiled.body_mass[i] - mass) < 1e-10
            assert max(abs(compiled.body_ipos[i] - center)) < 1e-10
            mujoco.mju_quat2Mat(rotation, compiled.body_iquat[i])
            matrix = rotation.reshape(3, 3)
            tensor = ((matrix * compiled.body_inertia[i]) @ matrix.T).ravel()
            assert max(abs(tensor - expected_tensor)) < 1e-10
    free_alignment = fixtures / "free-alignment"
    aligned_source = temporary / "aligned-source"
    aligned_source.mkdir()
    shutil.copyfile(free_alignment / "aligned.xml", aligned_source / "model.xml")
    for name, source in (("aligned", aligned_source), ("floating", free_alignment / "floating.urdf")):
        export(source, temporary / name)
        world = temporary / name / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        compiled = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        reference = json.loads((free_alignment / f"{name}.json").read_text())
        assert max(abs(compiled.qpos0 - reference["default"])) < 1e-9
        assert compiled.jnt_group.tolist() == reference["joint_groups"]
        data = mujoco.MjData(compiled)
        mujoco.mj_forward(compiled, data)
        for (name, positions, orientations) in (
            ("geom", data.geom_xpos, data.geom_xmat),
            ("site", data.site_xpos, data.site_xmat),
            ("camera", data.cam_xpos, data.cam_xmat),
            ("light", data.light_xpos, data.light_xdir),
        ):
            for actual, expected in zip((positions, orientations), reference["frames"][name], strict=True):
                assert all(abs(a - b) < 1e-8 for a, b in zip(actual.ravel(), expected, strict=True)), name
        assert compiled.nkey == len(reference["keys"])
        for index, key in enumerate(reference["keys"]):
            assert compiled.key(index).name == key["name"]
            mujoco.mj_resetDataKeyframe(compiled, data, index)
            assert abs(data.time - key["time"]) < 1e-9
            assert max(abs(data.qpos - key["qpos"])) < 1e-9
            assert max(abs(data.qvel - key["qvel"])) < 1e-9
    for name in ("limited", "full", "small"):
        export(fixtures / "mesh-hulls" / f"{name}.mjb", temporary / f"{name}-hull")
    mesh_inertia = fixtures / "mesh-inertia"
    fitted_source = temporary / "fitted-source"
    fitted_source.mkdir()
    shutil.copyfile(mesh_inertia / "fits.xml", fitted_source / "model.xml")
    shutil.copytree(mesh_inertia / "assets", fitted_source / "assets")
    for name, source, entry in (
        ("mesh-inertia", mesh_inertia, "model"),
        ("mesh-fitting", fitted_source, "fits"),
        ("concave-urdf", mesh_inertia / "concave.urdf", "concave"),
    ):
        export(source, temporary / name)
        world = temporary / name / "world"
        assert {file.name for file in world.iterdir()} == {"model.mjb"}
        compiled = mujoco.MjModel.from_binary_path(str(world / "model.mjb"))
        reference = json.loads((mesh_inertia / f"{entry}.json").read_text())
        for array, expected in (
            (compiled.body_mass, reference["mass"]),
            (compiled.body_inertia, reference["inertia"]),
            (compiled.mesh_pos, reference["geometry"]["offset"]),
            (compiled.mesh_scale, reference["geometry"]["scale"]),
            (compiled.geom_aabb, reference["geometry"]["aabb"]),
            (compiled.geom_rbound, reference["geometry"]["rbound"]),
        ):
            assert all(abs(a - b) < 1e-8 for a, b in zip(array.ravel(), expected, strict=True)), name
    export(fixtures / "sensors", temporary / "sensors")
    textures = fixtures / "textures"
    export(textures, temporary / "textures")
    texture_world = temporary / "textures/world"
    assert {path.name for path in texture_world.iterdir()} == {"model.mjb"}
    compiled = mujoco.MjModel.from_binary_path(str(texture_world / "model.mjb"))
    reference = json.loads((textures / "reference.json").read_text())
    assert compiled.mat_texid.tolist() == reference["material_textures"]
    assert compiled.tex_data.tolist() == [byte for texture in reference["textures"] for byte in texture["pixels"]]
    mesh_assets = fixtures / "mesh-assets"
    export(mesh_assets, temporary / "mesh-assets")
    mesh_world = temporary / "mesh-assets/world"
    assert {file.name for file in mesh_world.iterdir()} == {"model.mjb"}
    compiled = mujoco.MjModel.from_binary_path(str(mesh_world / "model.mjb"))
    reference = json.loads((mesh_assets / "reference.json").read_text())
    assert compiled.nmesh == len(reference["meshes"])
    assert compiled.nmeshtexcoord == 8
    data = mujoco.MjData(compiled)
    mujoco.mj_forward(compiled, data)
    assert max(abs(data.qacc - reference["qacc"])) < 1e-6
    shading = temporary / "mesh-shading-source"
    shading.mkdir()
    (shading / "model.xml").write_text("""<mujoco model="mesh shading">
      <asset>
        <mesh name="up" vertex="0 0 0 .3 0 0 0 .3 0 0 0 .2"
              normal="0 0 1 0 0 1 0 0 1 0 0 1" texcoord="0 0 1 0 0 1 1 1"/>
        <mesh name="down" vertex="0 0 0 .3 0 0 0 .3 0 0 0 .2"
              normal="0 0 -1 0 0 -1 0 0 -1 0 0 -1" texcoord="0 0 1 0 0 1 1 1"/>
      </asset>
      <worldbody>
        <light directional="true" dir="0 0 -1" ambient=".04 .04 .04" diffuse=".96 .96 .96"/>
        <geom type="mesh" mesh="up" pos="-.3 0 0" rgba="1 0 0 1"/>
        <geom type="mesh" mesh="down" pos=".15 0 0" rgba="0 1 0 1"/>
      </worldbody>
    </mujoco>""")
    export(shading, temporary / "mesh-shading")
    geometry = fixtures / "geometry"
    ellipsoid = temporary / "ellipsoid-source"
    ellipsoid.mkdir()
    shutil.copyfile(geometry / "ellipsoid.xml", ellipsoid / "model.xml")
    export(ellipsoid, temporary / "ellipsoid")
    export(geometry / "planar.urdf", temporary / "planar")
    compiled = mujoco.MjModel.from_binary_path(str(temporary / "ellipsoid/world/model.mjb"))
    assert compiled.geom("shell").type[0] == mujoco.mjtGeom.mjGEOM_ELLIPSOID
    reference = json.loads((geometry / "ellipsoid.json").read_text())
    data = mujoco.MjData(compiled)
    data.qvel[:] = reference["velocity"]
    mujoco.mj_forward(compiled, data)
    assert all(
        abs(value - target) < 1e-6
        for value, target in zip(data.qacc, reference["checkpoints"][0]["qacc"], strict=True)
    )
    contacts = fixtures / "contacts"
    contact_source = temporary / "contact-source"
    contact_source.mkdir()
    shutil.copyfile(contacts / "configured.xml", contact_source / "model.xml")
    export(contact_source, temporary / "contact")
    export(contacts / "urdf-parent.urdf", temporary / "urdf-parent")
    compiled = mujoco.MjModel.from_binary_path(str(temporary / "contact/world/model.mjb"))
    assert compiled.pair("tread").id == 0
    assert mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_EXCLUDE, "ignore_obstacle") >= 0
    assert compiled.pair_solreffriction[0].tolist() == [.05, 1.]
    reference = json.loads((contacts / "configured.json").read_text())
    data = mujoco.MjData(compiled)
    data.qvel[:] = reference["velocity"]
    mujoco.mj_forward(compiled, data)
    assert data.ncon == 4
    assert all(
        abs(value - target) < 1e-6
        for value, target in zip(data.qacc, reference["checkpoints"][0]["qacc"], strict=True)
    )
    tendons = fixtures / "tendons"
    tendon_source = temporary / "tendon-source"
    tendon_source.mkdir()
    shutil.copyfile(tendons / "implicitfast.xml", tendon_source / "model.xml")
    export(tendon_source, temporary / "tendons")
    export(fixtures / "spatial-tendons", temporary / "spatial-tendons")
    terrain = fixtures / "terrain"
    scaled = fixtures / "scaled-assets"
    export(scaled, temporary / "scaled-assets")
    scaled_world = temporary / "scaled-assets/world"
    assert {file.name for file in scaled_world.iterdir()} == {"model.mjb"}
    compiled = mujoco.MjModel.from_binary_path(str(scaled_world / "model.mjb"))
    reference = json.loads((scaled / "reference.json").read_text())
    assert [compiled.mesh(i).name for i in range(compiled.nmesh)] == reference["mesh_names"]
    assert compiled.geom_dataid.tolist() == reference["geom_dataid"]
    assert compiled.site_dataid.tolist() == reference["site_dataid"]
    assert [compiled.hfield(i).name for i in range(compiled.nhfield)] == [
        field["name"] for field in reference["hfields"]
    ]
    for i, field in enumerate(reference["hfields"]):
        assert max(abs(compiled.hfield_size[i] - field["size"])) < 1e-10
        assert compiled.hfield(i).data.ravel().tolist() == field["samples"]
    export(terrain, temporary / "terrain")
    terrain_world = temporary / "terrain/world"
    assert {file.name for file in terrain_world.iterdir()} == {"model.mjb"}
    compiled = mujoco.MjModel.from_binary_path(str(terrain_world / "model.mjb"))
    reference = json.loads((terrain / "reference.json").read_text())
    assert compiled.nhfield == len(reference["heights"])
    for i, samples in enumerate(reference["heights"]):
        assert compiled.hfield(i).data.ravel().tolist() == samples
    data = mujoco.MjData(compiled)
    data.qvel[:] = reference["velocity"]
    data.qfrc_applied[:] = reference["applied"]
    mujoco.mj_forward(compiled, data)
    assert all(
        abs(value - target) < 1e-6
        for value, target in zip(data.qacc, reference["checkpoints"][0]["qacc"], strict=True)
    )
    tendon_binary = temporary / "tendons/world/model.mjb"
    compiled = mujoco.MjModel.from_binary_path(str(tendon_binary))
    assert compiled.tendon("driven").id == 0
    assert compiled.actuator("servo").id == 1
    reference = json.loads((tendons / "implicitfast.json").read_text())
    data = mujoco.MjData(compiled)
    data.qpos[:] = reference["initial"]["qpos"]
    data.qvel[:] = reference["initial"]["qvel"]
    data.ctrl[:] = reference["initial"]["ctrl"]
    for tick in range(31):
        if tick == 10:
            data.ctrl[:] = reference["released"]
        for checkpoint in reference["checkpoints"]:
            if tick == checkpoint["tick"]:
                mujoco.mj_forward(compiled, data)
                assert all(
                    abs(value - target) < 1e-6
                    for value, target in zip(data.sensordata, checkpoint["sensors"], strict=True)
                )
        mujoco.mj_step(compiled, data)
    urdf_binary = temporary / "urdf-mjb/world/model.mjb"
    assert model_name(urdf_binary.read_bytes()) == "reference arm"
    assert mujoco.MjModel.from_binary_path(str(urdf_binary)).nuserdata == 3
    assert {file.name for file in (temporary / "urdf-mjz/world").iterdir()} == {"model.mjz"}
    short = temporary / "short"
    shutil.copytree(fixtures / "pusht", short)
    document = ElementTree.parse(short / "model.xml")
    task_text = document.find("./custom/text[@name='mujoco_world.task']")
    metadata = json.loads(task_text.attrib["data"])
    metadata["task"]["horizon"] = 2
    task_text.set("data", json.dumps(metadata))
    document.write(short / "model.xml", encoding="utf-8")
    export(short, temporary / "episode", task_seed=7, format="mjz")
    assert {file.name for file in (temporary / "episode/world").iterdir()} == {"model.mjz"}

    handler = partial(SimpleHTTPRequestHandler, directory=temporary)
    project = Path(__file__).resolve().parents[3]
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, source_server(project / "examples") as source:
        Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        wasm, = (temporary / "pusht/assets").glob("*.wasm")
        with urllib.request.urlopen(f"{base}/pusht/assets/{wasm.name}") as response:
            assert response.headers.get_content_type() == "application/wasm"
            assert response.read().startswith(b"\0asm")
        profile = temporary / "chrome"
        binary = os.environ.get("CHROMIUM", "chromium")
        args = [
            binary, "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
            "--enable-unsafe-swiftshader", "--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader",
            "--use-angle=swiftshader", "--use-vulkan=swiftshader", "--enable-features=Vulkan", "--no-first-run",
            "--disable-gpu-sandbox", "--enable-logging=stderr",
            "--remote-debugging-port=0", f"--user-data-dir={profile}", "about:blank",
        ]
        with (temporary / "chromium.log").open("w+") as log:
            process = subprocess.Popen(args, stdout=log, stderr=log)
            try:
                deadline = time.monotonic() + 15
                port_file = profile / "DevToolsActivePort"
                while not port_file.exists() and time.monotonic() < deadline and process.poll() is None:
                    time.sleep(0.05)
                if not port_file.exists():
                    log.seek(0)
                    raise AssertionError(log.read())
                port = port_file.read_text().splitlines()[0]
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list") as response:
                    target = next(item["webSocketDebuggerUrl"] for item in json.load(response) if item["type"] == "page" and item["url"] == "about:blank")
                with connect(target) as socket:
                    browser = Chrome(socket)
                    browser.call("Runtime.enable")
                    browser.call("Page.enable")
                    browser.call("Emulation.setFocusEmulationEnabled", enabled=True)
                    for name, title in (
                        ("ellipsoid", "ellipsoid geometry"), ("planar", "downward planar joint"),
                        ("contact", "contact configuration"), ("urdf-parent", "urdf parent contact"),
                        ("mesh-assets", "mesh assets"),
                        ("bounded", "bounded URDF inertia"), ("welded", "massless URDF link"),
                        ("balanced", "balanced URDF inertia"),
                        ("aligned", "free joint alignment"), ("floating", "aligned floating URDF"),
                        ("mesh-inertia", "mesh inertia modes"), ("mesh-fitting", "fitted mesh primitives"),
                        ("concave-urdf", "concave URDF inertia"),
                    ):
                        browser.load(f"{base}/{name}/", title)
                        browser.click("step")
                        browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                    for name in ("limited", "full", "small"):
                        browser.load(f"{base}/{name}-hull/", f"{name} collision hull")
                        browser.click("step")
                        browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                        browser.click("step")
                        velocity = read_sensors(browser)[0][1][0]
                        if name == "limited":
                            assert velocity == 0, velocity
                        else:
                            assert velocity > 0.1, (name, velocity)
                    browser.load(f"{base}/gravity-disabled/", "disabled gravity")
                    browser.click("step")
                    browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                    browser.load(f"{base}/gravity-compensation/", "gravity compensation")
                    check_sensors(browser, fixtures / "gravity" / "compensation.mjb")
                    for integrator in ("Euler", "RK4", "implicitfast"):
                        browser.load(f"{base}/activation-{integrator}/", f"actuator activation {integrator}")
                        check_sensors(
                            browser,
                            fixtures / "activation" / f"{integrator}.mjb",
                            controls=[-.4, .54, 1.1, -.35, .17],
                        )
                    for name in ("explicit", "limited", "automatic"):
                        browser.load(f"{base}/muscles-{name}/", f"muscles {name}")
                        check_sensors(browser, fixtures / "muscles" / f"{name}.mjb", controls=[.35, .72])
                    for integrator in actuator_cases:
                        browser.load(f"{base}/pid-{integrator}/", f"PID {integrator}")
                        names = browser.eval('Array.from(document.querySelectorAll("#inputs label span"), label => label.textContent)')
                        assert names == [
                            "servo position", "servo velocity", "servo feedforward",
                            "velocity velocity", "velocity feedforward", "early position",
                            "early feedforward", "inherit", "motor",
                        ], names
                        check_sensors(
                            browser, fixtures / "pid" / f"{integrator}.mjb",
                            controls=[.5, -.6, .5, .4, -.3, .5, -.13, .8, .23],
                        )
                    for integrator in actuator_cases:
                        browser.load(f"{base}/dcmotor-{integrator}/", f"DC motor {integrator}")
                        names = browser.eval('Array.from(document.querySelectorAll("#inputs label span"), label => label.textContent)')
                        assert names == [
                            "closed loop position", "closed loop velocity", "closed loop feedforward",
                            "closed loop voltage", "terminal", "raw", "direct",
                        ], names
                        check_sensors(
                            browser, fixtures / "dcmotor" / f"{integrator}.mjb",
                            controls=[.6, .3, .45, .3, 1.4, -.7, .23],
                        )
                    for integrator in ("Euler", "RK4", "implicitfast"):
                        browser.load(f"{base}/joint-actuators-{integrator}/", f"joint actuators {integrator}")
                        check_sensors(
                            browser, fixtures / "joint-actuators" / f"{integrator}.mjb",
                            controls=[.28, -.25, -2.91, -3.58, .23, -.17, .61],
                        )
                    for integrator in ("Euler", "RK4", "implicitfast"):
                        browser.load(f"{base}/site-actuators-{integrator}/", f"site actuators {integrator}")
                        check_sensors(
                            browser, fixtures / "site-actuators" / f"{integrator}.mjb",
                            controls=[.51, .31, -.15, -2.81, .24, -.18, .3],
                        )
                    for integrator in ("Euler", "RK4", "implicitfast"):
                        browser.load(
                            f"{base}/orientation-actuators-{integrator}/",
                            f"orientation actuators {integrator}",
                        )
                        browser.click("step")
                        browser.wait('parseFloat(document.getElementById("time").value) === 0.004')
                        check_sensors(
                            browser, fixtures / "orientation-actuators" / f"{integrator}.mjb",
                            controls=[.55, -.31, .28, .21, -.34, .72, .51, 2.7, .23, -.7, .17],
                        )
                    for case in ("body-connect", "site-connect", "body-weld", "relative-weld", "site-weld"):
                        browser.load(f"{base}/equality-{case}/", f"spatial equality {case}")
                        browser.click("step")
                        browser.wait('parseFloat(document.getElementById("time").value) === 0.003')
                        check_sensors(browser, fixtures / "spatial-equalities" / f"{case}.mjb", controls=())
                    for integrator in ("Euler", "RK4", "implicitfast"):
                        browser.load(f"{base}/mocap-{integrator}/", f"mocap weld {integrator}")
                        browser.click("step")
                        browser.wait('parseFloat(document.getElementById("time").value) === 0.003')
                        check_sensors(browser, fixtures / "mocap" / f"{integrator}.mjb", controls=())
                        check_mocap_drag(browser, fixtures / "mocap" / f"{integrator}.mjb")
                    for case in ("degrees", "radians", "scaled"):
                        browser.load(f"{base}/rigid-frames-{case}/", f"rigid frames {case}")
                        browser.click("step")
                        browser.wait('parseFloat(document.getElementById("time").value) === 0.003')
                        check_sensors(browser, fixtures / "rigid-frames" / f"{case}.mjb", controls=[.41, -.13])
                    browser.load(f"{base}/anisotropic/", "anisotropic frames")
                    check_sensors(browser, fixtures / "rigid-frames" / "anisotropic.mjb", controls=[.14])
                    browser.load(f"{base}/scaled-assets/", "scaled mesh and terrain instances")
                    browser.click("step")
                    browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                    check_sensors(browser, fixtures / "scaled-assets" / "upstream.mjb", controls=())
                    browser.load(f"{base}/frame-references/", "scaled tendon and equality references")
                    check_sensors(browser, fixtures / "frame-references" / "upstream.mjb", controls=[.23, -.02])
                    for fuse in ("false", "true"):
                        browser.load(f"{base}/view-tracking-{fuse}/", f"camera and light tracking {fuse}")
                        check_sensors(browser, fixtures / "view-tracking" / f"fuse-{fuse}.mjb", controls=())
                    browser.load(f"{base}/aiming/", "aiming camera and light")
                    browser.eval("""(async () => {
                        const camera = document.getElementById("camera");
                        camera.value = "0";
                        camera.dispatchEvent(new Event("change", {bubbles: true}));
                        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
                    })()""")
                    assert colored_pixels(browser, "r > 150 && g < 65 && b < 65") > 500
                    browser.load(f"{base}/mesh-shading/", "mesh shading")
                    assert colored_pixels(browser, "r > 195 && g < 10 && b < 10") > 200
                    assert colored_pixels(browser, "g > 7 && g < 85 && r < 8 && b < 8") > 200
                    browser.load(f"{base}/textures/", "textured assets")
                    browser.click("step")
                    browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                    assert colored_pixels(browser, "r > 190 && g < 55 && b < 65") > 200
                    assert colored_pixels(browser, "g > 190 && r < 55 && b < 65") > 200
                    assert colored_pixels(browser, "b > 170 && r > 150 && g < 70") > 100
                    assert colored_pixels(browser, "r < 50 && g > 115 && b > 115 && Math.abs(g - b) < 45") > 4000
                    browser.load(f"{base}/sensors/", "sensor frames")
                    check_sensors(browser, temporary / "sensors/world/model.mjb")
                    browser.load(f"{base}/tendons/", "fixed tendon")
                    browser.click("step")
                    browser.wait('parseFloat(document.getElementById("time").value) === 0.001')
                    check_sensors(browser, tendon_binary)
                    browser.load(f"{base}/spatial-tendons/", "spatial tendons")
                    browser.click("step")
                    browser.wait('parseFloat(document.getElementById("time").value) === 0.001')
                    check_sensors(browser, temporary / "spatial-tendons/world/model.mjb")
                    assert colored_pixels(browser, "r > 110 && b > 110 && g < 65") > 25
                    browser.load(f"{base}/terrain/", "uneven terrain")
                    browser.click("step")
                    browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                    # The default headlight has 0.1 ambient and 0.4 diffuse intensity.
                    # Verify terrain pixels disappear when group 0 is hidden and return when shown.
                    green = "g > 35 && g > r * 1.8 && g > b * 1.5"
                    visible = colored_pixels(browser, green)
                    for hidden in (True, False):
                        browser.eval('document.querySelector("#group-toggles input").click()')
                        browser.eval("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))")
                        count = colored_pixels(browser, green)
                        if hidden:
                            assert visible - count > 200, (visible, count)
                        else:
                            assert count == visible, (visible, count)
                    for strip_path in ("true", "false"):
                        browser.load(f"{base}/urdf-meshes-{strip_path}/", f"URDF meshes strip {strip_path}")
                        browser.click("step")
                        browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                    browser.load(f"{base}/urdf-mjz/", "reference arm")
                    browser.click("step")
                    browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                    browser.load(f"{base}/mixed-joints-mjb/", "mixed joints")
                    browser.click("step")
                    browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                    browser.click("reset")
                    assert browser.time() == 0
                    with source_server(temporary / "project" / "inner") as binary_source:
                        browser.call("Page.navigate", url=binary_source)
                        browser.wait('document.getElementById("world-picker")?.hidden === false')
                        browser.submit_path("demo.mjb")
                        browser.wait('document.getElementById("title").textContent === "mixed joints"')
                        browser.click("step")
                        browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                        browser.submit_path("urdf/arm.urdf")
                        browser.wait('document.getElementById("title").textContent === "reference arm"')
                        browser.click("step")
                        browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                        browser.submit_path("stock.mjz")
                        browser.wait('document.getElementById("title").textContent === "two_sliders"')
                        browser.click("step")
                        browser.wait('parseFloat(document.getElementById("time").value) === 0.002')
                    exercise_source(browser, source, panda)
                    exercise_static_progress(browser, base)
                    exercise(browser, base, panda)
            except Exception:
                log.seek(0)
                print(log.read()[-6000:], file=sys.stderr)
                raise
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        server.shutdown()


def exercise_source(browser, url, panda):
    browser.call("Page.navigate", url=url)
    browser.wait('document.getElementById("world-picker") && !document.getElementById("world-picker").hidden')
    assert browser.eval('document.getElementById("workspace").hidden')
    assert browser.eval('document.getElementById("world-loading").hidden')
    browser.eval(slow_download("./api/worlds/examples%2Fworld.tsx"))
    browser.submit_path("examples/world.tsx")
    assert browser.eval('document.getElementById("world-loading-message").textContent === "Compiling world…"')
    assert browser.eval('document.getElementById("world-progress").position === -1')
    browser.eval("window.startWorldDownload()")
    assert_partial_download(browser)
    browser.eval("window.finishWorldDownload()")
    browser.wait('document.getElementById("title").textContent === "two_sliders"')
    assert browser.eval('document.getElementById("world-loading").hidden')
    browser.click("step")
    assert browser.time() == 0.002
    browser.submit_path("missing.tsx")
    browser.wait('document.getElementById("status").textContent.includes("missing.tsx")')
    assert browser.eval('document.getElementById("world-loading").hidden')
    browser.click("step")
    assert browser.time() == 0.004

    browser.eval(slow_download("./api/worlds/%40pusht%2Fpusht", known_size=False))
    browser.submit_path("@pusht/pusht")
    browser.eval("window.startWorldDownload()")
    browser.wait('window.finishWorldDownload && document.getElementById("world-loading-message").textContent === "Downloading world…"')
    assert browser.eval('document.getElementById("world-progress").position === -1')
    browser.eval("window.finishWorldDownload()")
    browser.wait('document.getElementById("title").textContent === "pusht"')
    initial = browser.observation()
    browser.click("step")
    assert browser.time() == 0.01
    browser.click("reset")
    assert browser.observation() == initial
    assert browser.time() == 0
    check_pusht_keyboard(browser, "#world-path")
    browser.click("play")
    browser.keys(("keydown", "ArrowRight"))
    browser.submit_path("examples/controllers.xml")
    browser.wait('document.getElementById("title").textContent === "controller_rig"')
    assert browser.eval('document.getElementById("task").hidden')
    assert browser.eval('document.getElementById("keyboard").hidden')
    browser.click("step")
    assert browser.time() == 0.002
    if panda:
        browser.submit_path("@examples/panda")
        browser.wait('document.getElementById("title").textContent === "panda"')
        check_panda_keyboard(browser)


def assert_partial_download(browser):
    browser.wait('''(() => {
        const progress = document.getElementById("world-progress");
        return !progress.parentElement.hidden && progress.position > 0 && progress.position < 1;
    })()''')


def exercise_static_progress(browser, base):
    script = browser.call("Page.addScriptToEvaluateOnNewDocument", source=slow_download("./world/model.mjb"))
    try:
        browser.call("Page.navigate", url=f"{base}/stock/")
        browser.wait('typeof window.startWorldDownload === "function"')
        browser.eval("window.startWorldDownload()")
        browser.wait('typeof window.finishWorldDownload === "function"')
        assert_partial_download(browser)
        browser.eval("window.finishWorldDownload()")
        browser.wait('document.getElementById("title").textContent === "two_sliders"')
        assert browser.eval('document.getElementById("world-loading").hidden')
    finally:
        browser.call("Page.removeScriptToEvaluateOnNewDocument", identifier=script["identifier"])


def colored_pixels(browser, predicate):
    screenshot = browser.call("Page.captureScreenshot", format="png")["data"]
    return browser.eval(f"""(async () => {{
        const bytes = Uint8Array.from(atob({json.dumps(screenshot)}), c => c.charCodeAt(0));
        const bitmap = await createImageBitmap(new Blob([bytes], {{type: "image/png"}}));
        const context = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d");
        context.drawImage(bitmap, 0, 0);
        const pixels = context.getImageData(0, 0, bitmap.width, bitmap.height).data;
        let colored = 0;
        for (let i = 0; i < pixels.length; i += 4) {{
            const [r, g, b] = pixels.subarray(i, i + 3);
            if ({predicate}) colored++;
        }}
        return colored;
    }})()""")


def read_sensors(browser):
    browser.eval('document.getElementById("sensors").open = true')
    return json.loads(browser.wait('document.getElementById("samples").textContent'))


def check_mocap_drag(browser, binary):
    browser.click("reset")
    browser.eval("""(() => {
        const camera = document.getElementById("camera");
        camera.value = "0";
        camera.dispatchEvent(new Event("change", {bubbles: true}));
    })()""")
    browser.eval("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))")
    left, top, width, height = browser.canvas_rect()
    x, y = round(left + width / 2), round(top + height / 2)
    dx, dy = round(.1 * height), round(.025 * height)
    browser.mouse("mousePressed", x, y, button="left", buttons=1, clickCount=1, modifiers=8)
    browser.mouse("mouseMoved", x + dx, y - dy, button="left", buttons=1, modifiers=8)
    paused = read_sensors(browser)
    assert browser.time() == 0
    browser.mouse("mouseReleased", x + dx, y - dy, button="left", buttons=0)
    for _ in range(12):
        browser.click("step")
    after = read_sensors(browser)
    browser.click("reset")
    browser.click("step")
    reset = read_sensors(browser)
    model = mujoco.MjModel.from_binary_path(str(binary))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert max(abs(data.sensor(0).data - reset[0][1])) < 1e-12
    assert max(abs(data.sensor(2).data - paused[2][1])) < 1e-12, paused
    # Pointer coordinates use CSS bounds, projection uses integer canvas pixels.
    aspect = browser.eval('document.getElementById("view").width / document.getElementById("view").height')
    data.mocap_pos[0] += [2 * dx * aspect / width, 2 * dy / height, 0.]
    assert max(abs(data.mocap_pos[0] - paused[0][1])) < 1e-7, (paused, data.mocap_pos, width, height)
    # Use the actual browser pick for the high-precision dynamics comparison.
    data.mocap_pos[0] = paused[0][1]
    assert after[0][1] == paused[0][1]
    for _ in range(12):
        mujoco.mj_step(model, data)
    assert max(abs(data.sensor(4).data - after[4][1])) < 1e-8


def check_sensors(browser, binary, controls=(.41,)):
    model = mujoco.MjModel.from_binary_path(str(binary))
    data = mujoco.MjData(model)
    data.ctrl[:len(controls)] = controls
    for _ in range(3):
        mujoco.mj_step(model, data)
    browser.click("reset")
    browser.eval("""(controls => {
        const inputs = document.querySelectorAll("#inputs input");
        controls.forEach((control, i) => {
            inputs[i].value = control;
            inputs[i].dispatchEvent(new Event("change", {bubbles: true}));
        });
    })(""" + json.dumps(controls) + ")")
    for _ in range(3):
        browser.click("step")
    samples = read_sensors(browser)
    assert len(samples) == model.nsensor
    for id, (name, values) in enumerate(samples):
        assert name == model.sensor(id).name and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name) == id
        expected = data.sensor(id).data
        assert len(values) == len(expected)
        assert all(abs(value - target) < 1e-7 for value, target in zip(values, expected)), name


def exercise(browser, base, panda):
    for name, title in (("stock", "two_sliders"), ("controllers", "controllers"), ("pusht", "pusht")):
        browser.load(f"{base}/{name}/", title)
        assert browser.eval('document.querySelectorAll("#group-toggles input").length') == 6
        browser.eval('document.querySelector("#group-toggles input").click()')
        browser.wait('!document.querySelector("#group-toggles input").checked')
        browser.eval('document.querySelector("#group-toggles input").click()')
        browser.click("step")
        assert browser.time() == (0.01 if name == "pusht" else 0.002)
        browser.click("reset")
        assert browser.time() == 0
        browser.click("play")
        browser.wait('parseFloat(document.getElementById("time").value) >= 0.2')
        initial_time = browser.time()
        start = time.monotonic()
        browser.wait(f'parseFloat(document.getElementById("time").value) >= {initial_time + 1}')
        elapsed = time.monotonic() - start
        simulated = browser.time() - initial_time
        browser.click("play")
        print(f"{title}: advanced {simulated:.3f} simulated seconds in {elapsed:.3f} wall seconds", flush=True)
        assert simulated / elapsed >= 0.85
        assert not browser.eval('document.getElementById("status").textContent')

    check_pusht_keyboard(browser, "#inputs input")
    browser.click("reset")
    initial = browser.observation()
    browser.click("image")
    browser.wait('!document.getElementById("observation-image").hidden')
    assert browser.eval('[document.getElementById("observation-image").width, document.getElementById("observation-image").height]') == [128, 128]
    browser.click("image")
    left, top, width, height = browser.canvas_rect()
    x = left + width / 2 + initial[0] * height / 2
    y = top + height / 2 - initial[1] * height / 2
    red, green, blue = browser.pixel(x, y)
    assert blue > red * 1.7 and blue > green * 1.4, (red, green, blue)
    # Full ambient light should preserve the goal and block against the white arena.
    assert colored_pixels(browser, "g > 210 && r < 170 && b < 170 && Math.abs(r - b) < 5") > 200
    assert colored_pixels(browser, "b > 175 && b < 195 && g > 150 && g < 175 && r > 130 && r < 155") > 200
    browser.click("play")
    browser.mouse("mousePressed", x, y, button="left", buttons=1, clickCount=1, modifiers=8)
    browser.mouse("mouseMoved", x + 50, y, button="left", buttons=1, modifiers=8)
    browser.wait(f'Math.abs(JSON.parse(document.getElementById("observation").textContent)[0]-({initial[0]})) > 0.001')
    browser.mouse("mouseReleased", x + 50, y, button="left", buttons=0, clickCount=1, modifiers=8)
    browser.click("reset")
    assert browser.observation() == initial

    browser.load(f"{base}/episode/", "pusht")
    browser.click("step")
    browser.click("step")
    browser.wait('document.getElementById("outcome").textContent.includes("Horizon reached")')
    assert browser.eval('document.getElementById("step").disabled')
    if panda:
        browser.load(f"{base}/panda/", "panda")
        check_panda_keyboard(browser)
    browser.call("Page.addScriptToEvaluateOnNewDocument", source='Object.defineProperty(navigator,"gpu",{value:undefined})')
    browser.call("Page.navigate", url=f"{base}/stock/")
    browser.wait('document.getElementById("status")?.textContent.includes("WebGPU is unavailable")')
    assert not browser.failures, browser.failures


def check_pusht_keyboard(browser, focus_selector):
    browser.click("reset")
    x, y, *_ = browser.observation()
    initial_x_command = browser.control("agent_target_x")
    assert browser.eval('!document.getElementById("keyboard").hidden')
    browser.click("play")
    assert browser.eval('document.activeElement.id === "view"')
    browser.keys(("keydown", "ArrowLeft"), ("keydown", "ArrowRight"), ("keydown", "ArrowUp"))
    browser.wait(f'JSON.parse(document.getElementById("observation").textContent)[1] > {y + 0.03}')
    assert browser.control("agent_target_x") == initial_x_command
    browser.keys(("keyup", "ArrowLeft"), ("keyup", "ArrowUp"))
    browser.wait(f'JSON.parse(document.getElementById("observation").textContent)[0] > {x + 0.03}')
    browser.keys(("keyup", "ArrowRight"))
    target = browser.control("agent_target_x")
    assert target > initial_x_command
    browser.wait(f'parseFloat(document.getElementById("time").value) > {browser.time() + 0.16}')
    assert browser.control("agent_target_x") == target
    browser.eval(f'document.querySelector({json.dumps(focus_selector)}).focus()')
    browser.keys(("keydown", "ArrowLeft"))
    browser.wait(f'parseFloat(document.getElementById("time").value) > {browser.time() + 0.16}')
    browser.eval('document.getElementById("view").focus()')
    assert browser.control("agent_target_x") == target
    browser.keys(("keydown", "ArrowLeft"))
    assert browser.eval(f'''(() => {{
        const target = document.querySelector({json.dumps(focus_selector)});
        target.focus();
        return document.activeElement === target;
    }})()''')
    after_blur = browser.control("agent_target_x")
    browser.wait(f'parseFloat(document.getElementById("time").value) > {browser.time() + 0.16}')
    browser.eval('document.getElementById("view").focus()')
    assert browser.control("agent_target_x") == after_blur
    browser.click("play")
    browser.keys(("keydown", "ArrowRight"))
    browser.click("step")
    assert browser.control("agent_target_x") == after_blur
    browser.click("reset")
    assert browser.control("agent_target_x") == initial_x_command


def check_panda_keyboard(browser):
    assert browser.eval('document.querySelectorAll("#bindings kbd").length') == 14
    initial = browser.observation()
    browser.click("play")
    browser.keys(("keydown", "KeyW"), ("keydown", "KeyF"), ("keyup", "KeyF"))
    browser.wait(f'''
        JSON.parse(document.getElementById("observation").textContent).robot0_eef_pos[2]
        > {initial["robot0_eef_pos"][2] + 0.015}
    ''')
    browser.keys(("keyup", "KeyW"), ("keydown", "KeyE"))
    quat = browser.observation()["robot0_eef_quat"]
    browser.wait(f'''(() => {{
        const current = JSON.parse(document.getElementById("observation").textContent).robot0_eef_quat;
        return Math.abs(current.reduce((dot, value, index) => dot + value * {json.dumps(quat)}[index], 0)) < 0.999;
    }})()''')
    browser.keys(("keyup", "KeyE"))
    command = [browser.control(f"robot_command_{component}") for component in ("qw", "qx", "qy", "qz")]
    assert abs(sum(value * value for value in command) - 1) < 1e-10
    assert browser.control("robot_closure") == 1
    browser.wait('JSON.parse(document.getElementById("observation").textContent).robot0_gripper_qpos[0] < 0.02')
    browser.keys(("keydown", "KeyR"), ("keyup", "KeyR"))
    browser.wait('JSON.parse(document.getElementById("observation").textContent).robot0_gripper_qpos[0] > 0.03')
    assert browser.control("robot_closure") == -1
    browser.click("reset")
    assert browser.observation() == initial


if __name__ == "__main__":
    with TemporaryDirectory(prefix="mujoco-world-browser-") as path:
        run(Path(sys.argv[1]), Path(path))
