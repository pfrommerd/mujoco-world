"""Exercise an installed web wheel in Chromium over a static URL prefix."""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from email import policy
from email.parser import BytesParser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit

from websockets.sync.client import connect

from mujoco_world_web import export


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
        raise AssertionError((expression, self.eval("document.body.innerText"), self.failures))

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
        self.call("Page.navigate", url=url)
        self.wait(f'document.getElementById("title")?.textContent === {json.dumps(title)} && !document.getElementById("workspace").hidden')
        self.wait('document.getElementById("time")?.value')
        self.wait("performance.getEntriesByType('resource').some(entry => entry.name.endsWith('.wasm'))")
        assert self.eval("performance.getEntriesByType('resource').every(entry => new URL(entry.name).origin === location.origin)")

    def submit_path(self, path):
        self.eval(f'document.getElementById("world-path").value = {json.dumps(path)}')
        self.click("load-world")


@contextmanager
def source_server(cwd, *options):
    args = [sys.executable, "-m", "mujoco_world_web", "serve", "--port", "0", "--task-seed", "7", *options]
    with subprocess.Popen(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as local:
        try:
            url = local.stdout.readline().strip()
            if not url.startswith("http://127.0.0.1:"):
                raise AssertionError(local.communicate(timeout=5))
            yield url
        finally:
            local.terminate()


def request_world(url, path, *, origin=True, host=None):
    headers = {"Content-Type": "application/json"}
    if host is not None:
        headers["Host"] = host
    if origin:
        headers["Origin"] = url.rstrip("/") if origin is True else origin
    request = urllib.request.Request(f"{url}api/worlds", json.dumps({"path": path}).encode(), headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as response:
        data = response.headers.as_bytes() + response.read()
        message = BytesParser(policy=policy.default).parsebytes(data)
        assert message.is_multipart()
        return {part.get_param("name", header="Content-Disposition"): part.get_payload(decode=True)
                for part in message.iter_parts()}


def verify_source_api(temporary):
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
    with source_server(temporary, "--root", str(launch)) as url:
        with urllib.request.urlopen(f"{url}world.json", timeout=5) as response:
            assert json.load(response) == {"loadPath": "./api/worlds"}
        request = urllib.request.Request(f"{url}world.json", headers={"Host": f"localhost:{urlsplit(url).port}"})
        with urllib.request.urlopen(request, timeout=5) as response:
            assert json.load(response) == {"loadPath": "./api/worlds"}
        assert b'model="first"' in request_world(url, "@near/demo")["model"]
        source.write_text('export default () => <mujoco model="updated"/>;')
        assert b'model="updated"' in request_world(url, "demo.tsx")["model"]
        for path, origin, status, detail in (
            ("../outside.xml", True, 400, "outside the project root"),
            ("escape.xml", True, 400, "outside the project root"),
            (str(nested), True, 400, "must be a source file"),
            ("demo.tsx", False, 403, "localhost URL"),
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
        assert b'model="updated"' in request_world(alternate, "demo.tsx")["model"]
        viewer_host = f"viewer.example:{urlsplit(url).port}"
        request = urllib.request.Request(f"{url}world.json", headers={"Host": viewer_host})
        with urllib.request.urlopen(request, timeout=5) as response:
            assert json.load(response) == {"loadPath": "./api/worlds"}
        assert b'model="updated"' in request_world(
            url, "demo.tsx", host=viewer_host, origin=f"http://{viewer_host}"
        )["model"]
        assert b'model="updated"' in request_world(
            url, "demo.tsx", host="proxy.example", origin="https://proxy.example"
        )["model"]
        forged_host = f"example.invalid:{urlsplit(url).port}"
        for host, origin in ((forged_host, f"http://{forged_host}"), ("proxy.example", "https://viewer.example")):
            try:
                request_world(url, "demo.tsx", host=host, origin=origin)
            except urllib.error.HTTPError as error:
                assert error.code == 403
            else:
                raise AssertionError(f"Accepted unexpected Host {host} and Origin {origin}")


def run(fixtures, temporary):
    verify_source_api(temporary)
    panda = (fixtures / "panda").is_dir()
    for name in ("stock", "controllers", "pusht", *(["panda"] if panda else [])):
        export(fixtures / name, temporary / name, task_seed=7)
    short = temporary / "short"
    shutil.copytree(fixtures / "pusht", short)
    metadata = json.loads((short / "task.json").read_text())
    metadata["task"]["horizon"] = 2
    (short / "task.json").write_text(json.dumps(metadata))
    export(short, temporary / "episode", task_seed=7)

    handler = partial(SimpleHTTPRequestHandler, directory=temporary)
    project = Path(__file__).resolve().parents[3]
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, source_server(project / "examples") as source:
        Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        with urllib.request.urlopen(f"{base}/pusht/mujoco_world_web_bg.wasm") as response:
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
                    target = json.load(response)[0]["webSocketDebuggerUrl"]
                with connect(target) as socket:
                    browser = Chrome(socket)
                    browser.call("Runtime.enable")
                    browser.call("Page.enable")
                    browser.call("Emulation.setFocusEmulationEnabled", enabled=True)
                    exercise_source(browser, source, panda)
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
    browser.submit_path("examples/world.tsx")
    browser.wait('document.getElementById("title").textContent === "two_sliders"')
    browser.click("step")
    assert browser.time() == 0.002
    browser.submit_path("missing.tsx")
    browser.wait('document.getElementById("status").textContent.includes("missing.tsx")')
    browser.click("step")
    assert browser.time() == 0.004

    browser.submit_path("@pusht/pusht")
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


def exercise(browser, base, panda):
    for name, title in (("stock", "two_sliders"), ("controllers", "controllers"), ("pusht", "pusht")):
        browser.load(f"{base}/{name}/", title)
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
