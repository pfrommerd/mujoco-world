const element = (id) => document.getElementById(id);
let view = element("view");
const status = element("status");
const loadingPanel = element("world-loading");
const loadingMessage = element("world-loading-message");
const progress = element("world-progress");
const play = element("play");
const step = element("step");
const camera = element("camera");
const image = element("image");
const loadButton = element("load-world");
const resizeObserver = new ResizeObserver(() => { dirty = true; });
let viewer;
let runtime;
let playing = false;
let failed = false;
let observing = false;
let busy = false;
let loading = false;
let dirty = true;
let accumulator = 0;
let lastFrame;
let lastStatus = -Infinity;
let previousPointer;
let inputs = [];
let keys = new Map();

async function fetchFile(path, read, onBytes) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path} (HTTP ${response.status})`);
  return trackDownload(response, onBytes)[read]();
}

function trackDownload(response, onBytes) {
  if (!onBytes || !response.body) return response;
  const body = response.body.pipeThrough(new TransformStream({
    transform(chunk, controller) {
      onBytes(chunk.byteLength);
      controller.enqueue(chunk);
    },
  }));
  return new Response(body, { headers: response.headers });
}

function showLoading(message) {
  loadingMessage.textContent = message;
  progress.removeAttribute("value");
  progress.removeAttribute("max");
  loadingPanel.hidden = false;
}

function downloadProgress(total) {
  showLoading("Downloading world…");
  if (!Number.isSafeInteger(total) || total <= 0) return;
  const [unit, scale] = total >= 1e6 ? ["megabyte", 1e6] :
    total >= 1e3 ? ["kilobyte", 1e3] : ["byte", 1];
  const size = new Intl.NumberFormat(undefined, {
    style: "unit", unit, maximumFractionDigits: 1,
  }).format(total / scale);
  loadingMessage.textContent = `Downloading world (${size})…`;
  progress.max = total;
  progress.value = 0;
  let received = 0;
  return bytes => {
    received += bytes;
    progress.value = received;
  };
}

function fail(error) {
  failed = true;
  setPlaying(false);
  step.disabled = true;
  status.textContent = error.message ?? String(error);
}

function setPlaying(value) {
  playing = value;
  if (!value) viewer?.clear_keyboard();
  accumulator = 0;
  play.textContent = value ? "Pause" : "Play";
}

function syncControls(preserveEdit = false) {
  inputs.forEach((input, index) => {
    if (!preserveEdit || input !== document.activeElement) input.value = viewer.control(index);
  });
}

function refresh() {
  element("time").value = `${viewer.time().toFixed(3)} s`;
  if (viewer.has_task()) {
    const task = JSON.parse(viewer.task_output());
    const fields = [
      ["Reward", Number(task.reward.toPrecision(6)).toString()],
      ["Success", task.success ? "Yes" : "No"],
      ["Status", task.terminated ? "Terminated" : task.truncated ? "Horizon reached" : "Active"],
    ];
    if (!task.reset_valid) fields.push(["Reset", "Separation not reached"]);
    for (const [name, holds] of task.subgoals) fields.push([name, holds ? "Done" : "Pending"]);
    element("outcome").replaceChildren(...fields.flatMap(([name, value]) => {
      const label = document.createElement("dt");
      label.textContent = name;
      const detail = document.createElement("dd");
      detail.textContent = value;
      return [label, detail];
    }));
    element("observation").textContent = JSON.stringify(task.observation, (_, value) =>
      typeof value === "number" ? Number(value.toPrecision(6)) : value, 2);
  }
  const ended = viewer.ended();
  if (ended && playing) setPlaying(false);
  play.disabled = step.disabled = busy || failed || ended;
  image.disabled = busy || loading;
  loadButton.disabled = busy || loading;
}

function frame(now) {
  requestAnimationFrame(frame);
  if (busy || !viewer) { lastFrame = now; return; }
  if (failed) return;
  try {
    if (playing && lastFrame !== undefined) {
      const timestep = viewer.timestep();
      accumulator = Math.min(accumulator + Math.min((now-lastFrame)/1000, 0.1), timestep*128);
      const ticks = Math.floor(accumulator/timestep);
      if (ticks > 0) {
        accumulator -= ticks*timestep;
        if (keys.size && document.activeElement !== view) viewer.clear_keyboard();
        viewer.advance(ticks);
        if (keys.size) syncControls(true);
        dirty = true;
      }
    }
    lastFrame = now;
    if (dirty) {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      viewer.render(Math.max(1, Math.round(view.clientWidth*ratio)), Math.max(1, Math.round(view.clientHeight*ratio)));
      dirty = false;
    }
    if (now-lastStatus >= 80) { refresh(); lastStatus = now; }
  } catch (error) { fail(error); }
}

function bindControls() {
  play.addEventListener("click", () => {
    setPlaying(!playing);
    if (playing && keys.size) view.focus();
  });
  step.addEventListener("click", () => {
    try {
      setPlaying(false);
      viewer.advance(1);
      dirty = true;
      refresh();
    } catch (error) { fail(error); }
  });
  element("reset").addEventListener("click", () => {
    try {
      setPlaying(false);
      viewer.reset();
      failed = false;
      status.textContent = "";
      syncControls();
      refresh();
      dirty = true;
    } catch (error) { fail(error); }
  });
  camera.addEventListener("change", () => {
    viewer.select_camera(Number(camera.value));
    dirty = true;
  });

  image.addEventListener("click", async () => {
    if (busy || loading) return;
    viewer.end_drag();
    viewer.clear_keyboard();
    previousPointer = undefined;
    const canvas = element("observation-image");
    const waiting = [element("reset"), camera, ...inputs];
    for (const control of waiting) control.disabled = true;
    busy = true;
    refresh();
    try {
      if (observing) {
        viewer.disable_observation();
      } else {
        await viewer.enable_observation(canvas);
      }
      observing = !observing;
      canvas.hidden = !observing;
      image.textContent = observing ? "Hide image observation" : "Show image observation";
      image.setAttribute("aria-expanded", observing);
      dirty = true;
    } catch (error) { status.textContent = error.message; }
    finally {
      busy = false;
      for (const control of waiting) control.disabled = false;
      refresh();
    }
  });

  window.addEventListener("blur", () => {
    previousPointer = undefined;
    viewer?.clear_keyboard();
    if (viewer && !busy) viewer.end_drag();
  });
  document.addEventListener("visibilitychange", () => {
    lastFrame = undefined;
    accumulator = 0;
    if (document.hidden) viewer?.clear_keyboard();
  });
}

// The repository's group convention (content/robots/groups.ts).
const GROUP_NAMES = ["0 · visual + collision", "1 · visual", "2", "3 · collision", "4 · markers", "5 · sites"];

function populateGroups() {
  const shown = viewer.groups();
  element("group-toggles").replaceChildren(...GROUP_NAMES.map((name, group) => {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = Boolean(shown[group]);
    input.addEventListener("change", () => {
      viewer.set_group(group, input.checked);
      dirty = true;
    });
    label.append(input, name);
    return label;
  }));
}

function populateControls() {
  populateGroups();
  camera.replaceChildren(new Option("Orbit", -1));
  viewer.camera_names().forEach((name, index) => camera.add(new Option(name || `Camera ${index+1}`, index)));
  camera.value = viewer.camera_index();

  const controls = element("inputs");
  controls.replaceChildren();
  inputs = viewer.control_names().map((name, index) => {
    const label = document.createElement("label");
    const caption = document.createElement("span");
    caption.textContent = name;
    const input = document.createElement("input");
    input.type = "number";
    input.step = "any";
    input.addEventListener("change", () => {
      if (input.value === "" || !Number.isFinite(input.valueAsNumber)) input.value = viewer.control(index);
      else viewer.set_control(index, input.valueAsNumber);
    });
    label.append(caption, input);
    controls.append(label);
    return input;
  });
  syncControls();
  const bindings = JSON.parse(viewer.keyboard_bindings());
  keys = new Map(bindings.map(({code}, index) => [code, index]));
  element("bindings").replaceChildren(...bindings.flatMap(({code, label}) => {
    const term = document.createElement("dt");
    const key = document.createElement("kbd");
    key.textContent = code.replace(/^(Key|Digit)/, "");
    term.append(key);
    const description = document.createElement("dd");
    description.textContent = label;
    return [term, description];
  }));
  element("keyboard").hidden = keys.size === 0;
  if (keys.size) {
    view.tabIndex = 0;
    view.setAttribute("aria-describedby", "keyboard");
  } else {
    view.removeAttribute("tabindex");
    view.removeAttribute("aria-describedby");
  }
  element("actuators").hidden = inputs.length === 0;
  element("task").hidden = !viewer.has_task();
  element("sidebar").hidden = false;

  observing = false;
  image.textContent = "Show image observation";
  image.setAttribute("aria-expanded", false);
  const observation = element("observation-image");
  const replacement = observation.cloneNode();
  replacement.hidden = true;
  observation.replaceWith(replacement);
}

function bindView() {
  view.addEventListener("blur", () => viewer.clear_keyboard());
  view.addEventListener("keydown", (event) => {
    const index = keys.get(event.code);
    if (index === undefined || !playing || busy || loading || failed || viewer.ended() ||
        event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    if (!event.repeat) viewer.keyboard_key(index, true);
  });
  view.addEventListener("keyup", (event) => {
    const index = keys.get(event.code);
    if (index !== undefined) viewer.keyboard_key(index, false);
  });
  const coordinates = (event) => {
    const bounds = view.getBoundingClientRect();
    return [2*(event.clientX-bounds.left)/bounds.width-1, 1-2*(event.clientY-bounds.top)/bounds.height];
  };
  view.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || previousPointer || busy) return;
    if (keys.size) view.focus({ preventScroll: true });
    view.setPointerCapture(event.pointerId);
    previousPointer = {
      id: event.pointerId, x: event.clientX, y: event.clientY,
      mode: event.shiftKey ? viewer.begin_drag(...coordinates(event)) ? "drag" : "none" : "orbit",
    };
  });
  view.addEventListener("pointermove", (event) => {
    if (previousPointer?.id !== event.pointerId || busy) return;
    const pointer = previousPointer;
    if (pointer.mode === "drag") {
      try { dirty = viewer.move_drag(...coordinates(event)) || dirty; }
      catch (error) { fail(error); }
    }
    if (pointer.mode === "orbit") {
      viewer.orbit(event.clientX-pointer.x, event.clientY-pointer.y);
      camera.value = -1;
      dirty = true;
    }
    pointer.x = event.clientX;
    pointer.y = event.clientY;
  });
  const endDrag = (event) => {
    if (previousPointer?.id !== event.pointerId) return;
    previousPointer = undefined;
    if (!busy) viewer.end_drag();
  };
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) view.addEventListener(event, endDrag);
  view.addEventListener("wheel", (event) => {
    event.preventDefault();
    if (busy || previousPointer) return;
    viewer.zoom(event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 300 : 1));
    camera.value = -1;
    dirty = true;
  }, { passive: false });
  resizeObserver.disconnect();
  resizeObserver.observe(view);
}

async function showWorld({ entry, model, taskSeed }) {
  runtime ??= import("./mujoco_world_web.js").then(async (module) => {
    await module.default();
    return module;
  });
  const module = await runtime;
  const canvas = view.cloneNode();
  const next = await module.Viewer.load(canvas, entry, model, BigInt(taskSeed));
  try {
    next.render(view.width, view.height);
  } catch (error) {
    next.free();
    throw error;
  }
  const previous = viewer;
  previousPointer = undefined;
  view.replaceWith(canvas);
  view = canvas;
  viewer = next;
  previous?.free();
  setPlaying(false);
  failed = false;
  lastFrame = undefined;
  dirty = true;
  const title = viewer.name();
  element("title").textContent = title;
  document.title = `${title} · MuJoCo world viewer`;
  status.textContent = "";
  populateControls();
  bindView();
  element("workspace").hidden = false;
  refresh();
  if (!previous) requestAnimationFrame(frame);
}

async function readStaticWorld(manifest) {
  const onBytes = downloadProgress(manifest.worldBytes);
  const entry = manifest.model;
  if (typeof entry !== "string" || !/^[^/\\]+\.(mjb|mjz|zip)$/i.test(entry)) {
    throw new Error("Invalid model entry");
  }
  const bytes = await fetchFile(`./world/${encodeURIComponent(entry)}`, "arrayBuffer", onBytes);
  return { entry, model: new Uint8Array(bytes), taskSeed: manifest.taskSeed };
}

async function readSourceWorld(endpoint, path, taskSeed) {
  const response = await fetch(`${endpoint}/${encodeURIComponent(path)}`);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error ?? `Could not load world (HTTP ${response.status})`);
  }
  const encoding = response.headers.get("Content-Encoding");
  const total = !encoding || encoding.toLowerCase() === "identity" ?
    Number(response.headers.get("Content-Length")) : undefined;
  const bytes = await trackDownload(response, downloadProgress(total)).arrayBuffer();
  return { entry: "model.mjb", model: new Uint8Array(bytes), taskSeed };
}

async function loadWorld(readWorld) {
  try {
    const world = await readWorld();
    showLoading("Starting simulation…");
    await showWorld(world);
  } finally {
    loadingPanel.hidden = true;
  }
}

function showPicker({loadPath, taskSeed}) {
  const picker = element("world-picker");
  const path = element("world-path");
  picker.hidden = false;
  loadingPanel.hidden = true;
  picker.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (busy || loading || !path.value.trim()) return;
    loading = true;
    viewer?.clear_keyboard();
    loadButton.disabled = image.disabled = true;
    status.textContent = "";
    showLoading("Compiling world…");
    try {
      await loadWorld(() => readSourceWorld(loadPath, path.value.trim(), taskSeed));
    } catch (error) {
      status.textContent = error.message ?? String(error);
    } finally {
      loading = false;
      loadButton.disabled = image.disabled = false;
    }
  });
}

async function open() {
  if (!window.isSecureContext || !navigator.gpu) {
    throw new Error("WebGPU is unavailable. Open this page in a WebGPU-capable browser on localhost or HTTPS.");
  }
  const manifest = await fetchFile("./world.json", "json");
  bindControls();
  if (manifest.loadPath) showPicker(manifest);
  else await loadWorld(() => readStaticWorld(manifest));
}

open().catch(error => {
  loadingPanel.hidden = true;
  fail(error);
});
