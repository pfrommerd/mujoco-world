# Browser viewer

Download `mujoco-world-web-linux-x86_64.tar.gz` from a GitHub release or
[build from source](#build-from-source). Extract the executable and put it
on your PATH. It contains the Dioxus client, Rust server and compiler.
You only need a WebGPU-capable browser on localhost or HTTPS to view a world.

## Load a local source world

Start the local server from your project or one of its subdirectories.

```sh
mujoco-world-web serve --task-seed 7
```

Open the printed URL. Enter a source path such as
`examples/world.tsx` or a repository alias such as `@pusht/pusht` and click
**Load**. Paths resolve against the directory containing the nearest
`sources.toml`. Use `--root PATH` to start configuration discovery elsewhere.
Load the same path again to pick up source edits.

Use `--ip 0.0.0.0` to listen on all IPv4 interfaces. The server prints a
loopback URL you can open on the host. For a remote browser, forward the port
to localhost. WebGPU requires a secure context.

To allow a custom hostname, pass it with `--host`. You can repeat the option
for several names. An HTTPS reverse proxy should preserve the browser's
`Host` and `Origin` headers.

```sh
mujoco-world-web serve --ip 0.0.0.0 --host viewer.example.com
```

The server compiles the source with build seed `0` and the authored parameter
defaults. `GET /api/worlds/<url-encoded-entrypoint>` returns a single MJB with
its assets and task metadata embedded. The browser loads the MJB into the
bundled Rust MuJoCo WASM engine. Simulation state lives in the browser and
`--task-seed` picks the episode reset.

The viewer shows indeterminate progress during source compilation and
simulation startup. When the response includes a usable `Content-Length`,
the download bar tracks bytes received.

## Export a static site

Pass a compiled model (`.mjb`, `.mjz`, or `.zip`), a local URDF, or a
directory containing `model.xml` and its `assets/` directory. The output
directory must be new.

```sh
mujoco-world-web export model.mjb model-site
```

If you use the separate Python compiler, you can prepare an MJZ like this.

```python
from mujoco_world import AssetRepository

repo = AssetRepository.discover()
world = repo.load("@pusht/pusht").compile(seed=7)
world.write_mjz("pusht.mjz")
```

Write a standalone static site. The default format is MJB. Choose
`--format mjz` to serve a ZIP archive containing MJCF and assets.

```sh
mujoco-world-web export pusht.mjz pusht-site --format mjz --task-seed 7
```

The static output works beneath a URL prefix and includes its assets and WASM.
Serve the directory over HTTPS
with `.wasm` files sent as `application/wasm`. The two seed options are
independent. The compiler seed sets the world parameters, and the task seed
sets the episode reset. Both formats carry the task in the model's
`mujoco_world.task` custom text. The static manifest records the model file
size for the download bar.

Press **Play** or **Single step** to advance MuJoCo using the model timestep.
Drag to orbit, scroll to zoom, and Shift-drag a movable body during playback
to apply a force. The viewer displays task observations, reward, success,
sub-goals, and termination from the current state. The browser runs the same
Rust task evaluator as Python, so a reset seed produces the same episode in
both. A task camera applies to the separate image observation. The **Geometry
groups** panel toggles MuJoCo's six groups in the main view. Like MuJoCo,
groups 0–2 start shown and 3–5 hidden, so collision-only geoms (group 3) are
hidden until you enable them. Image observations always use the defaults. See
[geometry groups](../content/README.md#geometry-groups).

Expand **Sensors** to inspect the named readings for models that have sensors.
The viewer updates them during playback, single steps and paused mocap drags.

### Play PushT and Panda with the keyboard

Load `@pusht/pusht`, press **Play**, and use the arrow keys to move the pusher.
The block uses joint damping and friction loss to settle after a push. Set
`block_damping` and `block_frictionloss` to zero when compiling PushT to recover
the undamped dynamics. These parameters set the linear damping coefficient
and the dry-friction limit for each block joint, scaled by its mass or moment
of inertia. The defaults are `20` and `0.05`, respectively.

Fetch the shared Panda assets with
`uv run --package mujoco-world python content/robots/fetch.py`, then load
`@examples/panda` and press **Play**.

| Keys | Panda command |
| --- | --- |
| Left / Right, Down / Up, S / W | Translate along world X, Y, and Z |
| Q / E, A / D, Z / C | Rotate around world X, Y, and Z |
| R / F | Open or close the gripper |

The keyboard controls panel lists the current world's bindings. Click the
simulation or tab to it to restore keyboard focus. **Reset** restores the
task's starting pose and commands.

## Load an MJB or MJZ

For a world backed by an upstream `MjModel`, use `world.to_mjb()` to
serialize it with embedded assets.

```python
from pathlib import Path

Path("model.mjb").write_bytes(world.to_mjb())
```

For local playback, place the MJB under the viewer's project root and enter its
path in the source picker. For static hosting, run
`mujoco-world-web export model.mjb model-site`. Both paths deliver the model
as binary bytes. An MJB must use the model features supported by the browser's
Rust engine.

The same source picker accepts self-contained `.mjz` or `.zip` model archives.
To serve the archive directly on a static site, select `--format mjz`.

## Load a URDF robot

Enter a local `.urdf` path in the source picker. The server bundles the
referenced meshes from within the project and sends a compiled MJB to the
browser. For a static export, run
`mujoco-world-web export robots/arm.urdf arm-site`. Both MJB and MJZ export
include the robot's mesh data.

The importer follows MuJoCo 4.0.1's URDF defaults for fixed-link fusion,
discarding separate visual geometry, and stripping mesh paths. Use
`<mujoco><compiler strippath="false" discardvisual="false"/></mujoco>`
inside the robot to keep relative asset paths and authored visual geoms.
The supported URDF mesh formats are OBJ, binary STL, and MuJoCo MSH. Mesh
names, normals, and texture coordinates travel in the MJB. Export preserves
MuJoCo's mesh sharing rules for filenames and scales. The viewer uses the
normals for lighting. MJCF textures from PNG files and built-in patterns
travel in the MJB too. The viewer draws color textures on meshes and
primitives and supports cubemaps and skyboxes.

URDF files can use `inertiafromgeom`, `boundmass`, `boundinertia`,
`balanceinertia`, and `settotalmass` in their MuJoCo compiler extension.
The resulting masses and inertias are part of the compiled MJB.
`alignfree` aligns eligible floating links with their inertial frames.
MJCF models can override that choice on a `<freejoint>`. Author explicit
keyframe values in the aligned coordinates when using this option.

MJCF supports body gravity compensation and joint `actuatorgravcomp`, which
counts compensation toward the joint's actuator force limit. MJCF and the
URDF MuJoCo option extension both support the gravity disable flag.

Scalar joint and tendon actuators support integrated velocity control, filtered
position control, and general integrator, filter, and exact-filter dynamics with
fixed or affine gains. Hermetic MJBs carry actuator limits and keyframe
activation values.
Muscle actuators on scalar joints and tendons support authored length ranges,
transmission limits, and simulation-based range calculation. MJB export
preserves the compiled range and reference acceleration.
PID actuators on scalar joints and tendons expose their position, velocity,
and feedforward inputs as separate browser controls. Their control limits,
slew rate, and integral state are included in hermetic MJBs.
DC motors on scalar joints and tendons support voltage and controller inputs,
electrical limits, thermal dynamics, cogging, and LuGre friction. Passive motors
require zero control slots.
Single-output actuators on ball and free joints support the full MuJoCo gear
vector in both the joint and parent frames. Ball-joint position setpoints
wrap across full turns.
Site actuators can apply a force and torque at a site or track motion
relative to a reference site. Slider-crank actuators use two sites and a
rod length. These transmission settings carry through MJB export.
Orientation actuators can target a ball joint or the relative rotation of
two sites. The browser exposes exponential-map or quaternion controls in
MuJoCo order. MJB export preserves all three torque outputs, vector sensors,
and integrated setpoint state.

MJCF mesh assets support the `legacy`, `exact`, `convex`, and `shell`
inertia modes. The compiler can fit primitive geoms to meshes using the
equivalent inertia box or the mesh bounds with `fitaabb`.
The browser uses the collision hull stored in a MuJoCo 4.0.1 MJB, including
hulls compiled with `maxhullvert`. Compile models that set `maxhullvert`
with upstream MuJoCo before exporting them for browser playback.

Cameras and lights support fixed, body-tracking, center-of-mass-tracking, and
target-body modes. Hermetic MJBs preserve the target bodies and reference poses,
so the browser can follow a moving target without the source model.

Rigid MJCF `<frame>` elements can nest and assign a default class to their
contents. The compiler applies frame poses to bodies, geoms, joints, inertials,
sites, cameras, and lights before MJB export. MJCF honors the compiler's
`eulerseq` for both intrinsic and extrinsic axes.

## Supported worlds

The browser smoke suite exercises `@examples/world`, `@examples/controllers`,
and `@pusht/pusht`. With the Panda assets fetched, generate fixtures with
`MUJOCO_WORLD_TEST_PANDA=1` to include `@examples/panda`. The browser engine
supports slide, hinge, ball, and free joints, scalar joint and tendon equalities,
and body or site `connect` and `weld` equalities. MJB export preserves mocap
bodies and their keyframe poses. Shift-drag a mocap body to move it in the
view plane, including while paused. The engine also supports Euler, RK4, selected
`implicitfast` dynamics, primitive and convex mesh contacts, OBJ, binary STL,
MSH, inline meshes, and this repo's three controller plugins in MJCF. Heightfields
can use inline elevations, PNG images, or binary grids. Web export embeds
their samples in the MJB. The engine still covers a subset of upstream
physics, and convex contact on sloped heightfields can differ from MuJoCo.

## Build from source

From the repository root, use Rust 1.97 or newer and the matching Dioxus CLI.

```sh
rustup target add wasm32-unknown-unknown
cargo install --locked dioxus-cli --version 0.7.9
cargo run --locked --release -p mujoco-world-web --example package
./dist/mujoco-world-web serve
```

The packaging command runs `dx build` for the WebAssembly client, then builds the
native server with the generated assets embedded. Repeat it after changes to
the UI, simulation or compiler. A plain Cargo build skips the client bundle.
Copy just `dist/mujoco-world-web` to run the viewer elsewhere.

For UI development, run the Dioxus dev server from the repository root.

```sh
dx serve -p mujoco-world-web --web --fullstack
```

The Rust engine runs inside the browser. The native server compiles source
worlds on demand and transfers compiled models over HTTP. Static exports
use the same client and fetch the bundled model from the site's directory.

The browser build uses the default `rust-engine` feature. To use the same
`mujoco_core::{Model, Data}` API with upstream MuJoCo on a native host, build
with `--no-default-features --features native-bindings`. The C backend loads
the official 4.0.1 shared library at runtime. Set `MUJOCO_CORE_LIBRARY` to its
path if it is outside the system library search path. With both features
enabled, the Rust backend takes precedence. Live and static MJB generation
use the backend selected for the native viewer. For native builds that compile
controller worlds, install the [controller companion](controllers.md) beside
the MuJoCo shared library.
Plugin-bearing MJBs use the native plugin registry on upstream MuJoCo.

CI checks that Chromium with SwiftShader can sustain near-real-time playback
on the three release worlds after warming up the renderer.
