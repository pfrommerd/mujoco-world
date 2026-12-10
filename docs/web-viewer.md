# Browser viewer

The source checkout includes `mujoco-world-web` as a uv workspace member.
Build the browser runtime before running the viewer from source. The wheel
from a GitHub release includes the runtime. Use a WebGPU-capable browser on
localhost or HTTPS.

## Load a local source world

Start the local server from your project or one of its subdirectories.

```sh
uv run mujoco-world-web serve --task-seed 7
```

When using the installed release wheel, run `mujoco-world-web serve` directly.
From the repository root, `uv sync` installs the compiler and viewer in the
same workspace environment.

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
uv run mujoco-world-web serve --ip 0.0.0.0 --host viewer.example.com
```

The server compiles the source with build seed `0` and the authored parameter
defaults. It returns portable MJCF, asset bytes, and optional task metadata in
one multipart HTTP response. The browser compiles the MJCF into a simulation
model using the bundled Rust MuJoCo WASM engine. Simulation state lives in the
browser and `--task-seed` picks the episode reset.

## Export a static site

Build a directory using the existing compiler.

```python
from mujoco_world import AssetRepository

repo = AssetRepository.discover()
world = repo.load("@pusht/pusht").compile(seed=7)
world.write("exported-pusht", include_task=True)
```

Write a standalone static site.

```sh
uv run mujoco-world-web export exported-pusht pusht-site --task-seed 7
```

The static output works beneath a URL prefix and includes its assets and WASM.
Serve the directory over HTTPS
with `.wasm` files sent as `application/wasm`. The two seed options are
independent. The compiler seed sets the world parameters, and the task seed sets
the episode reset. Omit `include_task` for model-default reset and plain playback.

Press **Play** or **Single step** to advance MuJoCo using the model timestep.
Drag to orbit, scroll to zoom, and Shift-drag a movable body during playback
to apply a force. The viewer displays task observations, reward, success, and
termination from the current state. A task camera and its geom groups apply to
the separate image observation.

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

## Supported worlds

The browser smoke suite exercises `@examples/world`, `@examples/controllers`,
and `@pusht/pusht`. With the Panda assets fetched, generate fixtures with
`MUJOCO_WORLD_TEST_PANDA=1` to include `@examples/panda`. The browser engine
supports slide and hinge joints, primitive contacts, convex mesh contacts,
OBJ and binary STL geometry, and this repo's three controller plugins.
The loader reports unsupported MJCF and task features. Use the existing
Python package and official MuJoCo for general MJCF simulation.

## Build the browser runtime

Install the Rust WASM target and the `wasm-bindgen-cli` version in `Cargo.lock`.
The asset build prints the required version if the installed CLI differs.

```sh
rustup target add wasm32-unknown-unknown
uv run --no-project python crates/mujoco-world-web/build_viewer.py
```

Run the build script again after changing the WASM code. To package the
runtime and Python CLI together as a wheel, run:

```sh
maturin build --locked --release --manifest-path crates/mujoco-world-web/Cargo.toml
```

The browser build uses `mujoco-core` with `rust-engine`. The optional
`native-bindings` feature loads the official MuJoCo 4.0.1 library at runtime.
The native conformance tests use it and require reference fixtures generated
by `crates/mujoco-world-web/tests/make_fixtures.py`.

CI checks that Chromium with SwiftShader can sustain near-real-time playback
on the three release worlds after warming up the renderer.
