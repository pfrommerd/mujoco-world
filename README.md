# mujoco-world

Describe robot worlds in TSX and run them in upstream MuJoCo. JSX gives you
reusable components, procedural scenes, and reproducible variation from a seed.
A compiled world is standard MJCF with portable asset paths. You can load it
directly from Python or export it for another MuJoCo application.

## Quickstart

Install from the source checkout with Python 3.11 or newer and Rust 1.97 or
newer.

```sh
python -m pip install .
python examples/run.py
```

```python
import mujoco
from mujoco_world import AssetRepository

repo = AssetRepository.discover()
bundle = repo.load("@examples/world")
print(bundle.schema)

world = bundle.compile(seed=7)
model = world.model
data = mujoco.MjData(model)
data.actuator(world.exports["left/drive"]).ctrl[0] = 0.2
mujoco.mj_step(model, data)

# Optional. The destination must be a new directory.
world.write("exported-world")
```

Pass a local path to `repo.load()` to load a world from the filesystem.
For the complete authoring contract, see the [world format](docs/world-format.md).

To type-check the world and its repository imports, build a mirror from the
checked-in `sources.toml` and run TypeScript.

```sh
mujoco-world mirror @examples/world
tsc -p .mujoco-types
```

## Benchmark content

The [content guide](content/README.md) covers PushT, Robomimic, RoboCasa,
Franka Kitchen, and the shared Panda model.

## Optional controller plugins

The included controller library registers operational-space control, parallel
grippers, and acceleration-PD position drives with native MuJoCo. The library
targets the official double-precision MuJoCo **4.0.1** ABI. The GitHub release
includes a Linux x86-64 binary built on Ubuntu 24.04. See the
[native controller guide](docs/controllers.md) for builds, the control layout,
and the JSX and MJCF examples.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
