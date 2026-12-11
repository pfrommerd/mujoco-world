# Benchmark content

These worlds port the BCRL content at revision `e32e6bc`, plus the procedurally
generated [indoor benchmark](indoor/README.md). The shared Panda MJCF and
controllers live in `@robots/panda`; every robosuite arm, gripper and hand is
wrapped as a pluggable embodiment in `@robots/embodiment`. All environments use
upstream MuJoCo and the [controller plugins](../docs/controllers.md).

| Entry point | Parameters |
| --- | --- |
| `@pusht/pusht` | Goal pose, pusher radius, block scale, friction, success threshold |
| `@robomimic/lift`, `@robomimic/can`, `@robomimic/transport`, `@robomimic/tool_hang` | Each entry point selects its named task |
| `@robomimic/robomimic` | `task` is `lift`, `can`, `square`, `tool_hang`, or `transport` |
| `@robocasa/robocasa` | `task` is `OpenDrawer` or `CloseDrawer`. `layout` and `style` are integers from 1 to 60 and default to 20 and 1 |
| `@indoor/indoor` | The [indoor benchmark](indoor/README.md): `task` (`K001`–`W300`), `robot` (15 embodiments plus asset-free procedural ones), `house`, `style`, `clutter`, `assets`. Procedurally generated homes and offices |
| `@frankakitchen/kitchen` | Boolean switches for `microwave`, `kettle`, `light_switch`, `slide_cabinet`, `hinge_cabinet`, `top_burner`, and `bottom_burner`. The first four default to true. Set exactly one switch to true for a single-appliance task |

Run the root script from the checkout to install all assets, or run the
corresponding package script to install one set. PushT has no external assets.
Robomimic, RoboCasa, and Franka Kitchen also need the robots package. The
RoboCasa archives total about 5.4 GB before extraction.

```sh
uv run --package mujoco-world python content/fetch.py
uv run --package mujoco-world python content/robots/fetch.py
uv run --package mujoco-world python content/robomimic/fetch.py
```

Each script verifies the original archive size and SHA-256 before installation.
Pass `--archives /path/to/archives` to use locally available archive files
under their pinned filenames. Extracted assets are ignored by Git.

## Run RoboMimic

Fetch the robots and RoboMimic assets and build the
[native controller library](../docs/controllers.md). Run the example below from
the checkout with `uv run --package mujoco-world python`. These scenes use
official MuJoCo through Python. The WebAssembly viewer currently lacks the
MJCF and task features required by the benchmark scenes.

```python
import mujoco
from mujoco_world import AssetRepository

mujoco.mj_loadPluginLibrary("./build/plugins/libmujoco_world_plugins.so")
repo = AssetRepository.discover()
world = repo.load("@robomimic/lift").compile(seed=0)
model = world.model
task = world.task
data = task.reset(seed=1234)
observation = task.observe(data)
action = [data.actuator(name).ctrl[0] for name in task.action_names]
observation, reward, terminated, truncated, info = task.step(data, action)
goal = task.target_qpos(data.qpos)
```

To open the reset scene in the native viewer, run:

```python
from mujoco import viewer

viewer.launch(model, task.reset(seed=1234))
```

The compilation seed controls world construction. The reset seed controls
episode initialization. Absolute Panda commands are XYZ, quaternion WXYZ, and
gripper closure. Transport lists these commands for robot 0 then robot 1.
RoboCasa appends forward, side, yaw, and torso targets. PushT takes absolute
XY targets. Its MuJoCo contact trajectories can differ from BCRL’s Pymunk
trajectories.

For camera observations, call `task.observe(data, mode="image", renderer=callback)`
or use `mode="both"` to include state. The callback follows the
[`Rendering` protocol](../crates/mujoco-world/python/mujoco_world/__init__.py) and receives the
model, data, camera name, image dimensions, and geometry groups. The same
options are available on `step()`.
