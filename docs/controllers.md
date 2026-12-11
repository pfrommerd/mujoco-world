# Native controllers

The companion shared library in [mujoco-core](../crates/mujoco-core/plugins) registers the three built-in engine actuator plugins. Build with
the same MuJoCo 4.0.1 library used by the host. On Linux with the official Python
wheel installed, run the following from the repository root.

```sh
MUJOCO_ROOT="$(uv run --package mujoco-world python -c 'import pathlib, mujoco; print(pathlib.Path(mujoco.__file__).parent)')"
cmake -S crates/mujoco-core/plugins -B build/plugins -DMUJOCO_ROOT="$MUJOCO_ROOT" -DCMAKE_BUILD_TYPE=Release
cmake --build build/plugins
ctest --test-dir build/plugins --output-on-failure
uv run --package mujoco-world examples/run.py --plugins build/plugins/libmujoco_world_plugins.so
```

For the `mujoco-core` native backend, place `libmujoco_world_plugins.so` beside
`libmujoco.so.4.0.1` and set `MUJOCO_CORE_LIBRARY` to the absolute path of
that MuJoCo copy. The backend registers the companion internally. On macOS
the companion is `libmujoco_world_plugins.dylib`, and on Windows it is
`mujoco_world_plugins.dll`.

In C, call `mj_loadPluginLibrary(path)` before compiling the MJCF. In official
Python, use `mujoco.mj_loadPluginLibrary(path)`. The same library works with an
application that discovers native MuJoCo plugin libraries. The
[plain MJCF example](../examples/controllers.xml) runs without the JSX compiler.
The [JSX example](../examples/controllers.tsx) instantiates the
[reusable controller rig](../examples/controller-rig.tsx) in its own scope.

## Control layout

Each controller is a named MJCF plugin instance. The `joints` config lists
scalar hinge or slide joints. In the same order, `outputs` lists the names of
stateless plugin actuators with unit gear on those joints. For OSC and gripper,
`controls` lists separate plugin actuators with zero gear and the same instance.
Set commands on these actuators using `data.actuator(name).ctrl[0]` or
`data.ctrl[model.actuator_ctrladr[id]]`. The joint-output actuators for OSC and
gripper use commands from those separate slots.

In scoped JSX, pass joint, site, and actuator references explicitly in plugin
config values. The compiler resolves them to the instance's emitted names.

| Plugin | Commands | Configuration |
| --- | --- | --- |
| `mujoco_world.osc` | World-frame target XYZ followed by quaternion WXYZ | Required `site` and per-joint positive `limits`. Defaults `kp=150`, `damping=2`, `null_kp=10`, `coupled=false`. Set `coupled=true` for the six-dimensional inertia solve. |
| `mujoco_world.parallel_gripper` | One closure value clamped to [-1, 1] | Required `ranges`, two directed positions per joint. Defaults `kp=1000`, `kv=0`, `force=20`. |
| `mujoco_world.kinematic_position` | Absolute scalar joint targets on each output actuator's own control | Defaults `kp=100`, `kv=20`. MuJoCo's contact solver can deflect the drive. |

OSC joints must be ancestors of the configured site. The reset posture is
`model.qpos0`. To use a different posture for one `MjData`, set its
`plugin_state` slice starting at `model.plugin_stateadr[instance_id]` to the
joint coordinates in the configured order. After resetting data, call
`mj_forward` and initialize the Cartesian target from the current site pose.
See [the Python example](../examples/run.py).

For the kinematic-position migration, the plugin applies inertia-scaled PD
forces using upstream bias and passive forces. It tracks commanded coordinates
in free motion. BCRL's original prescribed drive is contact-invariant, so
contact-rich trajectories can differ.
