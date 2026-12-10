"""Generate reference poses and task outcomes with official MuJoCo 4.0.1."""

import json
import math
import os
import sys
from pathlib import Path

import mujoco
from mujoco_world import AssetRepository

root = Path(sys.argv[1])
mujoco.mj_loadPluginLibrary(str(Path(sys.argv[2]).resolve()))
repo = AssetRepository.discover()
root.mkdir(parents=True, exist_ok=True)


def capture(data):
    return {"time": data.time, "qpos": data.qpos.tolist(), "qvel": data.qvel.tolist(), "ctrl": data.ctrl.tolist()}


for name, entry in (
    ("stock", "@examples/world"),
    ("controllers", "@examples/controllers"),
    ("pusht", "@pusht/pusht"),
):
    world = repo.load(entry).compile(seed=7)
    world.write(root / name, include_task=True)
    task = world.task
    model = world.model
    scenarios = []
    for seed in ([0, 1, 7, 1234, 2**64-2] if task else [0]):
        data = task.reset(seed) if task else mujoco.MjData(model)
        reset = capture(data)
        if name == "stock":
            data.ctrl[:] = [0.2, -0.13]
        elif name == "controllers":
            for name_, value in zip(("arm_px", "arm_py", "arm_pz", "arm_qw", "closure", "cart_target"),
                                    (0.16, 0.04, 0.2, 1.0, 1.0, 0.2)):
                data.actuator(world.exports[f"demo/{name_}"]).ctrl[0] = value
        else:
            # Move the pusher slightly, so this fixture evaluates integrated
            # control without relying on a contact manifold near a threshold.
            data.ctrl[:] += [0.005, -0.005]
        controls = data.ctrl.tolist()
        outputs = []
        checkpoints = []
        steps = 20 if task else 120
        mujoco.mj_forward(model, data)
        first_forces = data.actuator_force.tolist()
        for i in range(steps):
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            if i in (0, 1, 2, 5, 19, 59):
                checkpoints.append((i, capture(data), data.qacc.tolist(), data.actuator_force.tolist()))
            if task:
                observations, reward, terminated, truncated, info = task.record_tick(data)
                outputs.append({"observation": observations.tolist(), "reward": reward,
                                "terminated": terminated, "truncated": truncated, **info})
        scenarios.append({"seed": str(seed), "reset": reset, "controls": controls,
                          "steps": steps, "final": capture(data), "outputs": outputs, "first_forces": first_forces,
                          "checkpoints": checkpoints})
    (root / f"{name}.json").write_text(json.dumps(scenarios))

if os.environ.get("MUJOCO_WORLD_TEST_PANDA") == "1":
    repo.load("@examples/panda").compile().write(root / "panda", include_task=True)

push = {
    "qpos": [-0.32, -0.05, 0, 0, 0], "ctrl": [-0.22, -0.05],
    "push_ticks": 20, "retract_x": -0.8, "retract_ticks": 8, "coast_ticks": 50,
}
coasting = repo.load("@pusht/pusht").compile(parameters={"block_damping": 0, "block_frictionloss": 0})
coasting.write(root / "pusht-coasting")
for path, threshold in ((root / "pusht", 0.01), (root / "pusht-coasting", 0.9)):
    for_sliding = path.name == "pusht-coasting"
    model = mujoco.MjModel.from_xml_path(str(path / "model.xml"))
    data = mujoco.MjData(model)
    data.qpos[:], data.ctrl[:] = push["qpos"], push["ctrl"]
    mujoco.mj_step(model, data, nstep=push["push_ticks"])
    assert data.qpos[2] > 0.01
    data.ctrl[0] = push["retract_x"]
    mujoco.mj_step(model, data, nstep=push["retract_ticks"])
    assert data.ncon == 0
    linear, angular = math.hypot(*data.qvel[2:4]), abs(data.qvel[4])
    assert min(linear, angular) > 1e-3
    mujoco.mj_step(model, data, nstep=push["coast_ticks"])
    ratios = math.hypot(*data.qvel[2:4]) / linear, abs(data.qvel[4]) / angular
    assert (min(ratios) > threshold if for_sliding else max(ratios) < threshold), ratios
(root / "pusht-push.json").write_text(json.dumps(push))

for name, xml in (
    ("sphere_plane", """
<mujoco><option timestep="0.002"/>
  <worldbody>
    <geom type="plane" size="1 1 .05" condim="1"/>
    <body pos="0 0 .16">
      <joint type="slide" axis="0 0 1"/>
      <geom type="sphere" size=".1" mass="1" condim="1"/>
    </body>
  </worldbody>
</mujoco>"""),
    ("joint_limit", """
<mujoco><option timestep="0.002" integrator="implicitfast" gravity="0 0 0"/>
  <worldbody><body>
    <joint name="slide" type="slide" axis="1 0 0" range="-.1 .1" damping="1"/>
    <geom type="box" size=".1 .1 .1" mass="1"/>
  </body></worldbody>
  <actuator><motor joint="slide"/></actuator>
</mujoco>"""),
):
    path = root / f"{name}.xml"
    path.write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    if name == "joint_limit":
        data.ctrl[:] = 8.0
    for _ in range(160):
        mujoco.mj_step(model, data)
    contact = data.ncon if name == "sphere_plane" else data.nefc
    assert contact > 0
    (root / f"{name}.json").write_text(json.dumps(capture(data)))
