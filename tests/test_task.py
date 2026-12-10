import json

import mujoco
import numpy as np
import pytest

from mujoco_world import AssetRepository


def test_compiled_task_uses_independent_mjdata(tmp_path):
    entry = tmp_path / "task.tsx"
    entry.write_text("""
import {dist, e, task} from "mjcf";

export default function World() {
  task.initial("slide", dist.uniform(0.1, 0.2));
  task.controls(["drive"], [0]);
  task.keyboard([{code: "KeyD", label: "Drive", command: {type: "set", control: "drive", value: 0.5}}]);
  task.horizon(2);
  task.state("last", e.qpos("slide"), e.qpos("slide"));
  task.state("lagged", e.qpos("slide"), e.state("last"));
  task.observe("lagged", e.state("lagged"));
  task.observe("current", e.qpos("slide"));
  task.target("slide", 0.75);
  task.reward(e.qpos("slide"));
  task.success(e.gt(e.qpos("slide"), 0));
  task.camera("process_view");
  task.groups([1]);
  task.image(32, 24);
  return <mujoco>
    <option gravity="0 0 0" timestep={0.01}/>
    <worldbody>
      <camera name="process_view"/>
      <body><joint name="slide" type="slide"/><geom type="sphere" size={0.1} mass={1}/></body>
    </worldbody>
    <actuator><motor name="drive" joint="slide"/></actuator>
  </mujoco>;
}
""")
    world = AssetRepository().load(entry).compile()
    task = world.task
    first = task.reset(seed=1234)
    second = task.reset(seed=1234)
    assert isinstance(world.model, mujoco.MjModel)
    assert isinstance(first, mujoco.MjData)
    assert first.model is world.model is task.model
    np.testing.assert_array_equal(first.qpos, second.qpos)
    assert task.reset(seed=1235).qpos[0] != first.qpos[0]
    np.testing.assert_array_equal(task.target_qpos(first.qpos), [0.75])
    assert first.qpos[0] < 0.2

    with pytest.raises(ValueError, match="renderer callback"):
        task.step(first, [1], mode="image")
    with pytest.raises(ValueError, match="finite action"):
        task.step(first, [])
    assert first.time == 0

    def renderer(model, data, *, camera, width, height, groups):
        assert model is world.model and data is first
        assert camera == "process_view"
        assert groups == (1,)
        return np.zeros((height, width, 3), dtype=np.uint8)

    observation, reward, terminated, truncated, info = task.step(
        first, [1], mode="both", renderer=renderer,
    )
    assert observation["image"].shape == (24, 32, 3)
    assert observation["state"]["lagged"] == pytest.approx(second.qpos[0])
    assert observation["state"]["current"] > observation["state"]["lagged"]
    assert reward == pytest.approx(first.qpos[0])
    assert (terminated, truncated, info) == (False, False, {"success": True, "reset_valid": True})
    assert first.time == pytest.approx(0.01) and second.time == 0
    assert task.step(first, [1])[3] is True
    second.ctrl[0] = 1
    mujoco.mj_step(world.model, second)
    mujoco.mj_forward(world.model, second)
    assert task.record_tick(second)[3] is False
    assert task.evaluate(second)[3] is False
    assert second.time == pytest.approx(0.01)
    with pytest.raises(ValueError, match="different MuJoCo model"):
        task.observe(mujoco.MjData(mujoco.MjModel.from_xml_string("<mujoco/>")))

    exported = world.write(tmp_path / "web-world", include_task=True)
    metadata = json.loads(exported.with_name("task.json").read_text())
    assert metadata["task"]["horizon"] == 2
    assert metadata["task"]["keyboard"] == [
        {"code": "KeyD", "label": "Drive", "command": {"type": "set", "control": "drive", "value": 0.5}},
    ]
    assert metadata["exports"] == dict(world.exports)


def test_plain_world_has_no_task(tmp_path):
    entry = tmp_path / "model.xml"
    entry.write_text("<mujoco/>")
    world = AssetRepository().load(entry).compile()
    assert world.task is None
    assert isinstance(world.model, mujoco.MjModel)
