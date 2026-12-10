import json
from xml.etree import ElementTree
from zipfile import ZipFile

import mujoco
import numpy as np
import pytest

from mujoco_world import AssetRepository, CompiledWorld


def test_compiled_task_uses_independent_mjdata(tmp_path):
    entry = tmp_path / "task.tsx"
    entry.write_text("""
import {dist, e, task} from "mjcf";

export default function World(self) {
  self.alias("command", self.children.drive);
  task.initial("slide", dist.uniform(0.1, 0.2));
  task.controls(["command"], [0]);
  task.keyboard([{code: "KeyD", label: 'Drive & "move" →', command: {type: "set", control: "command", value: 0.5}}]);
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
    <custom><text name="note" data="preserved"/></custom>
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

    exported = world.write(tmp_path / "web-world")
    assert sorted(path.name for path in exported.parent.iterdir()) == ["model.xml"]
    text = ElementTree.parse(exported).find("./custom/text[@name='mujoco_world.task']")
    metadata = json.loads(text.attrib["data"])
    assert metadata["task"]["horizon"] == 2
    assert metadata["task"]["keyboard"] == [
        {"code": "KeyD", "label": 'Drive & "move" →', "command": {"type": "set", "control": "command", "value": 0.5}},
    ]
    assert metadata["exports"] == dict(world.exports)

    mjz = world.write_mjz(tmp_path / "portable.mjz")
    with ZipFile(mjz) as archive:
        assert archive.namelist() == ["model.xml"]
        assert archive.read("model.xml") == exported.read_bytes()
    binary = tmp_path / "compiled.mjb"
    binary.write_bytes(world.to_mjb())
    for model in (mujoco.MjSpec.from_file(str(mjz)).compile(), mujoco.MjModel.from_binary_path(str(binary))):
        recovered = CompiledWorld.from_model(model)
        assert recovered.model is model is recovered.task.model
        assert recovered.exports == world.exports
        assert recovered.exports["command"] == "drive"
        assert recovered.task.action_names == task.action_names
        assert recovered.task.keyboard == task.keyboard
        assert model.text_data.startswith(b"preserved\0")
        expected_data = task.reset(seed=1234)
        actual_data = recovered.task.reset(seed=1234)
        np.testing.assert_array_equal(actual_data.qpos, expected_data.qpos)
        expected = task.step(expected_data, [1])
        actual = recovered.task.step(actual_data, [1])
        assert actual == expected
        assert recovered.to_mjb()
        with pytest.raises(ValueError, match="original XML and assets"):
            recovered.write_mjz(tmp_path / "missing.mjz")


def test_plain_world_has_no_task(tmp_path):
    entry = tmp_path / "model.xml"
    entry.write_text("<mujoco/>")
    world = AssetRepository().load(entry).compile()
    assert world.task is None
    assert isinstance(world.model, mujoco.MjModel)
    assert CompiledWorld.from_model(world.model).task is None
    with pytest.raises(ValueError, match="no mujoco_world.task"):
        CompiledWorld.from_model(mujoco.MjModel.from_xml_string("<mujoco/>"))


@pytest.mark.parametrize("data,error", [
    ("not-json", "Invalid mujoco_world.task"),
    ('{&quot;version&quot;:2}', "Unsupported mujoco_world.task version"),
])
def test_invalid_embedded_task_metadata(data, error):
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><custom><text name="mujoco_world.task" data="{data}"/></custom></mujoco>',
    )
    with pytest.raises(ValueError, match=error):
        CompiledWorld.from_model(model)
