import copy
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from mujoco_world import AssetRepository
from mujoco_world.obstore import LocalStore

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "controllers.jsx"


@pytest.fixture(scope="module", autouse=True)
def register_plugins():
    library = os.environ.get("MUJOCO_WORLD_PLUGIN_LIBRARY")
    if not library:
        pytest.skip("set MUJOCO_WORLD_PLUGIN_LIBRARY to the CMake-built library")
    mujoco.mj_loadPluginLibrary(str(Path(library).resolve()))


def control(data, names, name, value):
    data.actuator(names["demo/" + name]).ctrl[0] = value


def force(data, names, name):
    return data.actuator(names["demo/" + name]).force[0]


def reset_pose(model, data, names):
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    site = data.site(names["demo/tool"])
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, site.xmat.reshape(-1))
    for axis, value in zip(("px", "py", "pz", "qw", "qx", "qy", "qz"), [*site.xpos, *quaternion]):
        control(data, names, "arm_" + axis, value)


def test_osc_force_limits_and_data_copy():
    world = AssetRepository().load(EXAMPLE).compile()
    model, names = world.model, world.exports
    first, second = mujoco.MjData(model), mujoco.MjData(model)
    reset_pose(model, first, names)
    reset_pose(model, second, names)
    control(first, names, "arm_px", 100)
    control(first, names, "arm_pz", 100)  # Direction outside the rig's Jacobian rank.
    mujoco.mj_forward(model, first)
    mujoco.mj_forward(model, second)
    assert force(first, names, "arm_fx") == pytest.approx(30)
    assert force(second, names, "arm_fx") == pytest.approx(0, abs=1e-8)
    assert np.isfinite(first.actuator_force).all()
    first.plugin_state[0] = 0.123
    copied = copy.copy(first)
    assert copied.plugin_state[0] == pytest.approx(0.123)
    mujoco.mj_step(model, copied)
    assert copied.time > first.time
    mujoco.mj_resetData(model, first)
    assert first.plugin_state[0] == pytest.approx(0)
    assert second.plugin_state[0] == pytest.approx(0)


def test_gripper_endpoints_and_force_limits():
    world = AssetRepository().load(EXAMPLE).compile()
    model, names = world.model, world.exports
    data = mujoco.MjData(model)
    reset_pose(model, data, names)
    control(data, names, "closure", -1)
    mujoco.mj_forward(model, data)
    assert force(data, names, "finger_fl") == pytest.approx(0)
    assert force(data, names, "finger_fr") == pytest.approx(0)
    control(data, names, "closure", 3)
    mujoco.mj_forward(model, data)
    assert force(data, names, "finger_fl") == pytest.approx(20)
    assert force(data, names, "finger_fr") == pytest.approx(-20)


@pytest.mark.parametrize("obstacle", [False, True])
def test_kinematic_targets_yield_to_contact(obstacle):
    world = AssetRepository().load(EXAMPLE).compile(parameters={"obstacle": obstacle})
    model, names = world.model, world.exports
    data = mujoco.MjData(model)
    reset_pose(model, data, names)
    control(data, names, "cart_target", 0.4)
    for _ in range(400):
        mujoco.mj_step(model, data)
    position = data.joint(names["demo/cart_x"]).qpos[0]
    if obstacle:
        assert data.ncon > 0
        assert 0.15 < position < 0.22
    else:
        assert position == pytest.approx(0.4, abs=0.005)


@pytest.mark.parametrize("coupled", [False, True])
def test_osc_matches_upstream_jacobian_and_inertia(coupled):
    world = AssetRepository().load(EXAMPLE).compile()
    xml, names = world.xml, world.exports
    site_name = names["demo/tool"]
    flag = str(coupled).lower()
    xml = xml.replace(
        f'value="{site_name}"/>',
        f'value="{site_name}"/><config key="coupled" value="{flag}"/>',
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    reset_pose(model, data, names)
    site = data.site(names["demo/tool"])
    delta = np.array([0.013, -0.018, 0])
    for axis, value in zip(("px", "py", "pz"), site.xpos + delta):
        control(data, names, "arm_" + axis, value)
    mujoco.mj_forward(model, data)

    dofs = [model.joint(names["demo/" + name]).dofadr[0] for name in ("arm_x", "arm_y", "arm_yaw")]
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site.id)
    jacobian = np.vstack((jacp, jacr))[:, dofs]
    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    inertia = jacobian @ np.linalg.solve(mass[np.ix_(dofs, dofs)], jacobian.T)
    error = np.r_[150 * delta, np.zeros(3)]
    if coupled:
        wrench = np.linalg.pinv(inertia, rcond=1e-5) @ error
    else:
        wrench = np.r_[np.linalg.pinv(inertia[:3, :3], rcond=1e-5) @ error[:3], np.zeros(3)]
    expected = np.clip(jacobian.T @ wrench + data.qfrc_bias[dofs], [-30, -30, -15], [30, 30, 15])
    actual = [force(data, names, name) for name in ("arm_fx", "arm_fy", "arm_tz")]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)


def test_controller_instances_keep_plugin_references_local(tmp_path):
    source = tmp_path / "pair.jsx"
    source.write_text("""
        import Rig from "asset://examples/controller-rig.jsx";
        export default function World(self) {
          return <mujoco><worldbody>
            <body pos={[0, -1, 0]}><Rig name="left"/></body>
            <body pos={[0, 1, 0]}><Rig name="right"/></body>
          </worldbody></mujoco>;
        }
    """)
    repo = AssetRepository()
    repo["examples"] = LocalStore(EXAMPLE.parent)
    world = repo.load(source).compile()
    model = world.model
    disk = mujoco.MjModel.from_xml_path(str(world.write(tmp_path / "export")))
    assert model.nplugin == disk.nplugin == 6
    assert model.nu == 2 * 14
    data = mujoco.MjData(model)
    data.actuator(world.exports["left/cart_target"]).ctrl[0] = 0.2
    for _ in range(400):
        mujoco.mj_step(model, data)
    assert data.joint(world.exports["left/cart_x"]).qpos[0] == pytest.approx(0.2, abs=0.005)
    assert data.joint(world.exports["right/cart_x"]).qpos[0] == pytest.approx(0.0, abs=1e-8)
