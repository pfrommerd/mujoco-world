import copy
import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from mujoco_world import load_model

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "controllers.jsx"


@pytest.fixture(scope="module", autouse=True)
def register_plugins():
    library = os.environ.get("MUJOCO_WORLD_PLUGIN_LIBRARY")
    if not library:
        pytest.skip("set MUJOCO_WORLD_PLUGIN_LIBRARY to the CMake-built library")
    mujoco.mj_loadPluginLibrary(str(Path(library).resolve()))


def control(data, name, value):
    data.actuator("demo_" + name).ctrl[0] = value


def force(data, name):
    return data.actuator("demo_" + name).force[0]


def reset_pose(model, data):
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    site = data.site("demo_tool")
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, site.xmat.reshape(-1))
    for axis, value in zip(("px", "py", "pz", "qw", "qx", "qy", "qz"), [*site.xpos, *quaternion]):
        control(data, "arm_" + axis, value)


def test_osc_force_limits_and_data_copy():
    model = load_model(EXAMPLE)
    first, second = mujoco.MjData(model), mujoco.MjData(model)
    reset_pose(model, first)
    reset_pose(model, second)
    control(first, "arm_px", 100)
    control(first, "arm_pz", 100)  # Direction outside the rig's Jacobian rank.
    mujoco.mj_forward(model, first)
    mujoco.mj_forward(model, second)
    assert force(first, "arm_fx") == pytest.approx(30)
    assert force(second, "arm_fx") == pytest.approx(0, abs=1e-8)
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
    model = load_model(EXAMPLE)
    data = mujoco.MjData(model)
    reset_pose(model, data)
    control(data, "closure", -1)
    mujoco.mj_forward(model, data)
    assert force(data, "finger_fl") == pytest.approx(0)
    assert force(data, "finger_fr") == pytest.approx(0)
    control(data, "closure", 3)
    mujoco.mj_forward(model, data)
    assert force(data, "finger_fl") == pytest.approx(20)
    assert force(data, "finger_fr") == pytest.approx(-20)


@pytest.mark.parametrize("obstacle", [False, True])
def test_kinematic_targets_yield_to_contact(obstacle):
    model = load_model(EXAMPLE, parameters={"obstacle": obstacle})
    data = mujoco.MjData(model)
    reset_pose(model, data)
    control(data, "cart_target", 0.4)
    for _ in range(400):
        mujoco.mj_step(model, data)
    position = data.joint("demo_cart_x").qpos[0]
    if obstacle:
        assert data.ncon > 0
        assert 0.15 < position < 0.22
    else:
        assert position == pytest.approx(0.4, abs=0.005)


@pytest.mark.parametrize("coupled", [False, True])
def test_osc_matches_upstream_jacobian_and_inertia(coupled):
    from mujoco_world import compile_world

    xml = compile_world(EXAMPLE).xml
    flag = str(coupled).lower()
    xml = xml.replace('value="demo_tool"/>', f'value="demo_tool"/><config key="coupled" value="{flag}"/>')
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    reset_pose(model, data)
    site = data.site("demo_tool")
    delta = np.array([0.013, -0.018, 0])
    for axis, value in zip(("px", "py", "pz"), site.xpos + delta):
        control(data, "arm_" + axis, value)
    mujoco.mj_forward(model, data)

    dofs = [model.joint("demo_" + name).dofadr[0] for name in ("arm_x", "arm_y", "arm_yaw")]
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
    actual = [force(data, name) for name in ("arm_fx", "arm_fy", "arm_tz")]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)
