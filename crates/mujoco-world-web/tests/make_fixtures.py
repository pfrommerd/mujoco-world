"""Generate reference poses and task outcomes with official MuJoCo 4.0.1."""

import json
import math
import os
import struct
import sys
import zlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import mujoco
from mujoco_world import AssetRepository

assert mujoco.__version__ == "4.0.1", mujoco.__version__
root = Path(sys.argv[1])
mujoco.mj_loadPluginLibrary(str(Path(sys.argv[2]).resolve()))
repo = AssetRepository.discover()
root.mkdir(parents=True, exist_ok=True)


def capture(data):
    return {"time": data.time, "qpos": data.qpos.tolist(), "qvel": data.qvel.tolist(), "ctrl": data.ctrl.tolist()}


def mesh_geometry(model, geom_name):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom = model.geom(geom_name).id
    mesh = model.geom_dataid[geom]
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    rotation = data.geom_xmat[geom].reshape(3, 3).T
    vertices = model.mesh_vert[start:start + count] @ rotation + data.geom_xpos[geom]
    start, count = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
    faces = model.mesh_face[start:start + count]
    normals = model.mesh_normal[model.mesh_normaladr[mesh] + model.mesh_facenormal[start:start + count]] @ rotation
    texcoords = None
    if model.mesh_texcoordnum[mesh]:
        texcoords = model.mesh_texcoord[model.mesh_texcoordadr[mesh] + model.mesh_facetexcoord[start:start + count]].tolist()
    return {
        "vertices": vertices.tolist(), "faces": faces.tolist(), "normals": normals.tolist(), "texcoords": texcoords,
    }


for name, entry in (
    ("stock", "@examples/world"),
    ("controllers", "@examples/controllers"),
    ("pusht", "@pusht/pusht"),
):
    world = repo.load(entry).compile(seed=7)
    world.write(root / name)
    task = world.task
    model = world.model
    if name == "stock":
        mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(root / "stock.mjb"), None)
        with ZipFile(root / "stock.mjz", "w", compression=ZIP_DEFLATED) as archive:
            for file in (root / "stock").rglob("*"):
                if file.is_file():
                    archive.write(file, f"stock/{file.relative_to(root / 'stock').as_posix()}")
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
    repo.load("@examples/panda").compile().write(root / "panda")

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

mixed = root / "mixed-joints"
mixed.mkdir(exist_ok=True)
entry = mixed / "model.xml"
entry.write_text("""<mujoco model="mixed joints">
  <worldbody>
    <body pos=".1 .2 2" quat=".9238795325 0 .3826834324 0">
      <freejoint name="floating"/>
      <geom type="box" size=".15 .2 .25" mass="2"/>
    </body>
    <body pos=".3 .2 1">
      <joint type="ball" pos=".02 0 .01" name="ball" damping=".05"/>
      <geom pos=".07 .09 -.16" type="box" size=".05 .06 .14" mass="1"/>
      <body pos="0 0 -.3">
        <joint type="hinge" axis="1 0 0" name="hinge" ref="15"/>
        <geom pos=".01 .03 -.09" size=".05" mass=".5"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor name="drive" joint="hinge"/></actuator>
  <keyframe><key name="ready" time=".7" ctrl=".125"/></keyframe>
</mujoco>""")
rk4 = root / "mixed-joints-rk4.xml"
rk4.write_text(entry.read_text().replace('<worldbody>', '<option integrator="RK4"/><worldbody>'))
for name, entry in (("mixed-joints", entry), ("mixed-joints-rk4", rk4)):
    model = mujoco.MjModel.from_xml_path(str(entry))
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(root / f"{name}.mjb"), None)
    data = mujoco.MjData(model)
    initial = capture(data)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    keyframe = capture(data)
    mujoco.mj_resetData(model, data)
    velocity = [.13, -.08, .21, -.43, .78, .58, .46, -.22, .7, .34]
    data.qvel[:] = velocity
    data.ctrl[0] = .025
    checkpoints = []
    for tick in range(61):
        if tick in (0, 1, 10, 60):
            mujoco.mj_forward(model, data)
            checkpoints.append({
                **capture(data), "tick": tick, "qacc": data.qacc.tolist(),
                "xpos": data.xpos.ravel().tolist(),
            })
        mujoco.mj_step(model, data)
    (root / f"{name}.json").write_text(json.dumps({
        "reset": initial, "velocity": velocity, "qpos_addresses": model.jnt_qposadr.tolist(),
        "dof_addresses": model.jnt_dofadr.tolist(), "checkpoints": checkpoints, "keyframe": keyframe,
    }))

urdf = root / "urdf"
(urdf / "assets").mkdir(parents=True)
(urdf / "assets" / "tetra.obj").write_text(
    "v 0 0 0\nv .1 0 0\nv 0 .1 0\nv 0 0 .1\n"
    "vt .25 .5\nvt .75 .5\nvt .5 .25\nvt .125 .85\n"
    "vn 0 0 -1\nvn 0 -1 0\nvn -1 0 0\nvn 1 1 1\n"
    "f 1/3/1 3/2/1 2/1/1\nf -4/-1/-3 -3/-2/-3 -1/-3/-3\n"
    "f 1/1/3 4/4/3 3/2/3\nf 2/4/4 3/3/4 4/2/4\n"
)
tetra = [0, 0, 0, .1, 0, 0, 0, .15, 0, 0, 0, .11]
tetra_faces = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
tetra_normals = [-1, -1, -1, 1, .2, .3, .1, 1, .2, .3, .1, 1]
tetra_uv = [0, .125, .9, .15, .15, .85, .8, .9]
(urdf / "assets" / "detail.msh").write_bytes(
    struct.pack("<4i12f12f8f12i", 4, 4, 4, 4, *tetra, *tetra_normals, *tetra_uv, *tetra_faces)
)
robot = urdf / "arm.urdf"
robot.write_text("""<robot name="reference arm">
  <mujoco>
    <compiler strippath="false" discardvisual="false" eulerseq="Zxy"/>
    <option gravity="0 0 -3"/>
    <size nuserdata="3"/>
  </mujoco>
  <material name="red"><color rgba=".9 .1 .2 1"/></material>
  <link name="base"/>
  <link name="driver">
    <inertial><origin xyz=".1 0 0" rpy=".05 .14 -.2"/><mass value="1.4"/>
      <inertia ixx=".20" iyy=".22" izz=".30" ixy=".02" ixz="0" iyz=".01"/></inertial>
    <visual name="skin"><geometry><mesh filename="assets/tetra.obj" scale="1 1 2"/></geometry><material name="red"/></visual>
    <visual name="detail"><origin xyz="-.14 .1 .07"/><geometry><mesh filename="assets/detail.msh" scale="-1 1 2"/></geometry><material><color rgba=".12 .65 .12 1"/></material></visual>
    <collision name="arm"><geometry><box size=".15 .3 .12"/></geometry></collision>
  </link>
  <link name="tip">
    <collision name="tip collider"><origin xyz=".02 .01 0"/><geometry><capsule radius=".05" length=".15"/></geometry></collision>
  </link>
  <link name="follower">
    <inertial><mass value=".8"/><inertia ixx=".07" iyy=".08" izz=".09" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision name="lead screw"><geometry><cylinder radius=".08" length=".24"/></geometry></collision>
  </link>
  <joint name="sweep" type="revolute">
    <parent link="base"/><child link="driver"/><origin xyz="0 0 1" rpy=".12 -.2 .25"/>
    <axis xyz="0 1 0"/><dynamics damping=".04"/><limit lower="-1" upper="1" effort="3" velocity="4"/>
  </joint>
  <joint name="weld tip" type="fixed">
    <parent link="driver"/><child link="tip"/><origin xyz=".3 0 0" rpy=".2 .1 .05"/>
  </joint>
  <joint name="follow" type="prismatic">
    <parent link="base"/><child link="follower"/><origin xyz="1 0 1"/><axis xyz="0 1 0"/>
    <mimic joint="sweep" multiplier="1.4" offset=".025"/>
  </joint>
</robot>""")
model = mujoco.MjModel.from_xml_path(str(robot))
mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(urdf / "upstream.mjb"), None)
data = mujoco.MjData(model)
data.qpos[:] = [.08, .15]
data.qvel[:] = [.13, -.08]
data.qfrc_applied[:] = [1., -.2]
checkpoints = []
for tick in range(51):
    if tick in (0, 1, 10, 50):
        mujoco.mj_forward(model, data)
        checkpoints.append({"tick": tick, **capture(data), "qacc": data.qacc.tolist(), "xpos": data.xpos.ravel().tolist()})
    mujoco.mj_step(model, data)
(urdf / "reference.json").write_text(json.dumps({
    "body_names": [model.body(i).name for i in range(model.nbody)],
    "geom_names": [model.geom(i).name for i in range(model.ngeom)],
    "meshes": {name: mesh_geometry(model, name) for name in ("skin", "detail")},
    "checkpoints": checkpoints,
}))

sensors = root / "sensors"
sensors.mkdir()
entry = sensors / "model.xml"
entry.write_text("""<mujoco model="sensor frames">
  <compiler angle="radian"/>
  <option timestep=".002" integrator="RK4" magnetic=".2 -.3 .4"/>
  <worldbody>
    <site name="stationary" pos=".1 -.2 .3" quat=".8 .6 0 0" size=".01"/>
    <body name="arm" pos="0 0 1">
      <joint name="hinge" axis="0 1 0" range="-.8 .8"/>
      <inertial pos="0 .1 -.2" quat=".8 .6 0 0" mass="2" diaginertia=".12 .16 .2"/>
      <geom pos="0 0 -.1" size=".06" contype="0" conaffinity="0"/>
      <site name="imu" pos=".2 0 -.4" quat=".8 0 .6 0" size=".01"/>
      <body name="pendulum" pos=".17 0 -.34">
        <joint name="ball" type="ball"/>
        <geom pos="0 0 -.1" type="box" size=".05 .06 .08" mass=".4"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor name="motor" joint="hinge" gear="2"/></actuator>
  <sensor>
    <accelerometer name="accel" site="imu" user="1 2"/>
    <velocimeter name="local_velocity" site="imu"/>
    <gyro name="gyro" site="imu" cutoff=".3"/>
    <magnetometer name="field" site="imu"/>
    <jointpos name="joint_position" joint="hinge"/>
    <jointvel name="joint_velocity" joint="hinge"/>
    <jointactuatorfrc name="joint_force" joint="hinge"/>
    <actuatorpos name="motor_length" actuator="motor"/>
    <actuatorvel name="motor_velocity" actuator="motor"/>
    <actuatorfrc name="motor_force" actuator="motor"/>
    <ballquat name="ball_quaternion" joint="ball"/>
    <ballangvel name="ball_velocity" joint="ball"/>
    <jointlimitpos name="limit_position" joint="hinge"/>
    <jointlimitvel name="limit_velocity" joint="hinge"/>
    <jointlimitfrc name="limit_force" joint="hinge"/>
    <framepos name="inertial_position" objtype="body" objname="arm"/>
    <framequat name="inertial_rotation" objtype="body" objname="arm"/>
    <framexaxis name="relative_x" objtype="site" objname="imu" reftype="site" refname="stationary"/>
    <frameyaxis name="relative_y" objtype="site" objname="imu" reftype="site" refname="stationary"/>
    <framezaxis name="relative_z" objtype="site" objname="imu" reftype="site" refname="stationary"/>
    <framelinvel name="relative_velocity" objtype="xbody" objname="pendulum" reftype="body" refname="arm"/>
    <frameangvel name="relative_spin" objtype="xbody" objname="pendulum" reftype="body" refname="arm"/>
    <framelinacc name="world_acceleration" objtype="site" objname="imu"/>
    <frameangacc name="world_angular_acceleration" objtype="site" objname="imu"/>
    <subtreecom name="com" body="arm"/>
    <subtreelinvel name="com_velocity" body="arm"/>
    <subtreeangmom name="angular_momentum" body="arm"/>
    <clock name="simulation_time"/>
  </sensor>
</mujoco>""")
model = mujoco.MjModel.from_xml_path(str(entry))
mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(sensors / "upstream.mjb"), None)
data = mujoco.MjData(model)
data.qpos[:] = [.2, math.cos(.13), 0., math.sin(.13), 0.]
data.qvel[:] = [.52, -.2, .3, .17]
data.ctrl[:] = [.41]
state = capture(data)
mujoco.mj_forward(model, data)
forward = data.sensordata.tolist()
steps = []
for _ in range(5):
    mujoco.mj_step(model, data)
    steps.append(data.sensordata.tolist())
(sensors / "reference.json").write_text(json.dumps({
    "state": state, "forward": forward, "steps": steps,
    "sensors": [[model.sensor(i).name, int(model.sensor_adr[i]), int(model.sensor_dim[i])]
                for i in range(model.nsensor)],
}))

geometry = root / "geometry"
geometry.mkdir()
for name, extension, xml, velocity in [
    ("ellipsoid", "xml", """<mujoco model="ellipsoid geometry">
  <worldbody>
    <geom name="floor" type="plane" size="1 1 .05" condim="1"/>
    <geom name="beam" type="box" size=".03" fromto="-.3 .1 .1 -.45 .2 .3" contype="0" conaffinity="0"/>
    <body name="oval" pos="0 0 .108" quat=".8 .6 0 0">
      <freejoint/>
      <geom name="shell" type="ellipsoid" size=".14 .1 .22" density="250" condim="1"/>
      <site name="endpoints" type="ellipsoid" size=".02" fromto="0 0 0 0 0 .15"/>
    </body>
  </worldbody>
</mujoco>""", [.05, -.02, -.1, .1, .2, .03]),
    ("planar", "urdf", """<robot name="downward planar joint">
  <link name="world"/>
  <link name="tip"><collision name="capsule">
    <origin xyz=".04 .03 0" rpy="0 .15 .2"/>
    <geometry><capsule radius=".03" length=".18"/></geometry>
  </collision></link>
  <joint name="move" type="planar">
    <parent link="world"/><child link="tip"/>
    <origin xyz=".5 .2 1" rpy=".2 0 -.07"/>
    <axis xyz="0 0 -1"/><dynamics damping=".02"/>
  </joint>
</robot>""", [.1, .2, .3]),
]:
    entry = geometry / f"{name}.{extension}"
    entry.write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(entry))
    if name == "ellipsoid":
        assert model.geom_type[2] == mujoco.mjtGeom.mjGEOM_ELLIPSOID
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(geometry / f"{name}.mjb"), None)
    data = mujoco.MjData(model)
    data.qvel[:] = velocity
    checkpoints = []
    for tick in range(21):
        if tick in (0, 1, 10, 20):
            mujoco.mj_forward(model, data)
            checkpoints.append({
                **capture(data), "tick": tick, "qacc": data.qacc.tolist(),
                "geom_pos": data.geom_xpos.ravel().tolist(),
                "geom_mat": data.geom_xmat.ravel().tolist(),
                "site_pos": data.site_xpos.ravel().tolist(),
                "site_mat": data.site_xmat.ravel().tolist(),
            })
            if name == "ellipsoid" and tick == 0:
                assert data.ncon == 1
        mujoco.mj_step(model, data)
    (geometry / f"{name}.json").write_text(json.dumps({
        "checkpoints": checkpoints, "velocity": velocity,
        "geom_size": model.geom_size.ravel().tolist(), "site_size": model.site_size.ravel().tolist(),
    }))

contacts = root / "contacts"
contacts.mkdir()
contact_scene = """<mujoco model="contact configuration">
  <compiler fusestatic="true"/>
  <option gravity="0 0 0" impratio="1.3"/>
  <default><default class="grip">
    <pair condim="6" friction=".3 .4 .06 .02 .04" solimp=".85 .93 .035" gap=".006"/>
  </default></default>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 .1" contype="0" conaffinity="0"/>
    <body name="explicit" pos="0 0 .105">
      <freejoint/>
      <geom name="ball" size=".1" mass="2" contype="0" conaffinity="0"/>
    </body>
    <body name="obstacles" pos="1 0 1">
      <geom name="blocker" size=".1" margin=".009" gap=".009" friction=".7"
        solmix="3" solref=".08 1" solimp=".75 .94 .03"/>
    </body>
    <body name="mixed" pos="1.214 0 1">
      <joint type="slide" axis="1 0 0"/>
      <geom name="mix" size=".1" mass="1" margin=".008" gap=".006" condim="1"
        solmix="1" solref=".04 1" solimp=".9 .96 .02"/>
    </body>
    <body name="priority" pos=".788 0 1">
      <joint type="slide" axis="1 0 0"/>
      <geom size=".1" mass="1" margin=".008" condim="1" priority="2" solref=".07 1" solimp=".8 .9 0"/>
    </body>
    <body name="ghost" pos="1 .226 1">
      <joint type="slide" axis="0 1 0"/>
      <geom size=".1" mass="1" margin=".008" gap=".009"/>
    </body>
    <body name="excluded" pos="1 0 1.18">
      <joint type="slide" axis="0 0 1"/>
      <geom size=".1" mass="1"/>
    </body>
  </worldbody>
  <contact>
    <pair name="tread" class="grip" geom1="ball" geom2="floor" friction=".35" margin=".009" solreffriction=".05 1"/>
    <exclude name="ignore_ball_for_dynamic_contact" body1="world" body2="explicit"/>
    <exclude name="ignore_obstacle" body1="excluded" body2="obstacles"/>
  </contact>
</mujoco>"""
urdf_contact = """<robot name="urdf parent contact">
  <mujoco><option gravity="0 0 0"><flag filterparent="disable"/></option></mujoco>
  <link name="world"/>
  <link name="parent"><collision><geometry><sphere radius=".1"/></geometry></collision></link>
  <link name="child"><collision><geometry><sphere radius=".1"/></geometry></collision></link>
  <joint name="parent_slide" type="prismatic"><parent link="world"/><child link="parent"/><axis xyz="1 0 0"/></joint>
  <joint name="child_slide" type="prismatic"><parent link="parent"/><child link="child"/>
    <origin xyz=".195 0 0"/><axis xyz="1 0 0"/>
  </joint>
</robot>"""
for name, extension, xml, velocity in [
    ("configured", "xml", contact_scene, [.16, -.15, -.04, .07, -.02, .14, .1, .03, 0., 0.]),
    ("disabled", "xml", contact_scene.replace(
        'impratio="1.3"/>', 'impratio="1.3"><flag contact="disable"/></option>'),
     [.16, -.15, -.04, .07, -.02, .14, .1, .03, 0., 0.]),
    ("urdf-parent", "urdf", urdf_contact, [0., -.09]),
]:
    entry = contacts / f"{name}.{extension}"
    entry.write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(entry))
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(contacts / f"{name}.mjb"), None)
    data = mujoco.MjData(model)
    data.qvel[:] = velocity
    checkpoints = []
    for tick in range(21):
        if tick in (0, 1, 5, 20):
            mujoco.mj_forward(model, data)
            if tick == 0:
                if name == "configured":
                    assert data.ncon == 4 and (data.contact.efc_address < 0).sum() == 1, data.contact.geom
                    assert model.pair_friction[0].tolist() == [.35, .4, .06, .02, .04]
                elif name == "disabled":
                    assert data.ncon == 0
                else:
                    assert data.ncon == 1
            checkpoints.append({**capture(data), "tick": tick, "qacc": data.qacc.tolist()})
        mujoco.mj_step(model, data)
    (contacts / f"{name}.json").write_text(json.dumps({"checkpoints": checkpoints, "velocity": velocity}))

tendons = root / "tendons"
tendons.mkdir()
fixed_tendon_scene = """<mujoco model="fixed tendon">
  <compiler angle="radian"/>
  <option gravity="0 0 0" timestep=".001" integrator="implicitfast"/>
  <default><default class="elastic">
    <tendon stiffness="4 .2 .3" damping=".05 .12 .09" margin=".01"/>
  </default></default>
  <worldbody>
    <body name="frame" pos="0 0 1"><joint name="slider" type="slide" axis="1 0 0" ref=".12" springref=".08"/>
      <geom size=".1" mass="2" contype="0" conaffinity="0"/>
      <body name="arm"><joint name="hinge" type="hinge" axis="0 0 1" ref=".3" springref=".1"/>
        <geom pos=".2 0 0" size=".07" mass=".8" contype="0" conaffinity="0"/>
      </body>
    </body>
    <body name="separate" pos="0 .5 1"><joint name="other" type="slide" axis="0 1 0" ref=".1"/>
      <geom size=".09" mass="1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="driven" class="elastic" armature=".04" range="-.2 .25"
        actuatorfrcrange="-1.8 1.8" user="2 3" solreflimit=".07" solimplimit=".8 .94 .02">
      <joint joint="hinge" coef="-.45"/><joint joint="slider" coef="1.3"/><joint joint="other" coef=".4"/>
    </fixed>
    <fixed name="follower" springlength="-.1 .1" stiffness="3" damping=".04" frictionloss=".035"
        solreffriction=".012 1" solimpfriction=".75 .94 .02">
      <joint joint="other" coef="1.1"/>
    </fixed>
  </tendon>
  <equality><tendon name="mechanism" tendon1="driven" tendon2="follower"
      polycoef=".015 1.3 .2" solref=".12 1" solimp=".6 .8 .07"/></equality>
  <actuator>
    <motor name="motor" tendon="driven" gear="1.7" forcerange="-.8 .8"/>
    <position name="servo" tendon="driven" kp="3" kv=".3" gear=".7"/>
  </actuator>
  <sensor>
    <tendonpos name="length" tendon="driven"/>
    <tendonvel name="rate" tendon="driven"/>
    <tendonlimitpos name="limit" tendon="driven"/>
    <tendonlimitvel name="limit_speed" tendon="driven"/>
    <tendonlimitfrc name="limit_force" tendon="driven"/>
    <tendonactuatorfrc name="tension" tendon="driven"/>
    <actuatorpos name="servo_length" actuator="servo"/>
    <actuatorvel name="servo_rate" actuator="servo"/>
    <actuatorfrc name="servo_force" actuator="servo"/>
    <jointactuatorfrc name="slider_force" joint="slider"/>
  </sensor>
</mujoco>"""
for name, integrator in [("implicitfast", "implicitfast"), ("euler", "Euler"), ("rk4", "RK4")]:
    entry = tendons / f"{name}.xml"
    entry.write_text(fixed_tendon_scene.replace('integrator="implicitfast"', f'integrator="{integrator}"'))
    model = mujoco.MjModel.from_xml_path(str(entry))
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(tendons / f"{name}.mjb"), None)
    data = mujoco.MjData(model)
    data.qpos[:] = [.22, .21, .22]
    data.qvel[:] = [.08, .33, -.17]
    data.ctrl[:] = [1.4, .95]
    initial = capture(data)
    released = [.1, .15]
    checkpoints = []
    for tick in range(31):
        if tick == 10:
            data.ctrl[:] = released
        if tick in (0, 1, 5, 30):
            mujoco.mj_forward(model, data)
            if tick == 0:
                assert data.sensor("limit_force").data[0] > 0.
                assert data.actuator_force[0] < .8
            checkpoints.append({
                **capture(data), "tick": tick, "qacc": data.qacc.tolist(),
                "sensors": data.sensordata.tolist(), "forces": data.actuator_force.tolist(),
            })
        mujoco.mj_step(model, data)
    (tendons / f"{name}.json").write_text(json.dumps({
        "initial": initial, "checkpoints": checkpoints, "released": released,
    }))

spatial = root / "spatial-tendons"
spatial.mkdir()
entry = spatial / "model.xml"
entry.write_text("""<mujoco model="spatial tendons">
  <compiler angle="radian"/>
  <option integrator="implicitfast" gravity="0 0 -1" timestep=".001"/>
  <default>
    <geom contype="0" conaffinity="0"/>
    <site size=".012"/>
  </default>
  <worldbody>
    <geom name="ball" type="sphere" pos="0 0 1" size=".13"/>
    <geom name="inside_ball" type="sphere" pos="0 1.2 1" size=".13"/>
    <site name="left" pos="-.4 .03 .99"/>
    <site name="sphere_guide" pos="0 .3 1"/>
    <site name="cyl_left" pos="-.37 .65 .86"/>
    <site name="cyl_guide" pos=".04 .93 1"/>
    <site name="inside_left" pos=".30 1.46 1"/>
    <site name="inside_guide" pos=".01 1.2 1.01"/>
    <site name="straight_start" pos=".15 -.4 1.17"/>
    <site name="straight_end" pos=".56 .05 .90"/>
    <body name="arm" pos=".38 .025 1.08">
      <joint name="slide" type="slide" axis="1 0 0" ref=".1" springref=".16"/>
      <geom size=".04" mass="1.6"/>
      <site name="right"/>
      <site name="inside_right" pos=".03 .98 -.03"/>
      <body name="elbow" pos=".02 0 .02">
        <joint name="hinge" type="hinge" axis="0 0 1" springref=".12"/>
        <geom size=".04" mass=".4" pos=".07 .01 0"/>
        <site name="cyl_right" pos="0 .625 .03"/>
        <site name="mid" pos=".21 -.13 -.18"/>
      </body>
    </body>
    <body name="drum" pos=".03 .65 1">
      <joint name="drum_slide" type="slide" axis="0 1 0"/>
      <geom name="cylinder" type="cylinder" quat=".98 .1 .15 0" size=".12 .1" mass="1.7"/>
      <site name="drum_end" pos=".08 -.17 .25"/>
    </body>
  </worldbody>
  <tendon>
    <spatial name="pulley" width=".012" rgba=".9 .05 .9 1" stiffness="2.7" damping=".11" armature=".031">
      <site site="straight_start"/><site site="mid"/><site site="straight_end"/>
      <pulley divisor="2.5"/><site site="left"/><site site="drum_end"/>
      <pulley divisor="4"/><site site="right"/><site site="straight_end"/>
    </spatial>
    <spatial name="around_sphere" range=".6 .81" margin=".025">
      <site site="left"/><geom geom="ball" sidesite="sphere_guide"/><site site="right"/>
    </spatial>
    <spatial name="around_cylinder">
      <site site="cyl_left"/><geom geom="cylinder" sidesite="cyl_guide"/><site site="cyl_right"/>
    </spatial>
    <spatial name="through_sphere">
      <site site="inside_left"/><geom geom="inside_ball" sidesite="inside_guide"/><site site="inside_right"/>
    </spatial>
    <spatial name="clear_of_sphere">
      <site site="straight_start"/><geom geom="ball"/><site site="straight_end"/>
    </spatial>
  </tendon>
  <actuator>
    <motor name="drive" tendon="around_cylinder" gear=".65"/>
    <position name="position" tendon="around_sphere" gear="1.1" kp="2.1" kv=".07"/>
    <motor name="inside" tendon="through_sphere" gear=".3"/>
  </actuator>
  <sensor>
    <tendonpos name="pulley_length" tendon="pulley"/>
    <tendonvel name="pulley_rate" tendon="pulley"/>
    <tendonpos name="sphere_length" tendon="around_sphere"/>
    <tendonvel name="sphere_rate" tendon="around_sphere"/>
    <tendonlimitfrc name="sphere_limit_force" tendon="around_sphere"/>
    <tendonpos name="cylinder_length" tendon="around_cylinder"/>
    <tendonvel name="cylinder_rate" tendon="around_cylinder"/>
    <tendonpos name="inside_length" tendon="through_sphere"/>
    <tendonvel name="inside_rate" tendon="through_sphere"/>
    <tendonpos name="clear_length" tendon="clear_of_sphere"/>
    <actuatorfrc name="servo_force" actuator="position"/>
  </sensor>
</mujoco>""")
model = mujoco.MjModel.from_xml_path(str(entry))
mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(spatial / "upstream.mjb"), None)
data = mujoco.MjData(model)
data.qpos[:] = [.12, .21, -.02]
data.qvel[:] = [.08, .33, -.17]
data.ctrl[:] = [.32, .85, .14]
initial = capture(data)
checkpoints = []
for tick in range(31):
    if tick in (0, 1, 8, 30):
        mujoco.mj_forward(model, data)
        if tick == 0:
            assert data.ten_wrapnum.tolist() == [9, 4, 4, 4, 2], data.ten_wrapnum
            assert data.sensor("sphere_limit_force").data[0] > 0.
        checkpoints.append({
            **capture(data), "tick": tick, "qacc": data.qacc.tolist(),
            "sensors": data.sensordata.tolist(), "forces": data.actuator_force.tolist(),
            "paths": [
                [[int(code), *position] for code, position in zip(
                    data.wrap_obj.reshape(-1)[offset:offset + count],
                    data.wrap_xpos.reshape(-1, 3)[offset:offset + count], strict=True,
                )]
                for offset, count in zip(data.ten_wrapadr, data.ten_wrapnum, strict=True)
            ],
        })
    mujoco.mj_step(model, data)
(spatial / "reference.json").write_text(json.dumps({"initial": initial, "checkpoints": checkpoints}))

terrain = root / "terrain"
(terrain / "assets").mkdir(parents=True)
# Encode a tiny RGB PNG with deliberately different channels to match MuJoCo's conversion.
def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

image_rows = [[80, 120, 160, 200], [40, 80, 120, 160], [0, 40, 80, 120]]
image_data = b"".join(b"\0" + bytes(value for red in row for value in [red, 255 - red, 13])
                      for row in image_rows)
(terrain / "assets/slope.png").write_bytes(
    b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 3, 8, 2, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(image_data)) + chunk(b"IEND", b"")
)
(terrain / "assets/slope.bin").write_bytes(
    struct.pack("<ii12f", 3, 4, 0, 0, 0, 0, 0, 0, .3, .8, .1, .2, .6, 1.)
)
entry = terrain / "model.xml"
entry.write_text("""<mujoco model="uneven terrain">
  <option timestep=".002" integrator="implicitfast"/>
  <asset>
    <hfield name="inline" size=".9 .65 .12 .08" nrow="3" ncol="4" elevation="3 4 5 6 2 3 4 5 1 2 3 4"/>
    <hfield name="png" size=".9 .65 .12 .08" file="assets/slope.png"/>
    <hfield name="binary" size=".9 .65 .12 .08" file="assets/slope.bin"/>
    <hfield name="blank" size=".4 .25 .2 .12" nrow="2" ncol="2"/>
  </asset>
  <worldbody>
    <geom name="left" type="hfield" hfield="inline" pos="-2.3 0 0" condim="1" rgba=".07 .64 .15 1"/>
    <geom name="center" type="hfield" hfield="png" condim="1" rgba=".07 .64 .15 1"/>
    <geom name="right" type="hfield" hfield="binary" pos="2.3 0 0" condim="1" rgba=".07 .64 .15 1"/>
    <body name="inline_ball" pos="-2.85 -.48 .083">
      <joint type="slide" axis="0 0 1"/><geom size=".075" mass="1.1" condim="1"/>
    </body>
    <body name="png_ball" pos="-.55 -.48 .083">
      <joint type="slide" axis="0 0 1"/><geom size=".075" mass="1.1" condim="1"/>
    </body>
    <body name="binary_box" pos="1.75 -.48 .050">
      <joint type="slide" axis="0 0 1"/><geom type="box" size=".045 .045 .056" mass=".95" condim="1"/>
    </body>
    <body name="moving_blank" pos="0 1.4 .8">
      <joint type="hinge" axis="0 1 0"/>
      <geom type="hfield" hfield="blank" euler="0 0 10" contype="0" conaffinity="0" mass=".5"/>
    </body>
  </worldbody>
</mujoco>""")
model = mujoco.MjModel.from_xml_path(str(entry))
mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(terrain / "upstream.mjb"), None)
data = mujoco.MjData(model)
data.qvel[:] = [-.08, -.08, -.06, .15]
data.qfrc_applied[3] = .012
velocity = data.qvel.tolist()
checkpoints = []
for tick in range(41):
    if tick in (0, 1, 8, 40):
        mujoco.mj_forward(model, data)
        if tick == 0:
            assert {int(pair[0]) for pair in data.contact.geom} == {0, 1, 2}, data.contact.geom
        checkpoints.append({**capture(data), "tick": tick, "qacc": data.qacc.tolist()})
    mujoco.mj_step(model, data)
(terrain / "reference.json").write_text(json.dumps({
    "checkpoints": checkpoints, "velocity": velocity, "geomsizes": model.geom_size.ravel().tolist(),
    "applied": data.qfrc_applied.tolist(),
    "heights": [model.hfield(i).data.ravel().tolist() for i in range(model.nhfield)],
}))

mesh_world = root / "mesh-assets"
(mesh_world / "assets").mkdir(parents=True)
(mesh_world / "assets/pointcloud.data").write_bytes(struct.pack("<4i12f", 4, 0, 0, 0, *tetra))
(mesh_world / "assets/solid.stl").write_bytes(
    bytes(80) + struct.pack("<I", len(tetra_faces) // 3)
    + b"".join(
        struct.pack("<12fH", 0, 0, 0, *[tetra[3 * v + a] for v in tetra_faces[i:i + 3] for a in range(3)], 0)
        for i in range(0, len(tetra_faces), 3)
    )
)
entry = mesh_world / "model.xml"
entry.write_text(f"""<mujoco model="mesh assets">
  <asset>
    <mesh name="inline" vertex="{' '.join(map(str, tetra))}" face="{' '.join(map(str, tetra_faces))}"
          normal="{' '.join(map(str, tetra_normals))}" texcoord="{' '.join(map(str, tetra_uv))}"
          refpos=".02 .03 .04" refquat=".8 .2 .1 .3" scale="1 2 3"/>
    <mesh name="hull" vertex="{' '.join(map(str, tetra))}" texcoord="{' '.join(map(str, tetra_uv))}"
          smoothnormal="true" scale=".5 -1 1"/>
    <mesh name="msh" file="assets/pointcloud.data" content_type="model/vnd.mujoco.msh"/>
    <mesh name="stl" file="assets/solid.stl" smoothnormal="true"/>
  </asset>
  <worldbody>
    <body pos="0 0 .12">
      <joint axis="0 1 0"/>
      <geom type="mesh" name="inline" mesh="inline" rgba=".8 .15 .25 1" contype="0" conaffinity="0"/>
    </body>
    <body pos=".4 0 .12">
      <joint type="slide" axis="0 0 1"/>
      <geom type="mesh" name="hull" mesh="hull" rgba=".14 .65 .13 1" contype="0" conaffinity="0"/>
    </body>
    <body pos="-.4 0 .12">
      <joint type="slide" axis="0 0 1"/>
      <geom type="mesh" name="msh" mesh="msh" rgba=".15 .34 .84 1" contype="0" conaffinity="0"/>
    </body>
    <geom type="mesh" name="stl" mesh="stl" pos="0 .4 .12" rgba=".8 .5 .12 1"/>
  </worldbody>
</mujoco>""")
model = mujoco.MjModel.from_xml_path(str(entry))
mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(mesh_world / "upstream.mjb"), None)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
(mesh_world / "reference.json").write_text(json.dumps({
    "meshes": {name: mesh_geometry(model, name) for name in ("inline", "hull", "msh", "stl")},
    "qacc": data.qacc.tolist(),
}))

texture_world = root / "textures"
(texture_world / "assets").mkdir(parents=True)
colors = [
    [(20, 45, 245, 255), (20, 45, 245, 255), (240, 20, 225, 255), (240, 20, 225, 255)],
    [(20, 45, 245, 255), (20, 45, 245, 255), (240, 20, 225, 255), (240, 20, 225, 255)],
    [(240, 20, 225, 255), (240, 20, 225, 255), (20, 45, 245, 255), (20, 45, 245, 255)],
    [(240, 20, 225, 255), (240, 20, 225, 255), (20, 45, 245, 255), (20, 45, 245, 255)],
]
pixels = b"".join(b"\0" + bytes(c for pixel in row for c in pixel) for row in colors)
(texture_world / "assets/mesh.png").write_bytes(
    b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 6, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
)
entry = texture_world / "model.xml"
entry.write_text("""<mujoco model="textured assets">
  <compiler texturedir="assets"/>
  <asset>
    <material name="ground" texture="checker" texrepeat="2 2"/>
    <texture name="checker" type="2d" builtin="checker" width="4" height="4"
             rgb1="1 .05 .08" rgb2=".05 1 .08"/>
    <texture name="image" type="2d" file="mesh.png" hflip="true" nchannel="4"/>
    <texture name="cube" type="cube" builtin="gradient" width="4" rgb1=".2 .3 .4" rgb2=".5 .6 .7"/>
    <texture type="skybox" builtin="flat" width="4" rgb1=".05 .62 .67" rgb2=".05 .62 .67"/>
    <texture name="grid" type="cube" file="mesh.png" gridsize="2 2" gridlayout="RLBF"/>
    <texture name="faces" type="cube" fileleft="mesh.png" fileup="mesh.png" vflip="true"/>
    <material name="panel" rgba="1 1 1 1" emission=".03"><layer role="rgba" texture="image"/></material>
    <material name="solid" texture="cube" texuniform="true"/>
    <mesh name="panel" vertex="-.32 -.24 0 .32 -.24 0 0 .32 0 0 0 -.065"
          texcoord="0 1 1 1 .5 0 .5 .5"/>
  </asset>
  <worldbody>
    <light directional="true" ambient="1 1 1" diffuse="0 0 0"/>
    <geom name="floor" type="plane" size=".75 .75 .05" material="ground"/>
    <geom name="panel" type="mesh" mesh="panel" pos="0 0 .16" material="panel"
          contype="0" conaffinity="0"/>
    <site name="marker" type="box" pos=".58 .45 .1" size=".06 .08 .1" material="solid"/>
  </worldbody>
</mujoco>""")
model = mujoco.MjModel.from_xml_path(str(entry))
mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(texture_world / "upstream.mjb"), None)
(texture_world / "reference.json").write_text(json.dumps({
    "textures": [
        {
            "name": model.texture(i).name, "kind": int(model.tex_type[i]),
            "color_space": int(model.tex_colorspace[i]), "width": int(model.tex_width[i]),
            "height": int(model.tex_height[i]), "channels": int(model.tex_nchannel[i]),
            "pixels": model.tex_data[int(model.tex_adr[i]):int(model.tex_adr[i] + model.tex_width[i] * model.tex_height[i] * model.tex_nchannel[i])].tolist(),
        } for i in range(model.ntex)
    ],
    "material_textures": model.mat_texid.tolist(),
    "repeats": model.mat_texrepeat.tolist(),
    "uniform": model.mat_texuniform.tolist(),
    "geom_material": model.geom_matid.tolist(),
    "site_material": model.site_matid.tolist(),
}))

urdf_inertia = root / "urdf-inertia"
urdf_inertia.mkdir()
inertia_models = {
    "bounded": """<robot name="bounded URDF inertia">
      <mujoco>
        <compiler inertiafromgeom="true" boundmass=".4" boundinertia=".002" settotalmass="3"/>
        <option gravity=".2 -.1 -3"/>
      </mujoco>
      <link name="world"/>
      <link name="carrier">
        <inertial><mass value="8"/><inertia ixx=".5" iyy=".6" izz=".7" ixy="0" ixz="0" iyz="0"/></inertial>
        <collision name="housing"><origin xyz=".11 .03 .01" rpy=".3 .4 .1"/><geometry><box size=".1 .15 .2"/></geometry></collision>
      </link>
      <link name="marker">
        <collision name="marker"><geometry><sphere radius=".02"/></geometry></collision>
      </link>
      <link name="dummy">
        <inertial><origin xyz="0 .04 .03"/><mass value="0"/>
            <inertia ixx="0" iyy="0" izz="0" ixy="0" ixz="0" iyz="0"/></inertial>
      </link>
      <joint name="rotate" type="revolute"><parent link="world"/><child link="carrier"/><axis xyz="0 1 0"/></joint>
      <joint name="weld" type="fixed"><parent link="carrier"/><child link="marker"/><origin xyz=".25 .06 .02"/></joint>
      <joint name="slide" type="prismatic"><parent link="carrier"/><child link="dummy"/><origin xyz=".08 .06 .1"/></joint>
    </robot>""",
    "welded": """<robot name="massless URDF link">
      <mujoco><compiler inertiafromgeom="false" fusestatic="false"/><option gravity="0 0 -4"/></mujoco>
      <link name="world"/>
      <link name="shaft"/>
      <link name="support"/>
      <link name="payload">
        <inertial><origin xyz=".02 .03 .04" rpy=".15 .1 .2"/><mass value="2.1"/>
            <inertia ixx=".09" iyy=".11" izz=".13" ixy=".013" ixz=".012" iyz=".006"/></inertial>
        <collision name="load"><geometry><box size=".1 .3 .2"/></geometry></collision>
      </link>
      <joint name="hinge" type="revolute"><parent link="world"/><child link="shaft"/>
          <origin xyz=".1 0 .8" rpy=".1 .25 .3"/><axis xyz="0 1 0"/></joint>
      <joint name="weld-one" type="fixed"><parent link="shaft"/><child link="support"/>
          <origin xyz=".15 .1 .04"/></joint>
      <joint name="weld-two" type="fixed"><parent link="support"/><child link="payload"/>
          <origin xyz=".21 .07 .02" rpy=".2 0 -.1"/></joint>
    </robot>""",
    "balanced": """<robot name="balanced URDF inertia">
      <mujoco><compiler boundmass=".5" boundinertia="3" balanceinertia="true"/><option gravity="0 0 -4"/></mujoco>
      <link name="world"/>
      <link name="link">
        <inertial><origin xyz=".2 .05 .07"/><mass value=".1"/>
            <inertia ixx="0" iyy="1" izz="20" ixy="0" ixz="0" iyz="0"/></inertial>
        <collision name="load"><geometry><box size=".1 .3 .2"/></geometry></collision>
      </link>
      <joint name="hinge" type="revolute"><parent link="world"/><child link="link"/><axis xyz="0 1 0"/></joint>
    </robot>""",
}
for name, urdf_xml in inertia_models.items():
    source = urdf_inertia / f"{name}.urdf"
    source.write_text(urdf_xml)
    model = mujoco.MjModel.from_xml_path(str(source))
    mujoco.mj_saveModel(model, str(urdf_inertia / f"{name}.mjb"), None)
    data = mujoco.MjData(model)
    data.qpos[:] = [.13 + .1 * i for i in range(model.nq)]
    data.qvel[:] = [.25 - .15 * i for i in range(model.nv)]
    data.qfrc_applied[:] = [.03 + .07 * i for i in range(model.nv)]
    initial = {**capture(data), "applied": data.qfrc_applied.tolist()}
    checkpoints = []
    for tick in range(32):
        if tick in (0, 1, 8, 31):
            mujoco.mj_forward(model, data)
            checkpoints.append({**capture(data), "tick": tick, "qacc": data.qacc.tolist()})
        mujoco.mj_step(model, data)
    tensors = []
    for i in range(model.nbody):
        rotation = data.xmat[i].copy()
        mujoco.mju_quat2Mat(rotation, model.body_iquat[i])
        rotation = rotation.reshape(3, 3)
        tensors.append(((rotation * model.body_inertia[i]) @ rotation.T).ravel().tolist())
    (urdf_inertia / f"{name}.json").write_text(json.dumps({
        "names": [model.body(i).name for i in range(model.nbody)],
        "masses": model.body_mass.tolist(), "tensors": tensors, "centers": model.body_ipos.tolist(),
        "initial": initial, "checkpoints": checkpoints,
    }))

aligned = root / "free-alignment"
aligned.mkdir()
models = {
    "aligned.xml": """<mujoco model="free joint alignment">
      <compiler angle="radian" alignfree="true" fusestatic="true"/>
      <option gravity="0 0 -1.8"/>
      <size nkey="5"/>
      <worldbody>
        <body name="explicit" pos="-.6 0 .9" euler=".12 .18 -.25">
          <freejoint name="root" group="4"/>
          <inertial pos=".07 .013 .065" euler=".3 .5 .1" mass="1.4" diaginertia=".2 .21 .31"/>
          <geom name="shell" type="box" size=".09 .1 .14" pos="-.05 .075 .01" euler=".22 .15 .13"/>
          <site name="marker" pos=".1 -.05 .02" euler=".25 -.15 .2"/>
          <camera name="attached" pos=".9 -.6 .7" euler=".6 .38 .41"/>
          <light pos=".5 -.7 .7" dir="-.2 .5 -.5" directional="true"/>
        </body>
        <body name="fused" pos=".6 0 .9" euler=".15 -.05 .1">
          <joint name="inferred" type="free"/>
          <geom name="base" type="box" size=".1 .15 .2" mass="1.3" pos="-0.1 .01 .015" euler=".51 .17 .55"/>
          <body name="fixed extension" pos=".16 .08 .1" euler=".25 -.1 .1">
            <geom name="extension" type="ellipsoid" size=".1 .05 .06" mass=".8" pos=".06 -.04 .1" euler=".12 .11 .2"/>
          </body>
        </body>
        <body name="unmodified" pos=".6 1.5 .9">
          <freejoint name="opt_out" align="false"/>
          <geom name="unmodified geom" size=".1" pos=".14 .17 .1" mass="1"/>
        </body>
        <body name="parent" pos="-.6 1.5 .9">
          <freejoint name="nonleaf" align="true"/>
          <geom name="parent geom" size=".1" pos="-.14 -.15 .1" mass="1"/>
          <body name="retained" pos=".10 -.05 .2"><geom size=".04" mass=".3"/></body>
        </body>
      </worldbody>
      <sensor><framepos objtype="xbody" objname="retained"/></sensor>
      <keyframe>
        <key name="rest" time=".25"/>
        <key name="spin" time=".1"
             qpos="-.4 .1 .97 1 0 0 0 .42 .02 .91 1 0 0 0 .5 1.4 .9 1 0 0 0 -.5 1.4 .9 1 0 0 0"
             qvel=".1 -.15 .12 .41 .32 -.34 .16 .06 -.05 .52 .21 .15 .23 -.14 -.1 .3 .2 .2 .2 .1 .1 .26 -.3 .44"/>
        <key name="prefix" qpos="-.5 .114 .95" qvel=".05 -.17 .09 .58"/>
      </keyframe>
    </mujoco>""",
    "floating.urdf": """<robot name="aligned floating URDF">
      <mujoco><compiler alignfree="true"/><option gravity="0 0 -2"/><size nkey="2"/></mujoco>
      <link name="world"/>
      <link name="payload">
        <inertial><origin xyz=".031 -.06 .04" rpy=".21 .42 -.1"/><mass value="1.6"/>
          <inertia ixx=".11" iyy=".15" izz=".17" ixy=".018" ixz=".016" iyz="-.011"/></inertial>
        <collision name="shell"><origin xyz=".12 -.03 .02" rpy=".2 .3 .4"/><geometry><box size=".14 .23 .29"/></geometry></collision>
      </link>
      <joint name="float" type="floating">
        <parent link="world"/><child link="payload"/><origin xyz=".25 .55 .9" rpy=".21 .36 .05"/>
      </joint>
    </robot>""",
}
models["override.xml"] = models["aligned.xml"].replace('alignfree="true"', 'alignfree="false"').replace(
    '<freejoint name="root" group="4"/>', '<freejoint name="root" group="4" align="true"/>'
).replace('nkey="5"', 'nkey="1"')
for filename, xml in models.items():
    path = aligned / filename
    path.write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(path))
    mujoco.mj_saveModel(model, str(path.with_suffix(".mjb")), None)
    data = mujoco.MjData(model)
    default = model.qpos0.tolist()
    keys = []
    for id in range(model.nkey):
        mujoco.mj_resetDataKeyframe(model, data, id)
        keys.append({"name": model.key(id).name, **capture(data)})
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    frames = {
        "geom": [data.geom_xpos.ravel().tolist(), data.geom_xmat.ravel().tolist()],
        "site": [data.site_xpos.ravel().tolist(), data.site_xmat.ravel().tolist()],
        "camera": [data.cam_xpos.ravel().tolist(), data.cam_xmat.ravel().tolist()],
        "light": [data.light_xpos.ravel().tolist(), data.light_xdir.ravel().tolist()],
    }
    spin = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "spin")
    if spin >= 0:
        mujoco.mj_resetDataKeyframe(model, data, spin)
    else:
        data.qvel[:] = [.2, -.17, .2, .41, -.56, .24]
    mujoco.mj_forward(model, data)
    initial = capture(data)
    checkpoints = []
    for tick in range(61):
        if tick in (0, 1, 10, 30, 60):
            mujoco.mj_forward(model, data)
            checkpoints.append({**capture(data), "tick": tick, "qacc": data.qacc.tolist()})
        mujoco.mj_step(model, data)
    path.with_suffix(".json").write_text(json.dumps({
        "body_names": [model.body(i).name for i in range(model.nbody)],
        "model_name": model.names.split(b"\0", 1)[0].decode(),
        "joint_groups": model.jnt_group.tolist(),
        "default": default, "keys": keys, "frames": frames, "initial": initial, "checkpoints": checkpoints,
    }))

mesh_hulls = root / "mesh-hulls"
mesh_hulls.mkdir()
for name, limit, extra_vertices, contact in (
    ("limited", 4, ".01 .01 .02 .02 .01 .02 .03 .01 .02 .04 .01 .02", False),
    ("full", -1, ".01 .01 .02 .02 .01 .02 .03 .01 .02 .04 .01 .02", True),
    ("small", 4, "", True),
):
    # The octahedron's positive Y tip is absent from the limited collision graph
    # but is still present in its render mesh. The interior points reach the
    # native threshold for using the graph, without changing either surface.
    model = mujoco.MjModel.from_xml_string(f"""<mujoco model="{name} collision hull">
      <option gravity="0 0 0"/>
      <asset>
        <mesh name="octahedron" maxhullvert="{limit}"
          vertex="1 0 0 -1 0 0 0 1 0 0 -1 0 0 0 1 0 0 -1 {extra_vertices}"
          face="0 2 4 2 1 4 1 3 4 3 0 4 2 0 5 1 2 5 3 1 5 0 3 5"/>
      </asset>
      <worldbody>
        <geom name="octahedron" type="mesh" mesh="octahedron"/>
        <body pos="0 .94 0">
          <joint name="probe" type="slide" axis="0 1 0"/>
          <geom type="sphere" size=".15"/>
        </body>
      </worldbody>
      <sensor><jointvel name="probe velocity" joint="probe"/></sensor>
    </mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert bool(data.ncon) == contact, (name, data.ncon)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(mesh_hulls / f"{name}.mjb"), None)

gravity = root / "gravity"
gravity.mkdir()
gravity_sources = {
    "compensation.xml": """<mujoco model="gravity compensation">
      <compiler fusestatic="true" angle="radian"/>
      <option gravity="1 -2 -9"/>
      <worldbody>
        <body name="base" gravcomp=".75">
          <joint name="lift" type="slide" axis="0 0 1"
                 actuatorgravcomp="true" actuatorfrcrange="-3 3"/>
          <geom size=".05" mass="2" contype="0" conaffinity="0"/>
          <body name="same" pos="0 .1 0" gravcomp=".75">
            <geom size=".04" mass=".3" contype="0" conaffinity="0"/>
          </body>
          <body name="different" pos="0 -.1 0" gravcomp="-.25">
            <geom size=".04" mass=".6" contype="0" conaffinity="0"/>
          </body>
          <body name="arm" pos=".1 0 0" gravcomp=".4">
            <joint name="swing" axis="0 1 0" ref=".5"/>
            <geom size=".06" pos=".2 .02 .1" mass="1.1" contype="0" conaffinity="0"/>
          </body>
        </body>
        <body name="floating" pos="0 1 0" gravcomp="1">
          <freejoint/>
          <geom size=".03" pos=".04 0 .01" mass=".6" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
      <actuator><motor name="motor" joint="lift"/></actuator>
      <sensor>
        <jointvel name="lift velocity" joint="lift"/>
        <jointactuatorfrc name="lift force" joint="lift"/>
      </sensor>
    </mujoco>""",
    "unpowered.xml": """<mujoco model="unpowered gravity compensation">
      <worldbody>
        <body gravcomp="1">
          <joint type="slide" axis="0 0 1" actuatorgravcomp="true" actuatorfrcrange="2 3"/>
          <geom size=".1" mass="1"/>
        </body>
      </worldbody>
    </mujoco>""",
    "negative.xml": """<mujoco model="negative gravity compensation">
      <worldbody>
        <body gravcomp="-.25">
          <joint type="slide" axis="0 0 1"/>
          <geom size=".1" mass="1"/>
        </body>
      </worldbody>
    </mujoco>""",
    "disabled.urdf": """<robot name="disabled gravity">
      <mujoco><option gravity="1 -2 -9"><flag gravity="disable"/></option></mujoco>
      <link name="world"/>
      <link name="slider"><collision><geometry><sphere radius=".1"/></geometry></collision></link>
      <joint name="lift" type="prismatic">
        <parent link="world"/><child link="slider"/><axis xyz="0 0 1"/>
        <limit lower="-2" upper="2" effort="100" velocity="10"/>
      </joint>
    </robot>""",
}
for filename, xml in gravity_sources.items():
    source = gravity / filename
    source.write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(source))
    data = mujoco.MjData(model)
    checkpoints = []
    for tick in range(21):
        if tick in (0, 1, 20):
            mujoco.mj_forward(model, data)
            checkpoints.append({
                **capture(data), "tick": tick, "qacc": data.qacc.tolist(),
                "sensors": data.sensordata.tolist(),
            })
        mujoco.mj_step(model, data)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(source.with_suffix(".mjb")), None)
    source.with_suffix(".json").write_text(json.dumps({
        "bodies": [model.body(i).name for i in range(model.nbody)],
        "gravity": model.opt.gravity.tolist(),
        "disableflags": model.opt.disableflags,
        "body_gravcomp": model.body_gravcomp.tolist(),
        "ngravcomp": model.ngravcomp,
        "flg_gravcomp": model.flg_gravcomp,
        "jnt_actgravcomp": model.jnt_actgravcomp.tolist(),
        "checkpoints": checkpoints,
    }))

activation = root / "activation"
activation.mkdir()
for integrator in ("Euler", "RK4", "implicitfast"):
    filename = activation / f"{integrator}.xml"
    filename.write_text(f"""<mujoco model="actuator activation {integrator}">
      <option integrator="{integrator}" timestep=".004" gravity="0 0 0"/>
      <worldbody>
        <body name="slider"><joint name="slide" type="slide" axis="1 0 0" damping=".07"/>
          <geom size=".1" mass="1"/>
        </body>
      </worldbody>
      <tendon><fixed name="pull"><joint joint="slide" coef=".75"/></fixed></tendon>
      <actuator>
        <motor name="direct" joint="slide" gear=".2"/>
        <intvelocity name="integral" joint="slide" gear=".8" kp="1.8" kv=".09" actrange="-.12 .14"/>
        <general name="filtered" tendon="pull" gear=".5" dyntype="filter" dynprm=".029" actdim="-1"
          gaintype="affine" gainprm="1.4 .12 .2" biastype="affine" biasprm="-.07 -.2 -.03"
          actrange="-.28 .3" ctrlrange="-.7 .8" actearly="true"/>
        <position name="exact" joint="slide" gear="1.1" kp="2" kv=".3" timeconst=".052"/>
        <velocity name="velocity" joint="slide" kv=".6"/>
      </actuator>
      <sensor>
        <actuatorfrc name="integral force" actuator="integral"/>
        <actuatorfrc name="filtered force" actuator="filtered"/>
        <actuatorfrc name="exact force" actuator="exact"/>
      </sensor>
      <keyframe><key name="warm" time=".06" qpos=".09" qvel="-.2"
        act=".104 -.22 .15" ctrl="-.4 .54 1.1 -.35 .17"/></keyframe>
    </mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(filename))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    checkpoints = []
    for tick in range(42):
        if tick == 21:
            data.act[:] = [-.105, .275, -.152]
            data.ctrl[:] = [.15, -.7, -1, .6, -.21]
        if tick in (0, 1, 3, 20, 21, 22, 41):
            mujoco.mj_forward(model, data)
            checkpoints.append({
                **capture(data), "tick": tick, "act": data.act.tolist(),
                "qacc": data.qacc.tolist(), "sensors": data.sensordata.tolist(),
            })
        mujoco.mj_step(model, data)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(filename.with_suffix(".mjb")), None)
    filename.with_suffix(".json").write_text(json.dumps(checkpoints))

muscles = root / "muscles"
muscles.mkdir()
for name, integrator, limits in (
    ("explicit", "implicitfast", 'lengthrange="-.22 .42"'),
    ("limited", "RK4", ""),
    ("automatic", "Euler", ""),
):
    filename = muscles / f"{name}.xml"
    range_option = '<lengthrange uselimit="true"/>' if name == "limited" else ""
    filename.write_text(f"""<mujoco model="muscles {name}">
      <compiler angle="radian">{range_option}</compiler>
      <option integrator="{integrator}" timestep=".004" gravity="0 0 0"/>
      <worldbody>
        <body><joint name="slide" type="slide" axis="1 0 0" range="-.22 .42" damping=".07"/>
          <geom size=".06" mass="1.3"/>
        </body>
      </worldbody>
      <tendon><fixed name="tendon" range="-.27 .46">
        <joint joint="slide" coef="1.1"/>
      </fixed></tendon>
      <actuator>
        <muscle name="scaled" joint="slide" gear="1.13" {limits} scale="1.7"
                timeconst=".024 .063" tausmooth=".15" range=".81 1.21"/>
        <general name="fixed" tendon="tendon" gear="-.85" lengthrange="-.38 .25"
          dyntype="muscle" dynprm=".03 .08 .1" gaintype="muscle"
          gainprm=".85 1.2 2 110 .54 1.54 1.1 1.3 1.25"
          biastype="muscle" biasprm=".78 1.29 1.3 110 .44 1.61 1.2 1.35 1.4"
          actearly="true" actrange="0 1"/>
      </actuator>
      <sensor>
        <actuatorfrc name="scaled force" actuator="scaled"/>
        <actuatorfrc name="fixed force" actuator="fixed"/>
      </sensor>
      <keyframe><key name="warm" qpos=".12" qvel=".4" act=".3 .9" ctrl=".33 1.15"/></keyframe>
    </mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(filename))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    checkpoints = []
    for tick in range(31):
        if tick == 15:
            data.ctrl[:] = [.05, -.15]
        if tick in (0, 1, 15, 16, 30):
            mujoco.mj_forward(model, data)
            checkpoints.append({
                **capture(data), "tick": tick, "act": data.act.tolist(),
                "qacc": data.qacc.tolist(), "sensors": data.sensordata.tolist(),
            })
        mujoco.mj_step(model, data)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(filename.with_suffix(".mjb")), None)
    filename.with_suffix(".json").write_text(json.dumps({
        "ranges": model.actuator_lengthrange.tolist(),
        "acceleration": model.actuator_acc0.tolist(),
        "checkpoints": checkpoints,
    }))

pid = root / "pid"
pid.mkdir()
actuator_validation_cases = [
    (f"{integrator}{suffix}", integrator, scale)
    for integrator in ("Euler", "RK4", "implicitfast")
    for suffix, scale in (("", "1"), ("-scaled", "1.7"))
] + [("anisotropic", "implicitfast", "1.65 .8 1.15")]
for case, integrator, scale in actuator_validation_cases:
    filename = pid / f"{case}.xml"
    scaling = "geometry" if case == "anisotropic" else "similar"
    filename.write_text(f"""<mujoco model="PID {case}">
      <option integrator="{integrator}" timestep=".004" gravity="0 0 0"/>
      <worldbody>
        <frame scale="{scale}" scaling="{scaling}">
          <body><joint name="slide" type="slide" axis="1 0 0" range="-.8 .9" damping=".05"/>
            <geom type="ellipsoid" size=".06 .05 .07" mass="1.6"/>
          </body>
        </frame>
      </worldbody>
      <tendon><fixed name="pull"><joint joint="slide" coef=".8"/></fixed></tendon>
      <actuator>
        <pid name="servo" joint="slide" gear="1.1" input="pos vel ff" kp="4" kv=".4" ki="1.2"
          imax=".015" slewmax="1.8" posrange="-.35 .33" velrange="-.4 .36" ffrange="-.15 .21"/>
        <pid name="velocity" tendon="pull" gear=".7" input="vel ff" kp=".2" dampratio=".3"
          velrange="-.31 .28" ffrange="-.2 .18"/>
        <general name="early" joint="slide" gear=".9" input="pos ff" dyntype="pid" dynprm=".04 0"
          gaintype="pid" gainprm=".9" biastype="affine" biasprm=".02 -1.7 -.32"
          actearly="true" actrange="-.08 .08"/>
        <pid name="inherit" joint="slide" input="pos" gear=".5" kp=".3" inheritrange=".2"/>
        <motor name="motor" joint="slide" gear=".31"/>
      </actuator>
      <sensor>
        <actuatorfrc name="servo force" actuator="servo"/>
        <actuatorfrc name="velocity force" actuator="velocity"/>
        <actuatorfrc name="early force" actuator="early"/>
        <actuatorfrc name="inherit force" actuator="inherit"/>
        <actuatorfrc name="motor force" actuator="motor"/>
      </sensor>
      <keyframe><key name="warm" qpos=".06" qvel="-.09" act="-.11 -.014 .03"
        ctrl=".5 -.6 .5 .4 -.3 .5 -.13 .8 .23"/></keyframe>
    </mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(filename))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    checkpoints = []
    for tick in range(36):
        if tick == 20:
            data.ctrl[:] = [-.48, .5, -.4, -.45, .24, -.35, .03, -.8, -.45]
        if tick in (0, 1, 3, 19, 20, 21, 35):
            mujoco.mj_forward(model, data)
            checkpoints.append({
                **capture(data), "tick": tick, "act": data.act.tolist(),
                "qacc": data.qacc.tolist(), "sensors": data.sensordata.tolist(),
            })
        mujoco.mj_step(model, data)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(filename.with_suffix(".mjb")), None)
    filename.with_suffix(".json").write_text(json.dumps(checkpoints))

dcmotor = root / "dcmotor"
dcmotor.mkdir()
for case, integrator, scale in actuator_validation_cases:
    filename = dcmotor / f"{case}.xml"
    one_input = (
        '<dcmotor name="direct" joint="slide" input="vel" resistance="2" motorconst=".41" '
        'controller="0 0 .29" ctrlrange="-.24 .38"/>'
        if case == "anisotropic" else '<motor name="direct" joint="slide" gear=".24"/>'
    )
    filename.write_text(f"""<mujoco model="DC motor {case}">
      <option integrator="{integrator}" timestep=".003" gravity="0 0 0"/>
      <worldbody>
        <frame scale="{scale}" scaling="geometry">
          <body><joint name="slide" type="slide" axis="1 0 0" damping=".05"/>
            <geom type="ellipsoid" size=".06 .05 .07" mass="1.6"/>
          </body>
        </frame>
      </worldbody>
      <tendon><fixed name="pull" actuatorfrcrange="-.27 .26">
        <joint joint="slide" coef=".8"/>
      </fixed></tendon>
      <actuator>
        <dcmotor name="closed loop" joint="slide" input="pos vel ff voltage" gear="1.2"
          resistance="2" motorconst="1 .64" damping=".11 .07 .04" armature=".14"
          controller="2 .8 .3 1.4 .12 1.1" thermal="1.1 0 2.2 .015 20 24"
          inductance=".04" lugre="3 .16 .21 .32 .23" cogging=".04 23 .4"
          saturation=".17 .5 11" ctrlrange="-.7 .8"/>
        <dcmotor name="passive" joint="slide" input="none" gear="-.7" resistance="2.2"
          motorconst=".5" cogging=".013 12 .2" damping=".06"/>
        <dcmotor name="terminal" tendon="pull" gear="1.3" nominal="5 .6 8"
          ctrlrange="-2 2" cogging=".03 11 -.3" armature=".16"
          damping=".07 .03 .02" thermal=".7 1.4 0 .012 21 22"/>
        <dcmotor name="raw" joint="slide" resistance="3" motorconst=".44" gear="-.9"/>
        {one_input}
      </actuator>
      <sensor>
        <actuatorfrc name="closed loop torque" actuator="closed loop"/>
        <actuatorfrc name="passive torque" actuator="passive"/>
        <actuatorfrc name="terminal torque" actuator="terminal"/>
        <actuatorfrc name="raw torque" actuator="raw"/>
        <actuatorfrc name="direct torque" actuator="direct"/>
      </sensor>
      <keyframe><key name="warm" qpos=".06" qvel="-.19" act="-.08 .115 .65 .09 .214 .12"
        ctrl=".6 .3 .45 .3 1.4 -.7 .23"/></keyframe>
    </mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(filename))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    checkpoints = []
    for tick in range(34):
        if tick == 17:
            data.ctrl[:] = [-.45, .2, -.23, -.2, -1.8, .5, -.1]
        if tick in (0, 1, 3, 16, 17, 18, 33):
            mujoco.mj_forward(model, data)
            checkpoints.append({
                **capture(data), "tick": tick, "act": data.act.tolist(),
                "qacc": data.qacc.tolist(), "sensors": data.sensordata.tolist(),
            })
        mujoco.mj_step(model, data)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(filename.with_suffix(".mjb")), None)
    filename.with_suffix(".json").write_text(json.dumps(checkpoints))

joint_actuators = root / "joint-actuators"
joint_actuators.mkdir()
for integrator in ("Euler", "RK4", "implicitfast"):
    path = joint_actuators / f"{integrator}.xml"
    path.write_text(f"""<mujoco model="joint actuators {integrator}">
      <compiler angle="radian" alignfree="false"/>
      <option integrator="{integrator}" timestep=".003" gravity=".12 -.08 .035"/>
      <worldbody>
        <body name="ball" pos=".4 0 .2" euler=".12 .15 -.3">
          <joint name="ball" type="ball" damping=".01"/>
          <geom type="ellipsoid" size=".16 .19 .25" mass="3" contype="0" conaffinity="0"/>
        </body>
        <body name="floating" pos="-.4 0 .3">
          <freejoint name="free"/>
          <geom type="ellipsoid" size=".12 .17 .2" pos=".022 -.014 .02" mass="2.1"
            contype="0" conaffinity="0"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="local ball" joint="ball" gear=".45 -.2 .33"/>
        <motor name="parent ball" jointinparent="ball" gear=".2 .36 -.25" damping=".07 .01 .02" armature=".015"/>
        <position name="wrapped position" jointinparent="ball" gear=".62 .25 -.3"
          kp=".72" kv=".065" timeconst=".045"/>
        <pid name="wrapped PID" joint="ball" gear=".25 .3 -.61" input="pos vel"
          kp=".44" kv=".084" ki=".029" imax=".16" slewmax="1.6"/>
        <motor name="local free" joint="free" gear=".14 -.11 .06 .3 -.6 .23"/>
        <dcmotor name="parent free" jointinparent="free" gear="-.2 .17 .31 .33 -.58 .26"
          resistance="2.1" motorconst=".32" armature=".01" damping=".042 .013"/>
      </actuator>
      <sensor>
        <actuatorpos name="ball length" actuator="parent ball"/>
        <actuatorpos name="free length" actuator="local free"/>
        <actuatorvel name="local ball rate" actuator="local ball"/>
        <actuatorvel name="parent ball rate" actuator="parent ball"/>
        <actuatorvel name="local free rate" actuator="local free"/>
        <actuatorvel name="parent free rate" actuator="parent free"/>
        <actuatorfrc name="wrapped force" actuator="wrapped position"/>
        <actuatorfrc name="PID force" actuator="wrapped PID"/>
        <actuatorfrc name="free joint motor force" actuator="parent free"/>
      </sensor>
      <keyframe><key name="warm"
        qpos=".024 .32 .28 -.904 -.44 .032 .31 .78 -.21 .4 .32"
        qvel=".15 -.21 .37 .43 -.31 .18 -.15 .36 -.48"
        ctrl=".28 -.25 -2.91 -3.58 .23 -.17 .61" act="-2.84 -3.65 .08"/></keyframe>
    </mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    checkpoints = []
    for tick in range(33):
        if tick == 16:
            data.ctrl[:] = [-.15, .21, 3.31, 4.52, -.18, .28, -.77]
        if tick in (0, 1, 3, 15, 16, 17, 32):
            mujoco.mj_forward(model, data)
            checkpoints.append({
                **capture(data), "tick": tick, "act": data.act.tolist(),
                "qacc": data.qacc.tolist(), "sensors": data.sensordata.tolist(),
            })
        mujoco.mj_step(model, data)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(path.with_suffix(".mjb")), None)
    path.with_suffix(".json").write_text(json.dumps(checkpoints))

site_actuators = root / "site-actuators"
site_actuators.mkdir()
for integrator in ("Euler", "RK4", "implicitfast"):
    path = site_actuators / f"{integrator}.xml"
    path.write_text(f"""<mujoco model="site actuators {integrator}">
      <compiler angle="radian"/>
      <option integrator="{integrator}" timestep=".003" gravity=".12 -.08 .035"/>
      <worldbody>
        <body name="bridge" pos=".4 0 .2">
          <joint name="bridge" axis=".2 -.1 1" damping=".05"/>
          <geom type="ellipsoid" size=".17 .22 .19" mass="2.2" contype="0" conaffinity="0"/>
          <body name="crank" pos=".31 .08 .11">
            <joint name="turn" axis=".35 .78 -.11" damping=".045"/>
            <geom size=".13" mass="1.2" contype="0" conaffinity="0"/>
            <site name="tip" pos=".13 .075 .02" euler=".15 .33 -.28"/>
            <site name="same" pos="0 -.09 -.03" euler="-.24 .51 .17"/>
          </body>
          <body name="slider" pos=".05 -.04 -.1">
            <joint name="stroke" type="slide" axis=".2 -.3 1" damping=".035"/>
            <geom size=".12" mass=".87" contype="0" conaffinity="0"/>
            <site name="ref" pos=".05 .025 .07" euler="-.3 .18 .11"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="wrench" site="tip" gear=".22 -.18 .11 .21 .14 -.13"/>
        <pid name="relative" site="tip" refsite="ref" gear="-.27 .31 .14 .23 -.15 .32"
          input="pos vel" kp=".83" kv=".12" ki=".05" slewmax="1.4" imax=".15"/>
        <position name="rotate" site="tip" refsite="ref" gear="0 0 0 .22 .11 -.43"
          kp=".66" kv=".068" timeconst=".036"/>
        <motor name="rod" cranksite="tip" slidersite="ref" cranklength=".8" gear=".56"/>
        <motor name="unreachable" cranksite="tip" slidersite="ref" cranklength=".01" gear="-.26"/>
        <motor name="same body" site="tip" refsite="same" gear=".31 .2 -.19 -.15 .22 .1"/>
      </actuator>
      <sensor>
        <actuatorpos name="wrench length" actuator="wrench"/>
        <actuatorvel name="wrench rate" actuator="wrench"/>
        <actuatorpos name="relative length" actuator="relative"/>
        <actuatorvel name="relative rate" actuator="relative"/>
        <actuatorpos name="rotate length" actuator="rotate"/>
        <actuatorvel name="rotate rate" actuator="rotate"/>
        <actuatorpos name="rod length" actuator="rod"/>
        <actuatorvel name="rod rate" actuator="rod"/>
        <actuatorpos name="unreachable length" actuator="unreachable"/>
        <actuatorvel name="unreachable rate" actuator="unreachable"/>
        <actuatorpos name="same length" actuator="same body"/>
        <actuatorvel name="same rate" actuator="same body"/>
        <actuatorfrc name="relative force" actuator="relative"/>
        <actuatorfrc name="rotate force" actuator="rotate"/>
      </sensor>
      <keyframe><key name="warm" qpos=".22 -.48 .061" qvel=".27 -.18 .12"
        act=".12 .08 -2.94" ctrl=".51 .31 -.15 -2.81 .24 -.18 .3"/></keyframe>
    </mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    checkpoints = []
    for tick in range(30):
        if tick == 14:
            data.ctrl[:] = [-.27, -.18, .3, 2.97, -.15, .34, -.22]
        if tick in (0, 1, 4, 13, 14, 15, 29):
            mujoco.mj_forward(model, data)
            checkpoints.append({
                **capture(data), "tick": tick, "act": data.act.tolist(),
                "qacc": data.qacc.tolist(), "sensors": data.sensordata.tolist(),
            })
        mujoco.mj_step(model, data)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(path.with_suffix(".mjb")), None)
    path.with_suffix(".json").write_text(json.dumps(checkpoints))

mesh_inertia = root / "mesh-inertia"
(mesh_inertia / "assets").mkdir(parents=True)
outline = [(0, 0), (4, 0), (4, .7), (1, .7), (1, 3), (0, 3)]
vertices = [(.08 * x - .02, .08 * y + .03, z) for z in (-.015, .09) for x, y in outline]
vertices.append((.011, .055, .032))  # An unused vertex must not move the face centroid.
cap = [(0, 1, 2), (0, 2, 3), (0, 3, 5), (3, 4, 5)]
faces = [(a, c, b) for a, b, c in cap] + [(a + 6, b + 6, c + 6) for a, b, c in cap]
for i in range(6):
    j = (i + 1) % 6
    faces.extend([(i, j, j + 6), (i, j + 6, i + 6)])
(mesh_inertia / "assets/concave.obj").write_text(
    "".join(f"v {x} {y} {z}\n" for x, y, z in vertices)
    + "".join(f"f {a+1} {b+1} {c+1}\n" for a, b, c in faces)
)
modes = ("legacy", "exact", "convex", "shell")
compounds = "".join(
    f"""<body name="{mode}" pos="{i*.6} 0 .9" euler=".13 .22 .1">
        <freejoint name="{mode}"/>
        <geom name="{mode}" type="mesh" mesh="{mode}" pos=".13 .1 -.05" euler=".2 .14 .24"
              {"mass='.7'" if mode == "shell" else f"density='{10 + i}'"}/>
      </body>"""
    for i, mode in enumerate(modes)
)
mode_assets = "".join(
    f'<mesh name="{mode}" file="assets/concave.obj" scale="1 .95 .83" inertia="{mode}"/>'
    for mode in modes
)
sources = {
    "model.xml": f"""<mujoco model="mesh inertia modes"><compiler alignfree="true" angle="radian"/>
      <option gravity="0 0 -1.2"/>
      <asset>{mode_assets}<mesh name="panel" inertia="shell" vertex="0 0 0 .2 0 0 .25 .22 0 0 .16 0"
        face="0 1 2 0 2 3"/></asset>
      <worldbody>{compounds}
        <geom name="equivalent inertia fit" type="box" mesh="legacy" fitscale=".85" pos="-1 .2 .85"
              euler=".11 .23 .17" contype="0" conaffinity="0"/>
        <site name="mesh site" type="mesh" mesh="convex" pos="0 .55 .9" euler=".22 .21 .2"/>
        <body name="panel" pos="1.8 .7 .9"><joint axis="1 0 0"/>
          <geom name="panel" type="mesh" mesh="panel" mass=".3" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>""",
    "fits.xml": """<mujoco model="fitted mesh primitives"><compiler fitaabb="true" angle="radian"/>
      <asset><mesh name="model" file="assets/concave.obj" inertia="convex"/></asset>
      <worldbody>
        <body pos="0 0 .9"><joint axis="1 0 0"/>
          <geom name="fitted box" type="box" mesh="model" fitscale=".8" pos=".1 .1 .2"/>
        </body>
        <geom name="fitted sphere" type="sphere" mesh="model" fitscale=".75" pos="1 0 .9"/>
        <geom name="fitted cylinder" type="cylinder" mesh="model" fitscale="1.2" pos="-1 0 .9"/>
        <geom name="fitted ellipsoid" type="ellipsoid" mesh="model" fitscale=".9" pos="0 1 .9"/>
      </worldbody>
    </mujoco>""",
    "concave.urdf": """<robot name="concave URDF inertia">
      <mujoco><compiler alignfree="true" strippath="false"/><option gravity="0 0 -2"/></mujoco>
      <link name="world"/>
      <link name="body"><collision name="shell"><origin xyz=".1 .12 .15" rpy=".21 .22 -.13"/>
          <geometry><mesh filename="assets/concave.obj" scale="-1 .95 .83"/></geometry>
      </collision></link>
      <joint name="float" type="floating"><parent link="world"/><child link="body"/><origin xyz=".1 -.12 .9"/></joint>
    </robot>""",
}
for filename, xml in sources.items():
    path = mesh_inertia / filename
    path.write_text(xml)
    model = mujoco.MjModel.from_xml_path(str(path))
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(path.with_suffix(".mjb")), None)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geometry = {
        "size": model.geom_size.ravel().tolist(), "local_pos": model.geom_pos.ravel().tolist(),
        "offset": model.mesh_pos.ravel().tolist(), "scale": model.mesh_scale.ravel().tolist(),
        "aabb": model.geom_aabb.ravel().tolist(), "rbound": model.geom_rbound.tolist(),
        "positions": data.geom_xpos.ravel().tolist(), "matrices": data.geom_xmat.ravel().tolist(),
        "site_size": model.site_size.ravel().tolist(), "site_pos": data.site_xpos.ravel().tolist(),
        "site_mat": data.site_xmat.ravel().tolist(), "site_dataid": model.site_dataid.tolist(),
    }
    data.qvel[:] = [.11 + .013 * i for i in range(model.nv)]
    initial = data.qvel.tolist()
    checkpoints = []
    for tick in range(31):
        if tick in (0, 1, 10, 30):
            mujoco.mj_forward(model, data)
            checkpoints.append({**capture(data), "tick": tick, "qacc": data.qacc.tolist()})
        mujoco.mj_step(model, data)
    path.with_suffix(".json").write_text(json.dumps({
        "geometry": geometry, "mass": model.body_mass.tolist(), "inertia": model.body_inertia.ravel().tolist(),
        "initial": initial, "checkpoints": checkpoints,
        "meshes": {
            model.geom(i).name: mesh_geometry(model, model.geom(i).name)
            for i in range(model.ngeom) if model.geom_dataid[i] >= 0
        },
    }))

orientation_actuators = root / "orientation-actuators"
orientation_actuators.mkdir()
for integrator in ("Euler", "RK4", "implicitfast"):
    path = orientation_actuators / f"{integrator}.xml"
    # Exercise site damping in implicitfast away from the force-limit boundary.
    force_limit = ".4" if integrator != "implicitfast" else "4"
    path.write_text(f"""<mujoco model="orientation actuators {integrator}">
      <compiler angle="radian"/>
      <option integrator="{integrator}" timestep=".004" gravity="0 0 0"/>
      <worldbody>
        <body name="base">
          <joint name="base" damping=".12"/>
          <geom size=".16" mass="1.4" contype="0" conaffinity="0"/>
          <body name="left" pos=".3 .1 .03">
            <joint name="ball" type="ball" damping=".02"/>
            <geom type="ellipsoid" size=".12 .17 .19" mass="1.6" contype="0" conaffinity="0"/>
            <site name="tip" pos=".05 .06 -.04" euler=".26 -.13 .51"/>
          </body>
          <body name="right" pos="-.35 .04 -.02">
            <joint name="hinge" axis=".31 -.15 .91" damping=".06"/>
            <geom type="ellipsoid" size=".11 .16 .18" mass="1.1" contype="0" conaffinity="0"/>
            <site name="reference" pos=".02 -.04 .03" euler="-.43 .18 .29"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <orientation name="ball setpoint" joint="ball" kp=".9" dampratio=".28" ctrlrange="-.5 .5"/>
        <orientation name="site setpoint" site="tip" refsite="reference" input="quat"
          kp="1.2" kv=".14" ctrlrange="-1 1" forcerange="0 {force_limit}"/>
        <general name="integrator" joint="ball" input="expmap" dyntype="integrator" actdim="3"
          actearly="true" actrange="-3.4 3.4" gaintype="so3" biastype="so3"
          gainprm=".37" biasprm=".024 -.37 -.056" gear=".3 .1 -.2" lengthrange="-3.2 3.2"/>
        <motor name="scalar" joint="hinge" gear=".81"/>
      </actuator>
      <sensor>
        <actuatorpos name="ball length" actuator="ball setpoint"/>
        <actuatorvel name="ball velocity" actuator="ball setpoint"/>
        <actuatorfrc name="ball force" actuator="ball setpoint"/>
        <actuatorpos name="site length" actuator="site setpoint"/>
        <actuatorvel name="site velocity" actuator="site setpoint"/>
        <actuatorfrc name="site force" actuator="site setpoint"/>
        <actuatorfrc name="integrator force" actuator="integrator"/>
        <actuatorfrc name="scalar force" actuator="scalar"/>
      </sensor>
      <keyframe><key name="warm" qpos=".24 .91 .31 -.17 .18 -.21"
        qvel=".21 -.23 .41 .14 .37" act="3.1 .21 .17"
        ctrl=".55 -.31 .28 .21 -.34 .72 .51 2.7 .23 -.7 .17"/></keyframe>
    </mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    checkpoints = []
    for tick in range(33):
        if tick == 16:
            data.ctrl[:] = [-.3, .33, -.2, 0., 0., 0., 0., -.3, .2, .5, -.32]
        if tick in (0, 1, 3, 15, 16, 17, 32):
            mujoco.mj_forward(model, data)
            checkpoints.append({
                **capture(data), "tick": tick, "act": data.act.tolist(), "ctrl": data.ctrl.tolist(),
                "qacc": data.qacc.tolist(), "forces": data.actuator_force.tolist(),
                "sensors": data.sensordata.tolist(),
            })
        mujoco.mj_step(model, data)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(path.with_suffix(".mjb")), None)
    path.with_suffix(".json").write_text(json.dumps(checkpoints))

urdf_meshes = root / "urdf-meshes"
urdf_meshes.mkdir()
obj = (urdf / "assets" / "tetra.obj").read_bytes()
for filename in ("part.obj", "part1.obj", "left/part.obj", "right/part.obj"):
    path = urdf_meshes / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(obj)

for strip_path in ("true", "false"):
    path = urdf_meshes / f"strip-{strip_path}.urdf"
    path.write_text(f"""<robot name="URDF meshes strip {strip_path}">
      <mujoco><compiler strippath="{strip_path}"/></mujoco>
      <link name="tip">
        <collision name="first"><geometry><mesh filename="left/part.obj"/></geometry></collision>
        <collision name="same stem"><geometry><mesh filename="part1.obj"/></geometry></collision>
      </link>
      <link name="base">
        <collision name="second"><geometry><mesh filename="right/part.obj"/></geometry></collision>
        <collision name="scaled"><geometry><mesh filename="left/part.obj" scale="1 2 1"/></geometry></collision>
      </link>
      <joint name="hinge" type="continuous"><parent link="base"/><child link="tip"/>
        <origin xyz=".25 0 0"/>
      </joint>
    </robot>""")
    model = mujoco.MjModel.from_xml_path(str(path))
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(path.with_suffix(".mjb")), None)
    path.with_suffix(".json").write_text(json.dumps({
        "count": model.nmesh,
        "geom_meshes": {model.geom(i).name: int(model.geom_dataid[i]) for i in range(model.ngeom)},
    }))

spatial_equalities = root / "spatial-equalities"
spatial_equalities.mkdir()
for case, constraints, integrator, flag in (
    ("body-connect", '<connect name="coupling" body1="first" body2="second" anchor=".09 -.04 .1"/>', "Euler", ""),
    ("world-connect", '<connect name="coupling" body1="first" anchor=".09 -.04 .1"/>', "implicitfast", ""),
    ("site-connect", '<connect name="coupling" site1="tip" site2="match" solimp=".44 .86 .45 .62 2.2"/>', "RK4", ""),
    ("body-weld", '<weld name="coupling" body1="first" body2="second" anchor="-.14 .06 .04" torquescale=".38"/>', "Euler", ""),
    ("world-weld", '<weld name="coupling" body1="first" torquescale="1.2"/>', "RK4", ""),
    ("relative-weld", '<weld name="coupling" body1="first" body2="second" relpose="-.35 .08 .03 .92 .1 .2 -.3" torquescale=".39"/>', "implicitfast", ""),
    ("site-weld", '<weld name="coupling" site1="tip" site2="match" torquescale=".56" solimp=".52 .89 .9 .4 2"/>', "RK4", ""),
    ("disabled", '<weld name="coupling" site1="tip" site2="match"/>', "Euler", '<flag equality="disable"/>'),
    ("inactive", '<connect name="coupling" class="latch" site1="tip" site2="match"/>', "Euler", ""),
):
    path = spatial_equalities / f"{case}.xml"
    path.write_text(f"""<mujoco model="spatial equality {case}">
      <compiler angle="radian"/>
      <option integrator="{integrator}" timestep=".003" gravity=".12 -.06 -.4">{flag}</option>
      <default><default class="latch"><equality active="false" solref=".05 1.3"/></default></default>
      <worldbody>
        <body name="carrier" pos=".05 .07 .65" euler=".13 .24 -.1">
          <joint name="hinge" axis=".21 .32 -.4" damping=".08"/>
          <geom size=".12" mass="2" contype="0" conaffinity="0"/>
          <body name="first" pos="-.19 .04 .17" euler=".14 -.23 .13">
            <joint type="ball" damping=".04"/>
            <geom type="ellipsoid" pos=".035 -.012 .02" size=".16 .13 .18" mass="1.2" contype="0" conaffinity="0"/>
            <site name="tip" pos="-.13 .14 .08" euler=".45 .1 -.2"/>
          </body>
          <body name="second" pos=".23 .1 .13" euler="-.11 .21 .16">
            <joint type="ball" damping=".035"/>
            <geom type="ellipsoid" pos=".025 .031 -.036" size=".09 .22 .14" mass=".9" contype="0" conaffinity="0"/>
            <site name="match" pos="-.35 .11 .09" euler="-.21 .33 .3"/>
          </body>
        </body>
      </worldbody>
      <equality>{constraints}<joint name="scalar" joint1="hinge" active="false"/></equality>
      <sensor>
        <framepos name="tip position" objtype="site" objname="tip"/>
        <framequat name="tip orientation" objtype="site" objname="tip"/>
        <frameangvel name="tip angular velocity" objtype="site" objname="tip"/>
      </sensor>
      <keyframe><key name="warm"
        qpos=".15 .94 .11 -.09 .2 .93 -.14 .05 -.24"
        qvel=".12 -.08 .26 .09 .18 -.16 -.05"/>
      </keyframe>
    </mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    checkpoints = []
    for tick in range(31):
        if tick == 17:
            data.eq_active[:] = [not data.eq_active[0], True]
        if tick in (0, 1, 3, 16, 17, 18, 30):
            mujoco.mj_forward(model, data)
            checkpoints.append({
                **capture(data), "tick": tick, "qacc": data.qacc.tolist(),
                "equalities": data.eq_active.astype(float).tolist(), "sensors": data.sensordata.tolist(),
            })
        mujoco.mj_step(model, data)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(path.with_suffix(".mjb")), None)
    path.with_suffix(".json").write_text(json.dumps(checkpoints))

mocap = root / "mocap"
mocap.mkdir()
for integrator, fuse in (("Euler", "false"), ("RK4", "true"), ("implicitfast", "false")):
    path = mocap / f"{integrator}.xml"
    path.write_text(f"""<mujoco model="mocap weld {integrator}">
      <compiler angle="radian" fusestatic="{fuse}"/>
      <option integrator="{integrator}" timestep=".003" gravity="0 0 -.4"/>
      <size nkey="4"/>
      <worldbody>
        <camera name="top" pos="0 0 3" projection="orthographic" fovy="2"/>
        <body name="target" mocap="true" pos="0 0 .5" euler=".08 -.12 .16">
          <site name="target" pos=".014 .025 .01" euler="-.12 .19 .09"/>
          <body name="marker" pos="0 0 .05">
            <geom name="knob" type="sphere" size=".13" rgba=".8 .1 .12 1" contype="0" conaffinity="0"/>
          </body>
        </body>
        <body name="payload" pos=".34 .1 .39" euler="-.08 .17 -.12">
          <freejoint name="payload"/>
          <geom type="ellipsoid" size=".096 .071 .124" pos=".014 -.032 .042" rgba=".13 .32 .9 1"
            mass="1.15" contype="0" conaffinity="0"/>
          <site name="payload" pos=".08 -.025 .03"/>
        </body>
        <body name="pad" mocap="true" pos="-.38 .13 .16">
          <geom name="pad" type="plane" size=".22 .24 .02" rgba=".1 .65 .2 1" condim="1"/>
        </body>
        <body name="probe" pos="-.38 .13 .26">
          <joint name="probe" type="slide" axis="0 0 1" damping=".05"/>
          <geom type="sphere" size=".08" mass=".6" condim="1"/>
        </body>
      </worldbody>
      <equality><weld name="link" body1="payload" body2="target" anchor=".012 .021 -.014"
        torquescale=".65" solimp=".61 .91 .08 .53 2"/></equality>
      <sensor>
        <framepos name="target origin" objtype="xbody" objname="target"/>
        <framepos name="target site" objtype="site" objname="target"/>
        <framequat name="target rotation" objtype="xbody" objname="target"/>
        <frameangvel name="target prescribed velocity" objtype="xbody" objname="target"/>
        <framepos name="payload site" objtype="site" objname="payload"/>
        <frameangvel name="payload angular velocity" objtype="body" objname="payload"/>
        <jointpos name="probe displacement" joint="probe"/>
      </sensor>
      <keyframe>
        <key name="default"/>
        <key name="warm" mpos=".025 -.044 .58 -.38 .13 .18"
          mquat="1.8 .14 -.05 .25 0 0 0 0" qvel=".12 -.08 .05 .13 .08 -.06 -.07"/>
        <key name="partial" mpos=".032 -.017 .49 42" mquat=".82 .11 .17 -.12 42"/>
      </keyframe>
    </mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    keys = []
    for key in range(model.nkey):
        mujoco.mj_resetDataKeyframe(model, data, key)
        mujoco.mj_forward(model, data)
        keys.append({
            "mpos": data.mocap_pos.ravel().tolist(), "mquat": data.mocap_quat.ravel().tolist(),
            "sensors": data.sensordata.tolist(),
        })

    mujoco.mj_resetDataKeyframe(model, data, 1)
    samples = []
    for tick in range(27):
        if tick == 10:
            data.mocap_pos[:] = [[-.02, .062, .515], [-.38, .13, .202]]
            data.mocap_quat[:] = [[.94, -.06, .12, .09], [1, 0, 0, 0]]
        if tick in (0, 1, 9, 10, 11, 20, 26):
            mujoco.mj_forward(model, data)
            samples.append({
                **capture(data), "tick": tick, "qacc": data.qacc.tolist(),
                "mpos": data.mocap_pos.ravel().tolist(), "mquat": data.mocap_quat.ravel().tolist(),
                "sensors": data.sensordata.tolist(),
            })
        mujoco.mj_step(model, data)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(path.with_suffix(".mjb")), None)
    path.with_suffix(".json").write_text(json.dumps({"keys": keys, "samples": samples}))

views = root / "view-tracking"
views.mkdir()
for fuse in ("false", "true"):
    path = views / f"fuse-{fuse}.xml"
    path.write_text(f"""<mujoco model="camera and light tracking {fuse}">
      <compiler angle="radian" fusestatic="{fuse}"/>
      <option gravity="0 0 -.3"/>
      <default><default class="follower"><camera mode="track" xyaxes="1 0 0 0 0 1"/>
        <light mode="track"/></default></default>
      <worldbody>
        <camera name="fixed" pos=".45 -.65 1.33" xyaxes=".7 .2 .01 -.2 .5 .1"/>
        <body name="camera stand" pos=".65 .42 .78" euler="-.32 .12 .41">
          <camera name="aim" mode="targetbody" target="vehicle" pos=".23 -.18 .08" euler=".12 .08 -.2"/>
          <camera name="aim at center" mode="targetbodycom" target="vehicle" pos="-.02 .4 .24"/>
          <light name="aim" mode="targetbody" target="vehicle" type="directional" pos=".24 -.23 .3"/>
          <light name="aim at center" mode="targetbodycom" target="vehicle" type="directional"
            pos="-.43 .38 .53" diffuse=".18 .34 .49" intensity="1.3" range="4" />
        </body>
        <camera name="aim at static" mode="targetbody" target="beacon" pos=".78 -.86 1.3"/>
        <camera name="missing target" mode="targetbody" pos="-.2 -.85 1.2" zaxis=".3 .6 1"/>
        <light name="off" active="false" type="directional" mode="targetbody" target="beacon"/>
        <light name="point" type="point" pos=".21 -.22 1"/>
        <body name="vehicle" pos=".18 -.08 .52" euler=".2 .52 -.2">
          <freejoint name="vehicle"/>
          <geom name="vehicle" type="ellipsoid" size=".14 .19 .13" pos=".08 .02 -.041"
            mass="1.55" contype="0" conaffinity="0" rgba=".72 .1 .21 1"/>
          <camera name="onboard" pos="-.13 .31 .51" zaxis="-.22 .17 1"/>
          <camera name="follow" class="follower" pos=".12 -.45 .62" euler=".12 -.1 .3"/>
          <camera name="follow center" mode="trackcom" pos=".34 -.31 .76" euler="-.21 .3 -.12"/>
          <camera name="offset center" mode="trackcom" target="world" pos="-.56 -.33 .62" euler="-.18 -.11 .14"/>
          <light name="follow" class="follower" type="directional" pos="-.21 -.03 .22" dir=".23 -.16 -.72"/>
          <light name="follow center" mode="trackcom" type="directional" pos=".26 -.31 .69" dir=".2 .31 -.7"/>
          <body name="arm" pos=".43 .16 .19">
            <joint name="arm" type="hinge" axis="0 1 0"/>
            <geom name="arm" type="box" size=".19 .07 .095" pos=".24 -.03 .05" mass=".83" contype="0" conaffinity="0"/>
          </body>
        </body>
        <body name="beacon" pos="-.46 .11 .63">
          <geom name="beacon" size=".061" mass=".3" rgba=".17 .25 .6 1" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
      <sensor>
        <framepos name="follow position" objtype="camera" objname="follow"/>
        <framequat name="follow rotation" objtype="camera" objname="follow"/>
        <framepos name="follow center position" objtype="camera" objname="follow center"/>
        <framezaxis name="look at center direction" objtype="camera" objname="aim at center"/>
      </sensor>
      <keyframe><key name="relocated" qpos=".38 -.25 .87 .79 .12 -.27 .37 .85"
        qvel="-.22 .18 .03 .32 .21 -.18 -.35"/></keyframe>
    </mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    samples = []
    for frame in ("default", "relocated", "stepped"):
        if frame == "relocated":
            mujoco.mj_resetDataKeyframe(model, data, 0)
        if frame == "stepped":
            for _ in range(15):
                mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        samples.append({
            "camera_positions": data.cam_xpos.tolist(),
            "camera_rotations": data.cam_xmat.tolist(),
            "light_positions": data.light_xpos[model.light_active].tolist(),
            "light_directions": data.light_xdir[model.light_active].tolist(),
            "sensors": data.sensordata.tolist(),
        })
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(path.with_suffix(".mjb")), None)
    path.with_suffix(".json").write_text(json.dumps(samples))

frames = root / "rigid-frames"
frames.mkdir()
for case, angle, sequence, f in (
    ("degrees", "degree", "yZX", 180 / math.pi),
    ("radians", "radian", "zxz", 1),
    ("scaled", "radian", "zxz", 1),
):
    path = frames / f"{case}.xml"
    def angles(a, b, c):
        return f"{a * f} {b * f} {c * f}"

    scale = 'scale="1.6" massscale="2.1"' if case == "scaled" else ""
    inner_scale = 'scale=".7" scaling="geometry"' if case == "scaled" else ""
    path.write_text(f"""<mujoco model="rigid frames {case}">
      <compiler angle="{angle}" eulerseq="{sequence}"/>
      <option gravity=".03 -.12 -.8" timestep=".003"/>
      <default>
        <default class="arm defaults">
          <geom rgba=".76 .18 .43 1" contype="0" conaffinity="0"/>
          <joint damping=".31"/>
          <site size=".033"/>
        </default>
        <default class="forearm defaults">
          <geom rgba=".19 .68 .32 1" contype="0" conaffinity="0"/>
          <joint damping=".045"/>
          <site size=".021"/>
        </default>
        <default class="contrast"><geom rgba=".36 .56 .83 1" contype="0" conaffinity="0"/></default>
      </default>
      <worldbody>
        <frame name="assembly" pos=".27 -.13 .66" euler="{angles(.6, -.35, .41)}" childclass="arm defaults" {scale}>
          <geom name="base marker" type="sphere" size=".082" pos="-.37 -.14 -.07"/>
          <frame name="assembly offset" pos="-.16 .42 .08" euler="{angles(.16, .22, -.3)}">
            <camera name="overview" mode="targetbodycom" target="shoulder" pos="1.5 -1.9 1.52"
              euler="{angles(.24, -.24, .18)}"/>
            <body name="shoulder" pos=".3 -.1 .22" euler="{angles(-.4, .18, .28)}">
              <frame name="bearing" pos=".14 .21 -.1" euler="{angles(.35, .3, -.2)}">
                <inertial pos=".15 -.18 .09" euler="{angles(.5, -.24, .38)}"
                  mass="2.1" diaginertia=".26 .22 .18"/>
                <joint name="pivot" pos=".19 -.02 .13" axis=".25 .62 .18" range="{-1.2 * f} {1.9 * f}"/>
                <geom name="shaft" type="capsule" size=".062" fromto=".04 .3 -.1 .37 -.08 .4"/>
                <site name="marker" type="cylinder" fromto="-.05 .04 .18 .05 .22 -.06"/>
                <camera name="shoulder view" pos=".06 -.34 .22" euler="{angles(.21, -.2, -.38)}"/>
                <light name="shoulder light" type="directional" pos=".2 .12 .37" dir=".12 -.41 .89"/>
              </frame>
              <frame name="forearm root" pos=".24 -.11 .29" euler="{angles(-.24, .48, -.07)}" childclass="forearm defaults" {inner_scale}>
                <frame name="forearm offset" pos=".11 .08 -.14" axisangle=".7 .3 1 {.3 * f}" scale="1">
                  <body name="forearm" pos="-.2 .16 .27" euler="{angles(.22, .1, -.27)}">
                    <joint name="slider" type="slide" axis=".18 .27 .55"/>
                    <geom name="forearm" type="box" pos=".05 -.01 .08" size=".093 .069 .14"
                      euler="{angles(.22, -.2, .51)}" mass=".9"/>
                    <geom name="tip" type="sphere" class="contrast" pos=".12 -.03 .29" size=".075" mass=".4"/>
                    <site name="tip" pos=".15 -.01 .3"/>
                  </body>
                </frame>
              </frame>
            </body>
          </frame>
          <frame name="free mount" pos="-.42 -.77 .25" euler="{angles(.52, -.32, .28)}">
            <body name="floating" pos=".1 .1 .14" euler="{angles(.22, .55, -.45)}">
              <freejoint name="floating"/>
              <geom name="floating" type="ellipsoid" pos=".11 .04 .06" size=".15 .09 .21" mass=".8"/>
            </body>
          </frame>
        </frame>
      </worldbody>
      <actuator>
        <motor name="pivot" joint="pivot" gear=".8"/>
        <position name="slider" joint="slider" kp="1.25" kv=".3" ctrlrange="-1 1" timeconst=".06"/>
      </actuator>
      <sensor>
        <framepos name="marker position" objtype="site" objname="marker"/>
        <framezaxis name="marker axis" objtype="site" objname="marker"/>
        <framepos name="tip in marker" objtype="site" objname="tip" reftype="site" refname="marker"/>
        <framexaxis name="camera axis" objtype="camera" objname="overview"/>
        <framepos name="floating body" objtype="xbody" objname="floating"/>
        <jointvel name="slider velocity" joint="slider"/>
      </sensor>
      <keyframe><key name="warm" time=".1" qpos=".13 -.22 .42 .57 .89" qvel=".11 -.18 .25 .13"
        act=".16" ctrl=".31 -.24"/></keyframe>
    </mujoco>""")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    initial = model.qpos0.tolist()
    data.qpos[:2] = [.21, -.12]
    data.qvel[:] = [.32, -.21, .18, -.01, .27, -.22, .12, .31]
    data.ctrl[:] = [.41, -.13]
    state = {"qpos": data.qpos.tolist(), "qvel": data.qvel.tolist(), "ctrl": data.ctrl.tolist()}
    samples = []
    for tick in range(31):
        if tick in (0, 1, 12, 30):
            mujoco.mj_forward(model, data)
            samples.append({
                "tick": tick, **capture(data), "qacc": data.qacc.tolist(),
                "sensors": data.sensordata.tolist(),
                "body_pos": data.xpos.tolist(), "body_mat": data.xmat.tolist(),
                "geom_pos": data.geom_xpos.tolist(), "geom_mat": data.geom_xmat.tolist(),
                "site_pos": data.site_xpos.tolist(), "site_mat": data.site_xmat.tolist(),
                "cam_pos": data.cam_xpos.tolist(), "cam_mat": data.cam_xmat.tolist(),
                "light_pos": data.light_xpos.tolist(), "light_dir": data.light_xdir.tolist(),
            })
        mujoco.mj_step(model, data)
    mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(path.with_suffix(".mjb")), None)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    key = {**capture(data), "act": data.act.tolist()}
    path.with_suffix(".json").write_text(json.dumps({
        "initial": initial, "state": state, "samples": samples, "key": key,
    }))

path = frames / "anisotropic.xml"
path.write_text("""<mujoco model="anisotropic frames">
  <compiler angle="radian"/>
  <option timestep=".003" gravity=".1 -.2 -.7"/>
  <worldbody>
    <frame pos=".4 -.2 .3" euler=".2 .3 -.4" scale="1.3 .8 1.7" scaling="geometry">
      <frame pos="-.2 .1 .4" euler="0 0 1.5707963267948966">
        <body name="carrier" pos=".3 -.4 .5">
          <inertial pos=".08 -.03 .11" euler=".2 -.4 .1" mass="1.8" diaginertia=".21 .24 .3"/>
          <joint name="slide" type="slide" axis="1 0 0" ref=".1" range="-.3 .4" springref="-.04"
            damping=".6" stiffness="1.3" armature=".12" frictionloss=".04"/>
          <geom name="box" type="box" size=".12 .13 .18" pos=".2 .15 .04" contype="0" conaffinity="0"/>
          <site name="marker" type="box" size=".01 .025 .04" euler=".21 .2 -.34" pos="-.12 .1 .08"/>
          <camera name="camera" pos="0 -.7 .2" euler=".6 .3 -.1"/>
          <light name="light" pos=".1 -.6 .3" dir=".05 .3 -.2" range="6"/>
          <body name="tip" pos=".35 .12 .16" euler="0 0 1.5707963267948966">
            <joint name="hinge" type="hinge" axis="0 0 1" damping=".11"/>
            <geom name="ellipsoid" type="ellipsoid" pos="0 .035 0" size=".05 .175 .08" mass=".7"
              contype="0" conaffinity="0"/>
            <site name="point" pos=".09 -.1 .05" size=".03"/>
          </body>
        </body>
      </frame>
    </frame>
  </worldbody>
  <actuator><position name="drive" joint="slide" kp="1.1" kv=".3" ctrlrange="-.5 .5"/></actuator>
  <sensor>
    <framepos name="marker" objtype="site" objname="marker"/>
    <framepos name="tip" objtype="xbody" objname="tip"/>
    <jointvel name="velocity" joint="slide"/>
  </sensor>
  <keyframe><key name="warm" qpos=".08 -.27" qvel="-.2 .31" ctrl=".14"/></keyframe>
</mujoco>""")
model = mujoco.MjModel.from_xml_path(str(path))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
state = capture(data)
samples = []
for tick in range(31):
    if tick in (0, 1, 12, 30):
        mujoco.mj_forward(model, data)
        samples.append({"tick": tick, **capture(data), "qacc": data.qacc.tolist(), "sensors": data.sensordata.tolist()})
    mujoco.mj_step(model, data)
mujoco.mj_saveModel(model, str(path.with_suffix(".mjb")), None)
path.with_suffix(".json").write_text(json.dumps({"state": state, "samples": samples}))

scaled_assets = root / "scaled-assets"
(scaled_assets / "assets").mkdir(parents=True)
(scaled_assets / "assets" / "tetra.obj").write_bytes((urdf / "assets" / "tetra.obj").read_bytes())
entry = scaled_assets / "model.xml"
entry.write_text("""<mujoco model="scaled mesh and terrain instances">
  <compiler angle="radian" fitaabb="true"/>
  <option timestep=".002" gravity="0 0 -.8"/>
  <asset>
    <mesh name="solid" file="assets/tetra.obj" inertia="shell" scale="-.9 1.4 .8"
      refpos=".012 -.009 .023" refquat=".96 .1 -.14 .2"/>
    <mesh name="unused" file="assets/tetra.obj"/>
    <hfield name="terrain" size=".8 .6 .13 .06" nrow="3" ncol="3"
      elevation="0 .1 .3 .2 .6 .8 .4 .7 1"/>
  </asset>
  <worldbody>
    <frame scale="1.5">
      <geom name="terrain wide" type="hfield" hfield="terrain" pos="-2 0 0" condim="1"/>
      <geom name="first" type="mesh" mesh="solid" pos="-1 0 .8" euler=".1 .2 -.3" contype="0" conaffinity="0"/>
      <geom name="repeated" type="mesh" mesh="solid" pos="-.5 0 .8" contype="0" conaffinity="0"/>
    </frame>
    <geom name="terrain bare" type="hfield" hfield="terrain" pos="2 0 0" condim="1"/>
    <geom name="bare" type="mesh" mesh="solid" pos="1.8 .3 .8" contype="0" conaffinity="0"/>
    <frame scale=".7" massscale=".9">
      <site name="site_only" type="mesh" mesh="solid" pos="2 -.1 1.4"/>
    </frame>
    <frame pos=".1 .3 .5" euler=".25 -.1 .2" scale="1.3 .7 1.6" scaling="geometry">
      <geom name="terrain turned" type="hfield" hfield="terrain" pos="0 1 -.2" euler="0 0 1.5707963267948966"
         contype="0" conaffinity="0"/>
      <body name="payload" pos=".4 .1 .6" euler=".22 -.11 .32">
        <joint name="spin" axis="0 0 1" type="ball"/>
        <geom name="sheared" type="mesh" mesh="solid" pos=".1 -.1 .12" euler="-.2 .3 .4"
           density="42" contype="0" conaffinity="0"/>
        <geom name="fitted" type="box" mesh="solid" pos="-.14 .23 .2" euler=".2 -.11 .09"
           mass=".45" contype="0" conaffinity="0"/>
      </body>
    </frame>
    <body name="probe" pos="-3.2 .13 .19">
      <joint name="probe" type="slide" axis="0 0 1" damping=".04"/>
      <geom name="sphere" type="sphere" size=".09" mass=".4" condim="1"/>
    </body>
    <camera name="overview" pos="2 -8 5" xyaxes="1 0 0 0 .5 1"/>
  </worldbody>
  <sensor>
    <framepos name="payload" objtype="xbody" objname="payload"/>
    <framepos name="probe" objtype="geom" objname="sphere"/>
  </sensor>
</mujoco>""")
model = mujoco.MjModel.from_xml_path(str(entry))
mujoco.mj_saveModel(mujoco.mj_embedAssets(model), str(scaled_assets / "upstream.mjb"), None)
data = mujoco.MjData(model)
data.qvel[:] = [.1, -.12, .15, -.06]
checkpoints = []
for tick in range(21):
    if tick in (0, 1, 6, 20):
        mujoco.mj_forward(model, data)
        checkpoints.append({
            "tick": tick, **capture(data), "qacc": data.qacc.tolist(), "sensors": data.sensordata.tolist(),
        })
    mujoco.mj_step(model, data)
(scaled_assets / "reference.json").write_text(json.dumps({
    "mesh_names": [model.mesh(i).name for i in range(model.nmesh)],
    "meshes": {name: mesh_geometry(model, name) for name in ("first", "repeated", "bare", "sheared")},
    "geom_dataid": model.geom_dataid.tolist(),
    "site_dataid": model.site_dataid.tolist(),
    "geom_size": model.geom_size.tolist(),
    "hfields": [{"name": model.hfield(i).name, "size": model.hfield_size[i].tolist(),
                 "samples": model.hfield(i).data.ravel().tolist()} for i in range(model.nhfield)],
    "checkpoints": checkpoints,
}))

frame_references = root / "frame-references"
frame_references.mkdir()
entry = frame_references / "model.xml"
entry.write_text("""<mujoco model="scaled tendon and equality references">
  <compiler angle="radian" fusestatic="true"/>
  <option timestep=".002" gravity=".1 -.2 -.5"/>
  <worldbody>
    <site name="outside" pos="-.8 .03 .25"/>
    <geom name="outer geom" type="sphere" size=".08" pos="2.4 0 0" contype="0" conaffinity="0"/>
    <frame pos=".3 -.1 .2" euler=".1 -.2 .08" scale="1.6" massscale="2.2">
      <site name="fixed end" pos="-.2 .1 .15"/>
      <body name="first" pos=".1 0 .3">
        <joint name="inner slide" type="slide" axis="0 1 0" damping=".25" ref=".03"/>
        <geom name="first geom" type="ellipsoid" size=".07 .09 .1" mass="1.1" contype="0" conaffinity="0"/>
        <site name="runner" pos="-1.2 .1 .05"/>
      </body>
      <frame pos=".5 0 .05" scale=".65" scaling="geometry">
        <body name="second" pos=".1 .3 .3">
          <joint name="deep slide" type="slide" axis="0 1 0" damping=".2"/>
          <geom type="box" size=".08 .09 .1" mass="1.4" contype="0" conaffinity="0"/>
          <site name="deep end" pos=".12 -.21 .05"/>
        </body>
      </frame>
      <body name="angular" pos=".15 .9 .4">
        <joint name="hinge" type="hinge" axis="0 0 1" damping=".015"/>
        <geom type="box" pos=".08 .03 .05" size=".07 .09 .1" mass="1.3" contype="0" conaffinity="0"/>
      </body>
    </frame>
    <body name="bare" pos=".1 -1 .4">
      <joint name="bare slide" type="slide" axis="0 1 0" damping=".13"/>
      <geom type="sphere" size=".1" mass=".9" contype="0" conaffinity="0"/>
      <site name="bare end" pos=".1 .07 0"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="inner" stiffness="1.3 .2 .11" damping=".4 .07 .19" armature=".08" frictionloss=".013"
      springlength="-.02 .03" range="-.4 .8" margin=".03" actuatorfrcrange="-.9 1.5">
      <joint joint="inner slide" coef=".6"/><joint joint="deep slide" coef="-.21"/>
    </fixed>
    <fixed name="cross" stiffness=".7" springlength="-.02" damping=".11">
      <joint joint="inner slide" coef=".2"/><joint joint="bare slide" coef=".39"/>
    </fixed>
    <fixed name="rotation" stiffness=".3" damping=".08" armature=".012">
      <joint joint="hinge" coef=".62"/>
    </fixed>
    <spatial name="rope" stiffness=".31" damping=".11" springlength=".8 .92" width=".006">
      <site site="fixed end"/><site site="runner"/><site site="deep end"/>
    </spatial>
    <spatial name="outside rope" damping=".16" width=".008">
      <site site="outside"/><site site="deep end"/><site site="bare end"/>
    </spatial>
  </tendon>
  <equality>
    <joint name="slide coupling" joint1="deep slide" joint2="inner slide"
      polycoef="-.02 .7 .14 -.07 .04" solimp=".8 .93 .035 .46 2"/>
    <tendon name="tendon coupling" tendon1="inner" tendon2="cross" polycoef=".012 -.61 .14 .08 -.06"
      solimp=".81 .92 .058 .53 2"/>
    <connect name="body anchor" body1="first" body2="second" anchor=".12 -.08 .19" active="false"
      solimp=".81 .92 .025 .51 2"/>
    <weld name="body implicit" body1="first" body2="second" anchor="-.11 .16 .12" active="false"
      torquescale=".65" solimp=".8 .9 .036 .53 2"/>
    <weld name="body explicit" body1="first" body2="second" anchor=".03 -.21 .12"
      relpose="-.24 .12 .18 .85 .1 -.21 .16" active="false" torquescale=".8"/>
    <connect name="site anchor" site1="deep end" site2="bare end" active="false"/>
    <weld name="site weld" site1="runner" site2="deep end" active="false" torquescale=".7"/>
  </equality>
  <contact><pair name="distant" geom1="outer geom" geom2="first geom" condim="6"
    friction="1.1 1.2 .025 .032 .045" margin=".018" gap=".003"
    solimp=".8 .93 .014 .46 2"/></contact>
  <actuator>
    <position name="tendon position" tendon="inner" kp="1.3" kv=".35" ctrlrange="-.3 .8" timeconst=".05"/>
    <motor name="site wrench" site="runner" refsite="outside" gear=".5 .7 -.1 .12 .3 .75"/>
  </actuator>
  <sensor>
    <tendonpos name="fixed position" tendon="inner"/>
    <tendonvel name="cross velocity" tendon="cross"/>
    <tendonpos name="rope position" tendon="rope"/>
    <tendonpos name="outside rope position" tendon="outside rope"/>
    <framepos name="second position" objtype="site" objname="deep end"/>
  </sensor>
  <keyframe><key name="warm" qpos=".08 -.03 .11 -.09" qvel=".14 -.17 .23 .1" act=".12" ctrl=".25 -.03"/></keyframe>
</mujoco>""")
model = mujoco.MjModel.from_xml_path(str(entry))
mujoco.mj_saveModel(model, str(frame_references / "upstream.mjb"), None)
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
checkpoints = []
for tick in range(31):
    if tick in (0, 1, 8, 30):
        mujoco.mj_forward(model, data)
        checkpoints.append({
            "tick": tick, **capture(data), "qacc": data.qacc.tolist(), "sensors": data.sensordata.tolist(),
            "act": data.act.tolist(),
        })
    mujoco.mj_step(model, data)
spatial_acceleration = {}
for constraint in ("body anchor", "body implicit", "body explicit", "site anchor", "site weld"):
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.eq_active[:] = False
    data.eq_active[model.equality(constraint).id] = True
    mujoco.mj_forward(model, data)
    spatial_acceleration[constraint] = data.qacc.tolist()
(frame_references / "reference.json").write_text(json.dumps({
    "checkpoints": checkpoints, "spatial_acceleration": spatial_acceleration,
}))
