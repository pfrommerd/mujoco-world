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
  <mujoco><compiler strippath="false" discardvisual="false"/><option gravity="0 0 -3"/></mujoco>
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
