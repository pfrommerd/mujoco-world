// RoboCasa's PandaOmron: robosuite's Omron mobile base and torso lift carrying the
// shared Panda (`@robots/panda`), with the same arm interface as the robomimic, Franka
// Kitchen and LIBERO tasks.
//
// Actions (12): the arm's absolute grip-site pose (7) and gripper closure (1), as
// `@robots/panda`, then absolute base joint targets (forward, side, yaw; relative to the
// spawn pose) and the torso height, tracked by position servos.
//
//   <body name="robot0_mount" pos={pos} quat={quat}><PandaOmron/></body>
import {load, rename, remove, update, withChildren, task, e, inline} from "mjcf";
import Panda, {observeArm} from "@robots/panda";
import {standardGroups} from "@robots/groups.ts";

export const PREFIX = "robot0_";
export const BASE = "mobilebase0_";
/// RoboCasa's kitchen arm posture.
export const KITCHEN_HOME = [-0.01612974, -1.03446714, -0.02397936, -2.27550888, 0.03932365, 1.51639493, 0.69615947];
export const BASE_JOINTS = ["forward", "side", "yaw"].map(n => `${BASE}joint_mobile_${n}`);
export const TORSO = `${BASE}joint_torso_height`;

// RoboCasa's default robot cameras (on the torso support), and their fields of view.
const CAMERAS = [
  ["agentview_center", [-0.6, 0, 1.15], [0.636945903301239, 0.3325185477733612, -0.3199238181114197, -0.6175596117973328], 45],
  ["agentview_left", [-0.5, 0.35, 1.05], [0.55623853, 0.29935253, -0.37678665, -0.6775092], 60],
  ["agentview_right", [-0.5, -0.35, 1.05], [0.6775091886520386, 0.3767866790294647, -0.2993525564670563, -0.55623859167099], 60],
  ["frontview", [-0.5, 0, 0.95], [0.6088936924934387, 0.3814677894115448, -0.3673907518386841, -0.5905545353889465], 60],
];

type MjcfElement = {tag: string; attributes: Record<string, string>; children: MjcfElement[]};

// `node` with `children` appended to the body named `name` (somewhere below it).
function into(node: MjcfElement, name: string, children: unknown[]): MjcfElement {
  if (node.tag === "body" && node.attributes.name === name) return withChildren(node, [...node.children, ...children]);
  return withChildren(node, node.children.map(child => into(child, name, children)));
}

export default inline(function PandaOmron({props: {home = KITCHEN_HOME, noise = 0.02, torso = 0}}) {
  // robosuite groups; inertia from group 0 as in the RoboCasa kitchen it joins.
  let base = rename(standardGroups(load("@robocasa/assets/robosuite-assets/bases/omron_mobile_base.xml"), [1], {inertia: [0, 0]}), BASE);
  base = update(base, "geom", BASE + "fixed_support", {name: BASE + "fixed_support_visual"});
  base = update(base, "geom", BASE + "support", {name: BASE + "support_visual"});
  // Velocity/torque actuators give way to position servos (absolute targets).
  for (const name of ["actuator_mobile_forward", "actuator_mobile_side", "actuator_mobile_yaw", "actuator_torso_height"]) {
    base = remove(base, ["velocity", "motor"].find(tag => contains(base, tag, BASE + name)), BASE + name);
  }
  const cameras = CAMERAS.map(([name, pos, quat, fovy]) => <camera name={PREFIX + name} pos={pos} quat={quat} fovy={fovy}/>);
  // The base and torso servos follow the arm's actuators (hoisted in order), so actions
  // start with the arm interface shared with the other Panda tasks.
  const servos = (
    <mujoco>
      <compiler angle="radian"/>
      <actuator>
        {/* Stiff enough to overcome RoboCasa's base (250) and torso (1000) friction losses
            to within about a centimetre. */}
        <position name={`${BASE}base_forward`} joint={BASE_JOINTS[0]} kp={25000} kv={4000} forcerange={[-3000, 3000]}/>
        <position name={`${BASE}base_side`} joint={BASE_JOINTS[1]} kp={25000} kv={4000} forcerange={[-3000, 3000]}/>
        <position name={`${BASE}base_yaw`} joint={BASE_JOINTS[2]} kp={25000} kv={3000} forcerange={[-3000, 3000]}/>
        <position name={`${BASE}torso`} joint={TORSO} kp={100000} kv={8000} ctrlrange={[0, 0.34]} forcerange={[-4000, 4000]}/>
      </actuator>
    </mujoco>
  );
  base = into(base, `${BASE}support`, [
    <body name={`${BASE}manipulator_mount`}>
      <Panda prefix={PREFIX} mount={false} home={home} noise={noise}/>
      {servos}
    </body>,
    ...cameras,
  ]);
  task.initial(TORSO, torso);
  task.controls(["base_forward", "base_side", "base_yaw", "torso"].map(n => BASE + n),
    [...BASE_JOINTS, TORSO].map(n => e.qpos(n)));
  // Built as a new model so the nested Panda is spliced into the base; the base model
  // states no angles, so it declares the kitchen's radian convention.
  return (
    <mujoco model="panda_omron">
      <compiler angle="radian"/>
      {base.children}
    </mujoco>
  );
});

function contains(node: MjcfElement, tag: string, name: string): boolean {
  if (node.tag === tag && node.attributes.name === name) return true;
  return node.children.some(c => contains(c, tag, name));
}

/// Robosuite-style proprioception: the arm's (see @robots/panda) and the base pose,
/// base joint positions and torso height.
export function observeRobot() {
  observeArm(0, PREFIX);
  task.observe(`${PREFIX}base_pos`, e.pos("body", `${BASE}base`));
  task.observe(`${PREFIX}base_quat`, e.index(e.quat("body", `${BASE}base`), [1, 2, 3, 0]));
  task.observe(`${PREFIX}base_qpos`, BASE_JOINTS.map(j => e.qpos(j)));
  task.observe(`${PREFIX}torso_qpos`, [e.qpos(TORSO)]);
}
