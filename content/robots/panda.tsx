// Franka Panda with absolute-pose OSC and a parallel gripper.
import {dist, e, inline, remove, rename, task, update, withChildren} from "mjcf";
import panda from "./panda.xml";

export const HOME = [0, Math.PI / 16, 0, -Math.PI / 2 - Math.PI / 3, 0, Math.PI - 0.2, Math.PI / 4];
export const FINGERS = ["gripper_right_finger_joint1", "gripper_right_finger_joint2"];
const JOINTS = Array.from({length: 7}, (_, i) => `joint${i + 1}`);
const SITE = "gripper_right_grip_site";

type PandaProps = {
  prefix?: string;
  mount?: boolean;
  fingerCollision?: boolean;
  home?: number[];
  noise?: number;
  gripper?: number;
  pos?: number[];
  quat?: number[];
};

export default inline(function Panda({props}: {props: PandaProps}) {
  const {prefix = "robot_", mount = true, fingerCollision = false,
    home, noise = 0.02, gripper, pos, quat} = props;
  let robot = mount ? panda : remove(panda, "body", "mount_base");
  if (pos || quat) {
    robot = update(robot, "body", "base", {...(pos && {pos}), ...(quat && {quat})});
  }
  if (fingerCollision) {
    for (const i of [1, 2]) {
      robot = update(robot, "geom", `gripper_right_finger${i}_collision`, {contype: 1});
    }
  }
  robot = rename(robot, prefix);

  const joints = JOINTS.map(n => prefix + n);
  const fingers = FINGERS.map(n => prefix + n);
  const site = prefix + SITE;
  const osc = prefix + "osc";
  const hand = prefix + "parallel_gripper";
  const poseControls = ["px", "py", "pz", "qw", "qx", "qy", "qz"].map(n => prefix + "command_" + n);
  const closure = prefix + "closure";
  const motors = joints.map(n => n + "_force");
  const fingerMotors = fingers.map(n => n + "_force");

  home?.forEach((value, i) => task.initial(joints[i], dist.normal(value, noise)));
  if (gripper !== undefined) {
    task.initial(fingers[0], gripper);
    task.initial(fingers[1], -gripper);
  }
  task.controls([...poseControls, closure], [
    ...[0, 1, 2].map(i => e.index(e.pos("site", site), i)),
    ...[0, 1, 2, 3].map(i => e.index(e.quat("site", site), i)),
    e.clip(e.sub(1, e.mul(50, e.qpos(fingers[0]))), -1, 1),
  ], {instance: osc, joints});

  return withChildren(robot, [...robot.children,
    <extension>
      <plugin plugin="mujoco_world.osc">
        <instance name={osc}>
          <config key="joints" value={joints}/>
          <config key="outputs" value={motors}/>
          <config key="site" value={site}/>
          <config key="controls" value={poseControls}/>
          <config key="limits" value="87 87 87 87 12 12 12"/>
        </instance>
      </plugin>
      <plugin plugin="mujoco_world.parallel_gripper">
        <instance name={hand}>
          <config key="joints" value={fingers}/>
          <config key="outputs" value={fingerMotors}/>
          <config key="controls" value={closure}/>
          <config key="ranges" value="0.04 0 -0.04 0"/>
        </instance>
      </plugin>
    </extension>,
    <actuator>
      {poseControls.map(name => <plugin name={name} instance={osc} joint={joints[0]} gear={0}/>)}
      <plugin name={closure} instance={hand} joint={fingers[0]} gear={0}/>
      {motors.map((name, i) => <plugin name={name} instance={osc} joint={joints[i]}/>)}
      {fingerMotors.map((name, i) => <plugin name={name} instance={hand} joint={fingers[i]}/>)}
    </actuator>,
  ]);
});

export function observeArm(index: number, prefix = "robot_") {
  task.observe(`robot${index}_eef_pos`, e.pos("site", prefix + SITE));
  task.observe(`robot${index}_eef_quat`, e.index(e.quat("body", prefix + "right_hand"), [1, 2, 3, 0]));
  task.observe(`robot${index}_gripper_qpos`, FINGERS.map(joint => e.qpos(prefix + joint)));
}

export function targetHome(prefix = "robot_", home = HOME, fingers = [0, 0]) {
  home.forEach((value, i) => task.target(prefix + JOINTS[i], value));
  FINGERS.forEach((joint, i) => task.target(prefix + joint, fingers[i]));
}
