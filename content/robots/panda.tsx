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
  keyboard?: boolean;
  hideCollision?: boolean;
};

export default inline(function Panda({props}: {props: PandaProps}) {
  const {prefix = "robot_", mount = true, fingerCollision = false,
    home, noise = 0.02, gripper, pos, quat, keyboard = false, hideCollision = false} = props;
  let robot = mount ? panda : remove(panda, "body", "mount_base");
  if (pos || quat) {
    robot = update(robot, "body", "base", {...(pos && {pos}), ...(quat && {quat})});
  }
  if (fingerCollision) {
    for (const i of [1, 2]) {
      robot = update(robot, "geom", `gripper_right_finger${i}_collision`, {contype: 1});
    }
  }
  if (hideCollision) {
    const names = [
      ...Array.from({length: 8}, (_, i) => `link${i}_collision`),
      "gripper_right_hand_collision",
      ...[1, 2].flatMap(i => [`gripper_right_finger${i}_collision`, `gripper_right_finger${i}_pad_collision`]),
      ...(mount ? ["mount_controller_box_col", "mount_pedestal_feet_col", "mount_pedestal_col"] : []),
    ];
    for (const name of names) robot = update(robot, "geom", name, {rgba: [0, 0, 0, 0]});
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
  if (keyboard) {
    const translation = [
      ["ArrowLeft", "Move −X", 0, -0.15], ["ArrowRight", "Move +X", 0, 0.15],
      ["ArrowDown", "Move −Y", 1, -0.15], ["ArrowUp", "Move +Y", 1, 0.15],
      ["KeyS", "Move −Z", 2, -0.15], ["KeyW", "Move +Z", 2, 0.15],
    ] as const;
    const rotation = [
      ["KeyQ", "Rotate −X", "x", -0.75], ["KeyE", "Rotate +X", "x", 0.75],
      ["KeyA", "Rotate −Y", "y", -0.75], ["KeyD", "Rotate +Y", "y", 0.75],
      ["KeyZ", "Rotate −Z", "z", -0.75], ["KeyC", "Rotate +Z", "z", 0.75],
    ] as const;
    task.keyboard([
      ...translation.map(([code, label, index, rate]) => ({
        code, label, command: {type: "increment", control: poseControls[index], rate},
      })),
      ...rotation.map(([code, label, axis, rate]) => ({
        code, label, command: {type: "rotate", controls: poseControls.slice(3), axis, rate},
      })),
      {code: "KeyR", label: "Open gripper", command: {type: "set", control: closure, value: -1}},
      {code: "KeyF", label: "Close gripper", command: {type: "set", control: closure, value: 1}},
    ]);
  }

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
