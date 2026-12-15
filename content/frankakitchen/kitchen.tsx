// Franka Kitchen (FrankaKitchen-v1): a Panda reaches the joint goals of the selected
// appliances. Goals, coupled followers (burner plates, the light) and the initial
// configuration come from the exported kitchen's metadata.
import {task, e, load, update, withChildren} from "mjcf";
import Panda, {observeArm, targetHome} from "@robots/panda";
import {standardGroups} from "@robots/groups.ts";
import kitchen from "@frankakitchen/assets/franka-kitchen/kitchen.xml";

export const parameters = {
  microwave: {type: "bool", default: true},
  kettle: {type: "bool", default: true},
  light_switch: {type: "bool", default: true},
  slide_cabinet: {type: "bool", default: true},
  hinge_cabinet: {type: "bool", default: false},
  bottom_burner: {type: "bool", default: false},
  top_burner: {type: "bool", default: false},
};

// Parameter names of the metadata's subtasks.
const TASKS = {
  microwave: "microwave", kettle: "kettle", light_switch: "light switch",
  slide_cabinet: "slide cabinet", hinge_cabinet: "hinge cabinet",
  bottom_burner: "bottom burner", top_burner: "top burner",
};
const PREFIX = "robot0_";

// D4RL's kitchen render viewpoint (a MuJoCo free camera) as a fixed camera.
function look(target = [-0.2, 0.5, 2.0], distance = 2.2, azimuth = 70, elevation = -35) {
  const [az, el] = [azimuth * Math.PI / 180, elevation * Math.PI / 180];
  const forward = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
  const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (v: number[]) => v.map(x => x / Math.hypot(...v));
  const right = unit(cross(forward, [0, 0, 1]));
  const up = cross(right, forward);
  // Camera axes x, y, z (it looks along -z) as matrix columns, then a quaternion.
  const m = [0, 1, 2].map(i => [right[i], up[i], -forward[i]]);
  const trace = m[0][0] + m[1][1] + m[2][2];
  let q;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1);
    q = [0.25 / s, (m[2][1] - m[1][2]) * s, (m[0][2] - m[2][0]) * s, (m[1][0] - m[0][1]) * s];
  } else {
    const i = m[0][0] > m[1][1] && m[0][0] > m[2][2] ? 0 : m[1][1] > m[2][2] ? 1 : 2;
    const [j, k] = [(i + 1) % 3, (i + 2) % 3];
    const s = 2 * Math.sqrt(1 + m[i][i] - m[j][j] - m[k][k]);
    q = [0, 0, 0, 0];
    q[0] = (m[k][j] - m[j][k]) / s;
    q[i + 1] = 0.25 * s;
    q[j + 1] = (m[j][i] + m[i][j]) / s;
    q[k + 1] = (m[k][i] + m[i][k]) / s;
  }
  return {pos: target.map((t, i) => t - distance * forward[i]), quat: q};
}

type KitchenMetadata = {
  base: {pos: number[]; quat: number[]};
  home: number[];
  goals: Record<string, {joints: string[]; goal: number[]}>;
  followers: Record<string, {driver: string; polycoef: number[]; range: [number, number]}>;
  joints: string[];
  qpos: number[];
  threshold: number;
};

type KitchenProps = Record<keyof typeof parameters, boolean>;

export default function Kitchen({props: selected}: {props: KitchenProps}) {
  const meta: KitchenMetadata = load("@frankakitchen/assets/franka-kitchen/kitchen.json");
  const names = (Object.keys(TASKS) as (keyof typeof TASKS)[]).filter(name => selected[name]);
  if (names.length === 0) throw new Error("select at least one kitchen task");
  // A goal coordinate: a joint (or kettle pose entry), or a follower of its driver.
  const coordinate = (joint: string) => {
    const follower = meta.followers[joint];
    if (!follower) return e.qpos(joint);
    const [bias, scale] = follower.polycoef;
    return e.clip(e.add(bias, e.mul(scale, e.qpos(follower.driver))), ...follower.range);
  };
  for (const name of names) {
    const {joints, goal} = meta.goals[TASKS[name]];
    if (joints[0] === "kettle") {
      task.success(e.lt(e.norm(e.sub(e.qpos("kettle"), goal)), meta.threshold));
      const norm = Math.hypot(...goal.slice(3));
      task.target("kettle", [...goal.slice(0, 3), ...goal.slice(3).map(x => x / norm)]);
    } else {
      task.success(e.lt(e.norm(e.sub(joints.map(coordinate), goal)), meta.threshold));
      joints.forEach((joint, i) => meta.followers[joint] || task.target(joint, goal[i]));
    }
  }
  targetHome(PREFIX, meta.home);
  // The metadata lists scalar drivers first and the kettle’s free coordinates last.
  meta.joints.slice(0, -1).forEach((joint, i) => task.initial(joint, meta.qpos[i]));
  task.initial("kettle", meta.qpos.slice(-7));
  observeArm(0, PREFIX);
  task.observe("object", [...meta.joints.map(j => e.qpos(j)), ...meta.joints.map(j => e.qvel(j))]);
  task.camera("agentview");
  task.controller("arm");
  const camera = look();
  // The kitchen renders groups 0 and 1; its collision geoms are group 4.
  let scene = update(standardGroups(kitchen, [0, 1]), "body", "kettle", {name: "kettle_body"});
  scene = update(scene, "body", "microwave", {name: "microwave_body"});
  scene = update(scene, "mesh", "kettle", {name: "kettle_mesh"});
  scene = update(scene, "geom", "geom227", {mesh: "kettle_mesh"});
  scene = withChildren(scene, scene.children.map((section: {tag: string}) => section.tag === "option"
    ? update(section, "option", undefined, {iterations: 128, tolerance: 1e-5}) : section));
  return (
    <mujoco model="franka_kitchen">
      <compiler angle="radian"/>
      <worldbody>
        {scene}
        {/* The kitchen keeps its own pedestal. Its fixtures only collide with
            contype 1 geometry, as v1's fingers do, so enable the finger pads. */}
        <Panda prefix={PREFIX} pos={meta.base.pos} quat={meta.base.quat} mount={false}
               fingerCollision home={meta.home} gripper={0.04}/>
        <camera name="agentview" pos={camera.pos} quat={camera.quat} fovy={45}/>
      </worldbody>
    </mujoco>
  );
}
