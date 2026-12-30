// PushT: push the T-shaped block onto its goal pose with a circular pusher, in the
// reference task's normalized, y-up coordinates. Reward is the goal area the block
// covers (clipped at `success_threshold`, then normalized).
import {task, e, dist} from "mjcf";

export const parameters = {
  goal_x: {type: "number", default: 0},
  goal_y: {type: "number", default: 0},
  goal_rot: {type: "number", default: -0.7853981633974483},  // -π/4
  agent_radius: {type: "number", default: 0.05859375},  // 15/256
  block_scale: {type: "number", default: 0.1171875},  // 30/256
  friction: {type: "number", default: 0},
  block_damping: {type: "number", default: 20},
  block_frictionloss: {type: "number", default: 0.05},
  success_threshold: {type: "number", default: 0.9},
};

const WALL = 251 / 256 - 1 / 512;  // 0.98046875
const RGB = (r: number, g: number, b: number) => [r / 255, g / 255, b / 255, 1];
// The reference's drawn border: lines of half-width 2/256 along x, y = -251/256 and 250/256.
const [LO, HI, R] = [-251 / 256, 250 / 256, 2 / 256];
const [MID, HALF] = [(LO + HI) / 2, (HI - LO) / 2];
const BORDER = [[LO, MID, R, HALF], [HI, MID, R, HALF], [MID, LO, HALF, R], [MID, HI, HALF, R]];

// The T as two rectangles in block coordinates (units of `scale`), and as triangles.
const RECTANGLES = [
  [[-2, -1], [2, -1], [2, 0], [-2, 0]],
  [[-0.5, -1], [-0.5, -4], [0.5, -4], [0.5, -1]],
];
const triangles = (scale: number) => RECTANGLES.flatMap(r =>
  [[r[0], r[1], r[2]], [r[0], r[2], r[3]]].map(t => t.map(([x, y]) => [x * scale, y * scale])));

// The T's two boxes: [name, half sizes, center, quaternion] for a block scale.
type Box = [name: string, halfSize: number[], center: number[], quat: number[]];
const boxes = (s: number): Box[] => [
  ["bar", [2 * s, s / 2], [0, -s / 2], [1, 0, 0, 0]],
  ["stem", [1.5 * s, s / 2], [0, -2.5 * s], [Math.SQRT1_2, 0, 0, -Math.SQRT1_2]],
];

type PushTProps = Record<keyof typeof parameters, number>;

export default function PushT({props: p}: {props: PushTProps}) {
  const s = p.block_scale;
  if (!(p.agent_radius > 0 && s > 0 && p.success_threshold > 0 && p.success_threshold <= 1)) {
    throw new Error("Invalid PushT dimensions or success threshold");
  }
  if (!(p.friction >= 0)) {
    throw new Error("PushT friction must be nonnegative");
  }
  if (!(p.block_damping >= 0 && p.block_frictionloss >= 0)) {
    throw new Error("PushT block damping and friction loss must be nonnegative");
  }
  const scale = s / (30 / 256);
  const inertia = [0.02288818359375, 0.02288818359375, 0.0457763671875].map(x => x * scale * scale);
  const blockJoints = [
    ["block_x", "slide", [1, 0, 0], 1],
    ["block_y", "slide", [0, 1, 0], 1],
    ["block_angle", "hinge", [0, 0, 1], inertia[2]],
  ] as const;
  task.controller("planar");
  task.controls(["agent_target_x", "agent_target_y"], [e.qpos("agent_x"), e.qpos("agent_y")]);
  const extent = Math.max(0, WALL - p.agent_radius);
  task.keyboard(([
    ["ArrowLeft", "Move left", "agent_target_x", -0.8],
    ["ArrowRight", "Move right", "agent_target_x", 0.8],
    ["ArrowDown", "Move down", "agent_target_y", -0.8],
    ["ArrowUp", "Move up", "agent_target_y", 0.8],
  ] as [string, string, string, number][]).map(([code, label, control, rate]) => ({
    code, label, command: {type: "increment" as const, control, rate, range: [-extent, extent] as [number, number]},
  })));
  task.camera("overhead");

  task.initial("agent_x", dist.uniform(-0.8, 0.8));
  task.initial("agent_y", dist.uniform(-0.8, 0.8));
  task.initial("block_x", dist.uniform(-0.4, 0.4));
  task.initial("block_y", dist.uniform(-0.4, 0.4));
  task.initial("block_angle", dist.uniform(-Math.PI, Math.PI));
  task.separate(["block_x", "block_y"], ["agent_x", "agent_y"],
                s * 2 * Math.SQRT2 + p.agent_radius, 1024);

  task.observe(["agent_x", "agent_y", "block_x", "block_y", "block_angle"].map(j => e.qpos(j)));
  const coverage = e.coverage(
    [p.goal_x, p.goal_y, p.goal_rot],
    [e.qpos("block_x"), e.qpos("block_y"), e.qpos("block_angle")],
    triangles(s), triangles(s));
  task.reward(e.div(e.minimum(coverage, p.success_threshold), p.success_threshold));
  task.success(e.ge(coverage, p.success_threshold));
  // Targets: the block on its goal, the pusher parked in the farthest corner.
  task.target("agent_x", p.goal_x >= 0 ? -0.8 : 0.8);
  task.target("agent_y", p.goal_y >= 0 ? -0.8 : 0.8);
  task.target("block_x", p.goal_x);
  task.target("block_y", p.goal_y);
  task.target("block_angle", p.goal_rot);

  const contact = p.friction > 0 ? {friction: [p.friction, 0, 0], condim: 3} : {};
  const c = Math.cos(p.goal_rot / 2), z = Math.sin(p.goal_rot / 2);
  const visual = {contype: 0, conaffinity: 0, group: 1};
  return (
    <mujoco model="pusht">
      <compiler angle="radian"/>
      {/* The arena already has full ambient lighting. */}
      <visual><headlight active="false"/></visual>
      <option timestep={0.01} gravity={[0, 0, 0]} iterations={10} integrator="implicitfast"/>
      <default>
        <geom friction={[0, 0, 0]} condim={1}/>
      </default>
      <extension>
        <plugin plugin="mujoco_world.kinematic_position">
          <instance name="agent_drive">
            <config key="joints" value="agent_x agent_y"/>
            <config key="outputs" value="agent_target_x agent_target_y"/>
            <config key="kp" value="100"/>
            <config key="kv" value="20"/>
          </instance>
        </plugin>
      </extension>
      <worldbody>
        <light directional="true" dir={[0, 0, -1]} ambient={[1, 1, 1]} diffuse={[0, 0, 0]} specular={[0, 0, 0]}/>
        <camera name="overhead" pos={[0, 0, 3]} projection="orthographic" fovy={2}/>
        <geom name="left" type="plane" pos={[-WALL, 0, 0]} quat={[Math.SQRT1_2, 0, Math.SQRT1_2, 0]} size={[1, 1, 0.01]} {...contact}/>
        <geom name="right" type="plane" pos={[WALL, 0, 0]} quat={[Math.SQRT1_2, 0, -Math.SQRT1_2, 0]} size={[1, 1, 0.01]} {...contact}/>
        <geom name="bottom" type="plane" pos={[0, -WALL, 0]} quat={[Math.SQRT1_2, -Math.SQRT1_2, 0, 0]} size={[1, 1, 0.01]} {...contact}/>
        <geom name="top" type="plane" pos={[0, WALL, 0]} quat={[Math.SQRT1_2, Math.SQRT1_2, 0, 0]} size={[1, 1, 0.01]} {...contact}/>
        {/* Drawing only: the white arena, its border and the goal T. */}
        <geom name="arena" type="box" pos={[0, 0, -0.2]} size={[1.2, 1.2, 0.01]} rgba={[1, 1, 1, 1]} {...visual}/>
        {BORDER.map(([x, y, w, h], i) =>
          <geom name={"border" + i} type="box" pos={[x, y, -0.15]} size={[w, h, 0.01]} rgba={[0.827, 0.827, 0.827, 1]} {...visual}/>)}
        {boxes(s).map(([name, [w, h], [x, y], q]) => {
          // The goal pose applied to each box of the T.
          const [cx, sz] = [Math.cos(p.goal_rot), Math.sin(p.goal_rot)];
          const quat = [c * q[0] - z * q[3], 0, 0, c * q[3] + z * q[0]];
          return <geom name={"goal_" + name} type="box" size={[w, h, 0.01]} rgba={RGB(144, 238, 144)}
                       pos={[p.goal_x + cx * x - sz * y, p.goal_y + sz * x + cx * y, -0.1]} quat={quat} {...visual}/>;
        })}
        <body name="agent">
          <joint name="agent_x" type="slide" axis={[1, 0, 0]}/>
          <joint name="agent_y" type="slide" axis={[0, 1, 0]}/>
          <inertial mass={1} pos={[0, 0, 0]} diaginertia={[0.1, 0.1, 0.1]}/>
          <geom name="pusher" type="sphere" size={p.agent_radius} rgba={RGB(65, 105, 225)} {...contact}/>
        </body>
        <body name="block">
          {blockJoints.map(([name, type, axis, inertia]) =>
            <joint name={name} type={type} axis={axis}
                   damping={inertia * p.block_damping} frictionloss={inertia * p.block_frictionloss}/>)}
          <inertial mass={1} pos={[0, -0.17578125 * scale, 0]} diaginertia={inertia}/>
          {boxes(s).map(([name, [w, h], [x, y], q]) =>
            <geom name={name} type="box" size={[w, h, 0.1]} pos={[x, y, 0]} quat={q} rgba={RGB(143, 163, 184)} {...contact}/>)}
        </body>
      </worldbody>
      <actuator>
        <plugin name="agent_target_x" instance="agent_drive" joint="agent_x"/>
        <plugin name="agent_target_y" instance="agent_drive" joint="agent_y"/>
      </actuator>
    </mujoco>
  );
}
