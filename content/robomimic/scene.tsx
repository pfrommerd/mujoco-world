// Shared pieces of the robomimic tasks: scenes composed from the robosuite exports
// with the shared Panda, robosuite-style observations, placements and contacts.
import {task, e, load, update} from "mjcf";
import Panda, {FINGERS, HOME, observeArm, targetHome} from "@robots/panda";
import {standardGroups} from "@robots/groups.ts";

export type MjcfElement = {
  tag: string;
  attributes: Record<string, string>;
  children: MjcfElement[];
};
export type Expr = ReturnType<typeof e.qpos>;

type Pose = {pos: number[]; quat: number[]};
type PoseExpr = {pos: Expr; quat: Expr};

// ------------------------------------------------------------------ element trees

export const children = (node: MjcfElement, tag: string) => node.children.filter(c => c.tag === tag);
export function find(node: MjcfElement, tag: string, name: string): MjcfElement {
  function visit(element: MjcfElement): MjcfElement | undefined {
    if (element.tag === tag && element.attributes.name === name) return element;
    for (const child of element.children) {
      const found = visit(child);
      if (found) return found;
    }
  }
  const found = visit(node);
  if (!found) throw new Error(`no ${tag} ${name}`);
  return found;
}
export const numbers = (node: MjcfElement, key: string, fallback?: number[]) => {
  if (key in node.attributes) return node.attributes[key].trim().split(/\s+/).map(Number);
  if (fallback) return fallback;
  throw new Error(`no ${key} on ${node.tag} ${node.attributes.name ?? ""}`);
};

// ------------------------------------------------------------------ rigid frames (host math)

export const qmul = ([w1, x1, y1, z1]: number[], [w2, x2, y2, z2]: number[]) => [
  w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
  w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
];
export const rotate = (q: number[], v: number[]) => qmul(qmul(q, [0, ...v]), [q[0], -q[1], -q[2], -q[3]]).slice(1);
export const compose = (a: Pose, b: Pose) => ({pos: rotate(a.quat, b.pos).map((x, i) => x + a.pos[i]), quat: qmul(a.quat, b.quat)});
export const local = (node: MjcfElement) => ({pos: numbers(node, "pos", [0, 0, 0]), quat: numbers(node, "quat", [1, 0, 0, 0])});

/// The pose of the named element relative to the nearest enclosing body with a free joint.
export function rootFrame(tree: MjcfElement, tag: string, name: string) {
  const path: MjcfElement[] = [];
  (function visit(node: MjcfElement) {
    path.push(node);
    if (node.tag === tag && node.attributes.name === name) return true;
    for (const child of node.children) if (visit(child)) return true;
    path.pop();
    return false;
  })(tree);
  if (!path.length) throw new Error(`no ${tag} ${name}`);
  const free = (b: MjcfElement) => children(b, "joint").some(j => j.attributes.type === "free") || children(b, "freejoint").length;
  let start = path.length - 1;
  while (start >= 0 && !(path[start].tag === "body" && free(path[start]))) start--;
  if (start < 0) throw new Error(`${tag} ${name} is not on a free body`);
  let pose = {pos: [0, 0, 0], quat: [1, 0, 0, 0]};
  for (const node of path.slice(start + 1)) pose = compose(pose, local(node));
  return {root: path[start].attributes.name, ...pose};
}

// ------------------------------------------------------------------ scenes

export const PHYSICS = {iterations: 128, tolerance: 1e-5};

function jointWidth(type: string, velocity = false) {
  if (type === "free") return velocity ? 6 : 7;
  if (type === "ball") return velocity ? 3 : 4;
  return 1;
}

function joints(node: MjcfElement): MjcfElement[] {
  if (node.tag === "joint" || node.tag === "freejoint") return [node];
  return node.children.flatMap(joints);
}

/// Coordinate address of a joint in a (document-ordered) element tree.
export function address(tree: MjcfElement, joint: string, velocity = false) {
  let at = 0;
  let found: number | null = null;
  (function visit(node: MjcfElement) {
    if (found !== null) return;
    if (node.tag === "joint" || node.tag === "freejoint") {
      if (node.attributes.name === joint) {
        found = at;
        return;
      }
      const type = node.tag === "freejoint" ? "free" : node.attributes.type || "hinge";
      at += jointWidth(type, velocity);
    }
    node.children.forEach(visit);
  })(tree);
  if (found === null) throw new Error(`no joint ${joint}`);
  return found;
}

/// A robosuite task export with each arm `robot{i}_` replaced by the shared Panda
/// (prefix `robot{i}_`) at the same pose, reset to `HOME` with noise. The export's
/// initial coordinates are restored by joint name. `home()` adds planning targets putting the
/// arms home with the initial finger opening.
export function robosuite(name: string) {
  // robosuite renders group 1 only.
  const archive: MjcfElement = standardGroups(load(`@robomimic/assets/robomimic/${name}.xml`), [1]);
  const initial: {qpos: number[]; qvel: number[]} = load(`@robomimic/assets/robomimic/${name}.json`);
  const world = archive.children.find(c => c.tag === "worldbody");
  if (!world) throw new Error(`No worldbody in ${name}`);
  const arms: string[] = [];
  const fingers: number[][] = [];
  const bodies = world.children.map(child => {
    const match = child.tag === "body" && /^robot(\d+)_base$/.exec(child.attributes.name || "");
    if (!match) {
      for (const joint of joints(child)) {
        const {name, type = joint.tag === "freejoint" ? "free" : "hinge"} = joint.attributes;
        const p = address(world, name);
        const v = address(world, name, true);
        task.initial(name, initial.qpos.slice(p, p + jointWidth(type)));
        task.initialVelocity(name, initial.qvel.slice(v, v + jointWidth(type, true)));
      }
      return child;
    }
    const index = Number(match[1]);
    const prefix = `robot${index}_`;
    const opening = [1, 2].map(j => initial.qpos[address(world, `gripper${index}_right_finger_joint${j}`)]);
    arms.push(prefix);
    fingers.push(opening);
    for (const joint of joints(child)) {
      const {name} = joint.attributes;
      const replacement = name.replace(`gripper${index}_`, prefix + "gripper_");
      task.initialVelocity(replacement, initial.qvel[address(world, name, true)]);
    }
    observeArm(index, prefix);
    const panda = <Panda prefix={prefix} pos={numbers(child, "pos")} quat={numbers(child, "quat", [1, 0, 0, 0])}
                         home={HOME}/>;
    opening.forEach((value, i) => task.initial(prefix + FINGERS[i], value));
    return panda;
  });
  // The export's own arm assets (robot*, gripper*, fixed_mount*) give way to the Panda's.
  const robot = /^(robot|gripper|fixed_mount)\d+_/;
  const sections = archive.children
    .filter(c => !["worldbody", "extension", "actuator"].includes(c.tag))
    .map(c => c.tag === "option" ? update(c, "option", undefined, PHYSICS) : c.tag !== "asset" ? c :
      <asset>{c.children.filter(a => !robot.test(a.attributes.name || ""))}</asset>);
  task.camera("agentview");
  task.image(84, 84);
  task.controller("arm");
  const scene = (
    <mujoco model={archive.attributes.model || name}>
      {sections}
      <worldbody>{bodies}</worldbody>
    </mujoco>
  );
  return {
    scene, arms, archive,
    home: () => arms.forEach((p, i) => targetHome(p, HOME, fingers[i])),
    // The export's initial coordinates of a free joint.
    initial: (joint: string) => initial.qpos.slice(address(world, joint), address(world, joint) + 7),
  };
}

// ------------------------------------------------------------------ expressions

export const xyzw = (q: Expr) => e.index(q, [1, 2, 3, 0]);
/// A unit quaternion with nonnegative w, xyzw (robosuite's `mat2quat`).
export const canonical = (q: Expr) => xyzw(e.select(e.lt(e.index(q, 0), 0), e.neg(q), q));
export const eef = (prefix: string) => ({
  pos: e.pos("site", prefix + "gripper_right_grip_site"),
  quat: e.quat("body", prefix + "right_hand"),
});

/// Frames robosuite's relative-pose sensors read one policy step late: the current
/// and previous step's pose of each, as task state.
export function lagged(frames: string[][]) {
  return frames.map(([kind, name], i) => {
    const [pos, quat] = [e.pos(kind, name), e.quat(kind, name)];
    task.state(`pos${i}`, pos, pos);
    task.state(`quat${i}`, quat, quat);
    return {
      pos: task.state(`lag_pos${i}`, pos, e.state(`pos${i}`)),
      quat: task.state(`lag_quat${i}`, quat, e.state(`quat${i}`)),
    };
  });
}

/// A (lagged) pose in the eef frame: position and canonical xyzw quaternion.
export function relative(pose: PoseExpr, prefix = "robot0_") {
  const {pos, quat} = eef(prefix);
  const inverse = e.qinv(quat);
  return [e.rotate(inverse, e.sub(pose.pos, pos)), canonical(e.qmul(inverse, pose.quat))];
}

/// Whether the eef is not reaching toward `pos` (robosuite's `1 - tanh(10 d) < 0.6`).
export const notReaching = (pos: Expr, prefix = "robot0_") =>
  e.lt(e.sub(1, e.tanh(e.mul(10, e.norm(e.sub(eef(prefix).pos, pos))))), 0.6);

// robosuite's quat_multiply (xyzw) of two quaternion expressions.
function robosuiteMultiply(q1: Expr, q0: Expr) {
  const [x1, y1, z1, w1] = [0, 1, 2, 3].map(i => e.index(q1, i));
  const [x0, y0, z0, w0] = [0, 1, 2, 3].map(i => e.index(q0, i));
  const sum = (...terms: Expr[]) => terms.reduce((a, b) => e.add(a, b));
  return [
    sum(e.mul(x1, w0), e.mul(y1, z0), e.neg(e.mul(z1, y0)), e.mul(w1, x0)),
    sum(e.neg(e.mul(x1, z0)), e.mul(y1, w0), e.mul(z1, x0), e.mul(w1, y0)),
    sum(e.mul(x1, y0), e.neg(e.mul(y1, x0)), e.mul(z1, w0), e.mul(w1, z0)),
    sum(e.neg(e.mul(x1, x0)), e.neg(e.mul(y1, y0)), e.neg(e.mul(z1, z0)), e.mul(w1, w0)),
  ];
}

/// One robosuite `UniformRandomSampler` draw of a free joint: x/y from their ranges
/// (or another placement's, `follow`), a rotation about `axis`, optionally composed
/// with one of `quats` exactly as robosuite composes them. Returns {x, y}.
type Placement = {
  x?: number[];
  y?: number[];
  rotation?: number[];
  axis?: "x" | "y" | "z";
  quats?: number[][];
  follow?: {x: Expr; y: Expr} | null;
};

export function place(joint: string, {
  x = [0, 0], y = [0, 0], rotation = [0, 2 * Math.PI], axis = "z", quats = [], follow = null,
}: Placement) {
  const at = follow || {x: e.uniform(...x), y: e.uniform(...y)};
  task.initial(joint, at.x, 0);
  task.initial(joint, at.y, 1);
  const half = e.mul(0.5, e.uniform(...rotation));
  const [c, s] = [e.cos(half), e.sin(half)];
  const quat = {x: [c, s, 0, 0], y: [c, 0, s, 0], z: [c, 0, 0, s]}[axis];
  task.initial(joint, quats.length ? robosuiteMultiply(quat, e.choice(quats)) : quat, [3, 4, 5, 6]);
  return at;
}
