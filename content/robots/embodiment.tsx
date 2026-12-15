// Pluggable robot embodiments built from robosuite's arm, gripper and hand models.
//
// Every embodiment implements the same contract, so scenes and tasks never depend on a
// particular robot:
//   - `arms`: per arm, the grip site, arm joints, finger joints and home posture;
//   - `base`: "fixed" (pedestal) or "holonomic" (slide x/y, hinge yaw, torso lift);
//   - `envelope`: reach radius and height band, used by scene placement;
//   - `footprint`: half extents of the floor footprint;
//   - `controls`: per arm, absolute grip-site pose (xyz + quaternion wxyz) through the
//     `mujoco_world.osc` plugin and a gripper closure in [-1, 1] through
//     `mujoco_world.parallel_gripper`; mobile bases add absolute base x, y, yaw and torso
//     targets relative to the spawn pose.
//
//   const robot = embodiment("ur5e");          // or panda, kinova3, mobile_panda, gr1, ...
//   <body name="robot_mount" pos={pos} quat={quat}>{robot.render()}</body>
//   robot.declare();                            // task controls, observations, targets
import {e, load, rename, task, tree, update, withChildren, dist} from "mjcf";
import {standardGroups} from "./groups.ts";

const ROBOSUITE = "@robocasa/assets/robosuite-assets/";

type Node = {tag: string; attributes: Record<string, string>; children: Node[]};

export type GripperName = "panda" | "robotiq85" | "robotiq140" | "rethink" | "fourier_right" | "fourier_left";
type GripperSpec = {file: string; fingers: [string, number, number][]};

/// Gripper models and their driven joints: [joint, open, closed]. Joints not listed are
/// passive (coupled by the model's own tendons or equalities).
const GRIPPERS: Record<GripperName, GripperSpec> = {
  panda: {file: "grippers/panda_gripper.xml", fingers: [["finger_joint1", 0.04, 0], ["finger_joint2", -0.04, 0]]},
  robotiq85: {file: "grippers/robotiq_gripper_85.xml", fingers: [["finger_joint", 0, 0.8], ["right_outer_knuckle_joint", 0, 0.8]]},
  robotiq140: {file: "grippers/robotiq_gripper_140.xml", fingers: [["finger_joint", 0, 0.7], ["right_outer_knuckle_joint", 0, 0.7]]},
  rethink: {file: "grippers/rethink_gripper.xml", fingers: [["l_finger_joint", 0.020833, -0.0115], ["r_finger_joint", -0.020833, 0.0115]]},
  fourier_right: {file: "grippers/fourier_right_hand.xml", fingers: []},
  fourier_left: {file: "grippers/fourier_left_hand.xml", fingers: []},
};

type ArmSpec = {hand: string; joints: string[]; home: number[]; limits: number[]; gripper: GripperName};
type RobotSpec = {
  file: string;
  arms: ArmSpec[];
  /// Joints held at fixed values (heads, waists) by equality constraints.
  lock?: Record<string, number>;
  /// Bodies removed from the model (legs of humanoids).
  drop?: string[];
  /// Height of the robot base above the floor on its pedestal or torso.
  mount: number;
  /// Working reach of the grip site from the shoulder (mount + 0.3 m): 88% of the
  /// maximum measured over random joint configurations, leaving room for grasp orientation.
  reach: number;
  height: [number, number];
};

const range7 = (stem: string) => Array.from({length: 7}, (_, i) => `${stem}${i + 1}`);

const ROBOTS: Record<string, RobotSpec> = {
  panda: {file: "robots/panda/robot.xml", mount: 0.85, reach: 0.855, height: [0.55, 1.55],
          arms: [{hand: "right_hand", joints: range7("joint").map(j => j), home: [0, -0.785, 0, -2.356, 0, 1.571, 0.785], limits: [87, 87, 87, 87, 12, 12, 12], gripper: "panda"}]},
  ur5e: {file: "robots/ur5e/robot.xml", mount: 0.85, reach: 1.065, height: [0.5, 1.55],
         arms: [{hand: "right_hand", joints: ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"],
                 home: [-0.47, -1.735, 2.48, -2.275, -1.59, -1.995], limits: [150, 150, 150, 28, 28, 28], gripper: "robotiq85"}]},
  kinova3: {file: "robots/kinova3/robot.xml", mount: 0.85, reach: 0.93, height: [0.5, 1.6],
            arms: [{hand: "right_hand", joints: Array.from({length: 7}, (_, i) => `Actuator${i + 1}`), home: [0, 0.262, 3.14, -2.269, 0, 0.96, 1.57],
                    limits: [39, 39, 39, 39, 9, 9, 9], gripper: "robotiq85"}]},
  iiwa: {file: "robots/iiwa/robot.xml", mount: 0.8, reach: 1.03, height: [0.5, 1.5],
         arms: [{hand: "right_hand", joints: Array.from({length: 7}, (_, i) => `joint_${i + 1}`), home: [0, 0.65, 0, -1.89, 0, 0.6, 0],
                 limits: [300, 300, 300, 300, 300, 300, 300], gripper: "robotiq140"}]},
  sawyer: {file: "robots/sawyer/robot.xml", mount: 0.75, reach: 1.065, height: [0.45, 1.7],
           arms: [{hand: "right_hand", joints: Array.from({length: 7}, (_, i) => `right_j${i}`), home: [0, -1.18, 0, 2.18, 0, 0.57, 3.3161],
                   limits: [80, 80, 40, 40, 9, 9, 9], gripper: "rethink"}]},
  xarm7: {file: "robots/xarm7/robot.xml", mount: 0.9, reach: 0.79, height: [0.6, 1.5],
          arms: [{hand: "right_hand", joints: range7("joint"), home: [0, -0.247, 0, 0.909, 0, 1.156, 0], limits: [50, 50, 30, 30, 30, 20, 20], gripper: "robotiq85"}]},
  jaco: {file: "robots/jaco/robot.xml", mount: 0.85, reach: 0.87, height: [0.5, 1.6],
         arms: [{hand: "right_hand", joints: Array.from({length: 7}, (_, i) => `j2s7s300_joint_${i + 1}`), home: [3.192, 3.68, 0, 1.17, 0.05, 3.76, 3.142],
                 limits: [30, 30, 30, 30, 7, 7, 7], gripper: "robotiq85"}]},
  baxter: {file: "robots/baxter/robot.xml", mount: 0.9, reach: 1.24, height: [0.4, 1.7],
           arms: [
             {hand: "right_hand", joints: ["right_s0", "right_s1", "right_e0", "right_e1", "right_w0", "right_w1", "right_w2"], home: [0.403, -0.636, 0.114, 1.432, 0.735, 1.205, -0.269], limits: [50, 50, 50, 50, 15, 15, 15], gripper: "rethink"},
             {hand: "left_hand", joints: ["left_s0", "left_s1", "left_e0", "left_e1", "left_w0", "left_w1", "left_w2"], home: [-0.403, -0.636, -0.114, 1.432, -0.735, 1.205, 0.269], limits: [50, 50, 50, 50, 15, 15, 15], gripper: "rethink"},
           ]},
  tiago: {file: "robots/tiago/robot.xml", mount: 0.1, reach: 1.12, height: [0.4, 1.5], lock: {torso_lift_joint: 0.15, head_1_joint: 0, head_2_joint: -0.3},
          arms: [
            {hand: "right_hand", joints: Array.from({length: 6}, (_, i) => `arm_right_${i + 1}_joint`), home: [0.1, -0.8, 2.0, 1.6, -1.6, 0], limits: [40, 40, 20, 20, 5, 5], gripper: "panda"},
            {hand: "left_hand", joints: Array.from({length: 6}, (_, i) => `arm_left_${i + 1}_joint`), home: [0.1, -0.8, 2.0, 1.6, -1.6, 0], limits: [40, 40, 20, 20, 5, 5], gripper: "panda"},
          ]},
  // An asset-free 7-DoF arm with a parallel gripper, built from primitives (CI, web).
  procedural: {file: "procedural", mount: 0.85, reach: 0.82, height: [0.5, 1.55],
               arms: [{hand: "hand", joints: Array.from({length: 7}, (_, i) => `j${i + 1}`), home: [0, 0.3, 0, 1.8, 0, 1.04, 0],
                       limits: [80, 80, 60, 60, 20, 20, 20], gripper: "panda"}]},
  gr1: {file: "robots/gr1/robot.xml", mount: 0.95, reach: 0.615, height: [0.8, 1.5],
        lock: {torso_waist_yaw: 0, torso_waist_pitch: 0, torso_waist_roll: 0, head_yaw: 0, head_roll: 0, head_pitch: 0},
        drop: ["lower_body"],
        arms: [
          {hand: "right_hand_eef", joints: ["r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow_pitch", "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch"],
           home: [0, -0.1, 0, -1.4, 0, 0, 0], limits: [80, 80, 50, 50, 15, 15, 15], gripper: "fourier_right"},
          {hand: "left_hand_eefd", joints: ["l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw", "l_elbow_pitch", "l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch"],
           home: [0, 0.1, 0, -1.4, 0, 0, 0], limits: [80, 80, 50, 50, 15, 15, 15], gripper: "fourier_left"},
        ]},
};

/// Embodiments offered to tasks: a robot model, a base and optional companions.
export const EMBODIMENTS: Record<string, {robot: string; base: "fixed" | "holonomic"; arms: 1 | 2; class: string; dual?: boolean}> = {
  panda: {robot: "panda", base: "fixed", arms: 1, class: "fixed_arm"},
  ur5e: {robot: "ur5e", base: "fixed", arms: 1, class: "fixed_arm"},
  kinova3: {robot: "kinova3", base: "fixed", arms: 1, class: "fixed_arm"},
  iiwa: {robot: "iiwa", base: "fixed", arms: 1, class: "fixed_arm"},
  sawyer: {robot: "sawyer", base: "fixed", arms: 1, class: "fixed_arm"},
  xarm7: {robot: "xarm7", base: "fixed", arms: 1, class: "fixed_arm"},
  jaco: {robot: "jaco", base: "fixed", arms: 1, class: "fixed_arm"},
  mobile_panda: {robot: "panda", base: "holonomic", arms: 1, class: "mobile"},
  mobile_ur5e: {robot: "ur5e", base: "holonomic", arms: 1, class: "mobile"},
  mobile_kinova3: {robot: "kinova3", base: "holonomic", arms: 1, class: "mobile"},
  tiago: {robot: "tiago", base: "holonomic", arms: 2, class: "mobile_bimanual"},
  bimanual_panda: {robot: "panda", base: "fixed", arms: 2, class: "bimanual", dual: true},
  bimanual_ur5e: {robot: "ur5e", base: "fixed", arms: 2, class: "bimanual", dual: true},
  baxter: {robot: "baxter", base: "fixed", arms: 2, class: "bimanual"},
  gr1: {robot: "gr1", base: "holonomic", arms: 2, class: "humanoid"},
  procedural_arm: {robot: "procedural", base: "fixed", arms: 1, class: "fixed_arm"},
  procedural_mobile: {robot: "procedural", base: "holonomic", arms: 1, class: "mobile"},
  procedural_bimanual: {robot: "procedural", base: "fixed", arms: 2, class: "bimanual", dual: true},
};

/// (Panda arms use Franka's "ready" pose, hand high over the base, so the pedestal can
/// stand low in front of counters.)
/// The space the arms take in their home pose, measured from the compiled robots (robot
/// frame, metres): forward extent [x0, x1], lateral half width, and the lowest point
/// relative to the arm mount (pedestal top or mobile mount at the torso height).
export type HomeBox = {x0: number; x1: number; y: number; dz: number};
const HOME: Record<string, [number, number, number, number]> = {
  panda: [0.18, 0.42, 0.12, 0.44], ur5e: [0.15, 0.42, 0.13, 0.07], kinova3: [0.17, 0.6, 0.12, 0.33], iiwa: [0.19, 0.6, 0.24, -0.01],
  sawyer: [0.17, 0.55, 0.25, 0.1], xarm7: [0.25, 0.49, 0.12, 0.27], jaco: [0.28, 0.48, 0.11, 0.12], procedural_arm: [0.21, 0.5, 0.13, 0.17],
  mobile_panda: [0.15, 0.33, 0.11, 0.49], mobile_ur5e: [0.2, 0.36, 0.13, 0.08], mobile_kinova3: [0.16, 0.54, 0.12, 0.34],
  tiago: [0.16, 0.41, 0.78, 0.86], gr1: [0.16, 0.36, 0.33, 0.04], baxter: [0.15, 0.8, 0.58, -0.05],
  bimanual_panda: [0.16, 0.4, 0.33, 0.44], bimanual_ur5e: [0.22, 0.4, 0.31, 0.06],
};
function homeBox(name: string): HomeBox {
  const kind = EMBODIMENTS[name];
  // Unmeasured variants take their arm's values (wider for two arms side by side).
  const [x0, x1, y, dz] = HOME[name] ?? HOME[kind.robot === "procedural" ? "procedural_arm" : kind.robot] ?? [0.15, 0.6, 0.25, 0];
  return {x0, x1, y: kind.dual && !HOME[name] ? y + 0.18 : y, dz};
}

export type Arm = {prefix: string; site: string; joints: string[]; fingers: string[]; home: number[]; osc: string; poseControls: string[]; closure: string};

export type Embodiment = {
  name: string;
  class: string;
  base: "fixed" | "holonomic";
  arms: Arm[];
  footprint: [number, number];
  /// Horizontal reach from the base centre, the reachable height band, and the
  /// preferred distance from the base centre to the front of a work surface.
  envelope: {reach: number; height: [number, number]; standoff: number; shoulder: number; lift: number; home: HomeBox;
    /// Horizontal offsets of each arm's shoulder from the robot origin (robot frame).
    shoulders: [number, number][]};
  baseJoints: string[];
  render(): unknown;
  declare(options?: {noise?: number; keyboard?: boolean}): void;
  /// Planning targets: arms at home.
  targetHome(): void;
};

const find = (n: Node, pred: (n: Node) => boolean): Node | undefined => {
  if (pred(n)) return n;
  for (const c of n.children) { const r = find(c, pred); if (r) return r; }
  return undefined;
};
const findAll = (n: Node, pred: (n: Node) => boolean, out: Node[] = []): Node[] => {
  if (pred(n)) out.push(n);
  n.children.forEach(c => findAll(c, pred, out));
  return out;
};
/// `node` with `children` appended to the body named `name`.
function into(node: Node, name: string, children: unknown[]): Node {
  if (node.tag === "body" && node.attributes.name === name) return withChildren(node, [...node.children, ...children]) as Node;
  return withChildren(node, node.children.map(c => into(c, name, children))) as Node;
}
/// Drop bodies named in `names`, top-level sections in `sections`, and unnamed defaults
/// (spliced models must keep defaults in named classes).
function prune(node: Node, names: string[], sections: string[], top = true): Node {
  const children = node.children
    .filter(c => !(top && sections.includes(c.tag)))
    .filter(c => !(c.tag === "body" && names.includes(c.attributes.name)))
    .filter(c => c.tag !== "freejoint" && !(c.tag === "joint" && c.attributes.type === "free"))
    .filter(c => !((c.tag === "exclude" || c.tag === "pair") && (names.includes(c.attributes.body1) || names.includes(c.attributes.body2))))
    .filter(c => !(node.tag === "default" && top === false && c.tag !== "default" && !node.attributes.class))
    .map(c => prune(c, names, sections, false));
  return withChildren(node, children) as Node;
}

/// robosuite models reuse names across kinds (a mesh and a body both called "link0").
/// This compiler keeps one name table per scope, so give assets, geoms and equality
/// constraints kind-specific names and update every reference.
function disambiguate(node: Node): Node {
  // robosuite renders group 1 (visuals); its collision geoms are group 0.
  node = standardGroups(node, [1]);
  // Collision classes: robot geoms collide with the world but not with the robot itself
  // (contype 2, conaffinity 1; world geoms keep MuJoCo's defaults of 1/1).
  const classes = new Map<string, Record<string, string>>();
  const collect = (n: Node, inherited: Record<string, string>) => {
    if (n.tag !== "default") return;
    const geom = n.children.find(c => c.tag === "geom")?.attributes ?? {};
    const mine = {...inherited, ...geom};
    if (n.attributes.class) classes.set(n.attributes.class, mine);
    n.children.forEach(c => collect(c, mine));
  };
  node.children.filter(c => c.tag === "default").forEach(d => collect(d, {}));
  const PREFIX: Record<string, string> = {mesh: "mesh_", material: "mat_", texture: "tex_"};
  const REFS: Record<string, string> = {mesh: "mesh_", material: "mat_", texture: "tex_", geom1: "geom_", geom2: "geom_", body1: "b_", body2: "b_", targetbody: "b_"};
  const EQUALITY = ["connect", "weld", "joint", "tendon", "distance"];
  const walk = (n: Node, parent: string): Node => {
    const attributes: Record<string, string> = {...n.attributes};
    if (parent === "asset" && PREFIX[n.tag] && attributes.name) attributes.name = PREFIX[n.tag] + attributes.name;
    if (n.tag === "geom" && attributes.name) attributes.name = "geom_" + attributes.name;
    // robosuite's visualisation sites (grip cylinders, axes) stay hidden.
    if (n.tag === "site") { attributes.group = "5"; attributes.rgba = "0 0 0 0"; }
    if (n.tag === "geom" && parent !== "default") {
      const base = classes.get(attributes.class ?? "") ?? {};
      const contype = attributes.contype ?? base.contype ?? "1", conaffinity = attributes.conaffinity ?? base.conaffinity ?? "1";
      if (!(contype === "0" && conaffinity === "0")) { attributes.contype = "2"; attributes.conaffinity = "1"; }
    }
    if (n.tag === "body" && attributes.name) attributes.name = "b_" + attributes.name;
    if (parent === "equality" && EQUALITY.includes(n.tag) && attributes.name) attributes.name = "eq_" + attributes.name;
    // References (mesh= on geoms, texture= on materials, ...), but not a texture's own type fields.
    for (const [key, prefix] of Object.entries(REFS)) {
      if (attributes[key] === undefined || (parent === "asset" && n.tag === key)) continue;
      if (key === "texture" && n.tag !== "material") continue;
      attributes[key] = prefix + attributes[key];
    }
    const m = n as Node & {file?: string; line?: number};
    // Some models declare an asset twice; keep the first declaration.
    const seen = new Set<string>();
    const children = n.children.filter(c => {
      if (n.tag !== "asset" || !c.attributes.name) return true;
      const key = c.tag + ":" + c.attributes.name;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
    return {tag: n.tag, attributes, children: children.map(c => walk(c, n.tag)), file: m.file, line: m.line} as Node;
  };
  // Rebuild as elements, keeping each node's source file so relative asset paths resolve.
  return tree(walk(node, "")) as Node;
}

function damped(node: Node): Node {
  const walk = (n: Node): Node => {
    const m = n as Node & {file?: string; line?: number};
    const attributes = n.tag === "joint" && n.attributes.name
      ? {damping: "0.5", armature: "0.005", ...n.attributes} : n.attributes;
    return {tag: n.tag, attributes, children: n.children.map(walk), file: m.file, line: m.line} as Node;
  };
  return tree(walk(node)) as Node;
}

function gripper(name: GripperName, prefix: string): {tree: Node; fingers: [string, number, number][]; site: string} {
  const spec = GRIPPERS[name];
  let tree = load(ROBOSUITE + spec.file) as Node;
  let fingers = spec.fingers;
  if (!fingers.length) {
    // Hands: every hinge closes from the low end of its range to the high end.
    fingers = findAll(tree, n => n.tag === "joint" && !!n.attributes.name && !!n.attributes.range)
      .map(n => [n.attributes.name, ...n.attributes.range.split(/\s+/).map(Number)] as [string, number, number]);
  }
  tree = disambiguate(prune(tree, [], ["actuator", "sensor", "compiler", "keyframe", "visual", "statistic", "size"]));
  // Passive linkage joints without damping (Robotiq) chatter under the arm controller.
  tree = damped(tree);
  tree = rename(tree, prefix) as Node;
  return {tree, fingers: fingers.map(([j, a, b]) => [prefix + j, a, b]), site: prefix + "grip_site"};
}

/// Build an embodiment by name. `prefix` keeps several robots apart in one scene.
/// Pedestal heights a fixed arm may be mounted at (scenes choose one per task).
export const MOUNT_RANGE: [number, number] = [0.35, 1.1];
/// Mobile bases: arm base height at the lowest torso position, and the lift range.
const MOBILE_MOUNT = 0.42, LIFT = 0.7;

export function embodiment(name: string, prefix = "robot_", options: {mount?: number; torso?: number} = {}): Embodiment {
  const kind = EMBODIMENTS[name];
  if (!kind) throw new Error(`Unknown robot ${name}; choose from ${Object.keys(EMBODIMENTS).join(", ")}`);
  const spec = ROBOTS[kind.robot];
  const copies = kind.dual ? [prefix + "l_", prefix + "r_"] : [prefix];
  const arms: Arm[] = [];
  const models: unknown[] = [];
  const equalities: unknown[] = [];
  const locked: [string, number][] = [];
  const plugins: unknown[] = [];
  const actuators: unknown[] = [];

  copies.forEach((p, copy) => {
    const procedural = spec.file === "procedural" ? proceduralArm(p) : undefined;
    let tree = procedural ? procedural.tree : load(ROBOSUITE + spec.file) as Node;
    if (!procedural) {
      tree = disambiguate(prune(tree, spec.drop ?? [], ["actuator", "sensor", "keyframe", "compiler", "visual", "statistic", "size"]));
      tree = rename(tree, p) as Node;
    }
    spec.arms.forEach((arm, k) => {
      let g: {fingers: [string, number, number][]; site: string};
      if (procedural) {
        g = procedural.gripper;
      } else {
        const loaded = gripper(arm.gripper, `${p}g${k}_`);
        // The gripper is a nested model inside the hand body; its sections are hoisted.
        const nested = <mujoco><compiler angle="radian" autolimits="true"/>{loaded.tree.children}</mujoco>;
        tree = into(tree, p + "b_" + arm.hand, [nested]);
        g = loaded;
      }
      arms.push({
        prefix: `${p}a${k}_`, site: g.site, joints: arm.joints.map(j => p + j), fingers: g.fingers.map(f => f[0]),
        home: arm.home, osc: `${p}a${k}_osc`,
        poseControls: ["px", "py", "pz", "qw", "qx", "qy", "qz"].map(c => `${p}a${k}_command_${c}`), closure: `${p}a${k}_closure`,
      });
      const a = arms[arms.length - 1];
      const motors = a.joints.map(j => j + "_force");
      const fingerMotors = a.fingers.map(f => f + "_force");
      plugins.push(
        <plugin plugin="mujoco_world.osc">
          <instance name={a.osc}>
            <config key="joints" value={a.joints}/>
            <config key="outputs" value={motors}/>
            <config key="site" value={a.site}/>
            <config key="controls" value={a.poseControls}/>
            <config key="limits" value={arm.limits.join(" ")}/>
          </instance>
        </plugin>,
        <plugin plugin="mujoco_world.parallel_gripper">
          <instance name={`${a.prefix}gripper`}>
            <config key="joints" value={a.fingers}/>
            <config key="outputs" value={fingerMotors}/>
            <config key="controls" value={a.closure}/>
            <config key="ranges" value={g.fingers.map(([, o, c]) => `${o} ${c}`).join(" ")}/>
          </instance>
        </plugin>);
      actuators.push(
        ...a.poseControls.map(c => <plugin name={c} instance={a.osc} joint={a.joints[0]} gear={0}/>),
        <plugin name={a.closure} instance={`${a.prefix}gripper`} joint={a.fingers[0]} gear={0}/>,
        ...motors.map((m, i) => <plugin name={m} instance={a.osc} joint={a.joints[i]}/>),
        ...fingerMotors.map((m, i) => <plugin name={m} instance={`${a.prefix}gripper`} joint={a.fingers[i]}/>));
    });
    for (const [joint, value] of Object.entries(spec.lock ?? {})) {
      equalities.push(<joint joint1={p + joint} polycoef={[value, 0, 0, 0, 0]} solref={[0.005, 1]}/>);
      locked.push([p + joint, value]);
    }
    const offset = kind.dual ? (copy ? 0.32 : -0.32) : 0;
    const quat = kind.dual ? [Math.cos((copy ? -1 : 1) * 0.2), 0, 0, Math.sin((copy ? -1 : 1) * 0.2)] : [1, 0, 0, 0];
    models.push(<body name={`${p}model`} pos={[0, offset, 0]} quat={quat}>{tree.children.find(c => c.tag === "worldbody")?.children.filter(c => c.tag === "body")}</body>);
    models.push(<mujoco><compiler angle="radian" autolimits="true"/>{tree.children.filter(c => c.tag !== "worldbody")}</mujoco>);
  });

  const holonomic = kind.base === "holonomic";
  const baseJoints = holonomic ? ["x", "y", "yaw", "torso"].map(j => `${prefix}base_${j}`) : [];
  // Fixed single arms: the 11 cm pedestal (plus margin), so stations can be close to the
  // furniture the arm works at.
  // (Two-arm benches: the 0.2 m pedestal and the 0.84 m cross plate.)
  const footprint: [number, number] = holonomic ? [0.35, 0.3] : kind.dual ? [0.22, 0.45] : [0.14, 0.14];
  const mount = options.mount ?? spec.mount;
  const body = (
    <body name={`${prefix}root`}>
      {holonomic ? [
        <joint name={baseJoints[0]} type="slide" axis={[1, 0, 0]} damping={50} armature={5}/>,
        <joint name={baseJoints[1]} type="slide" axis={[0, 1, 0]} damping={50} armature={5}/>,
        <joint name={baseJoints[2]} type="hinge" axis={[0, 0, 1]} damping={50} armature={2}/>,
        <geom name={`${prefix}base_geom`} type="box" pos={[-0.05, 0, 0.17]} size={[0.32, 0.27, 0.15]} rgba={[0.25, 0.27, 0.3, 1]} mass={60} contype={2} conaffinity={1}/>,
        <geom type="cylinder" pos={[-0.05, 0, 0.012]} size={[0.06, 0.01]} rgba={[0.1, 0.1, 0.1, 1]} contype={0} conaffinity={0} group={1}/>,
        <camera name={`${prefix}base_cam`} pos={[0.3, 0, 0.35]} xyaxes={[0, -1, 0, 0.3, 0, 1]} fovy={75}/>,
        <body name={`${prefix}torso`} pos={[-0.12, 0, 0.32]}>
          <joint name={baseJoints[3]} type="slide" axis={[0, 0, 1]} range={[0, LIFT]} damping={200} armature={5}/>
          <geom type="box" pos={[0, 0, 0.25]} size={[0.08, 0.1, 0.27]} rgba={[0.3, 0.32, 0.36, 1]} mass={15} contype={2} conaffinity={1}/>
          <camera name={`${prefix}head_cam`} pos={[0.05, 0, 0.75]} xyaxes={[0, -1, 0, 0.5, 0, 0.85]} fovy={65}/>
          <body name={`${prefix}mount`} pos={[0.06, 0, MOBILE_MOUNT - 0.32]}>{models}</body>
        </body>,
      ] : [
        <geom name={`${prefix}pedestal`} type="cylinder" pos={[-0.02, 0, (mount - 0.02) / 2]} size={[kind.dual ? 0.2 : 0.11, (mount - 0.02) / 2]} rgba={[0.22, 0.22, 0.24, 1]} contype={2} conaffinity={1}/>,
        kind.dual ? <geom type="box" pos={[-0.05, 0, mount - 0.03]} size={[0.12, 0.42, 0.03]} rgba={[0.22, 0.22, 0.24, 1]} contype={2} conaffinity={1}/> : null,
        <camera name={`${prefix}head_cam`} pos={[-0.5, 0, mount + 0.85]} xyaxes={[0, -1, 0, 0.75, 0, 0.66]} fovy={70}/>,
        <body name={`${prefix}mount`} pos={[0, 0, mount]}>{models}</body>,
      ]}
    </body>
  );
  const servos = holonomic ? [
    <position name={`${prefix}base_x_target`} joint={baseJoints[0]} kp={8000} kv={1500} forcerange={[-1500, 1500]}/>,
    <position name={`${prefix}base_y_target`} joint={baseJoints[1]} kp={8000} kv={1500} forcerange={[-1500, 1500]}/>,
    <position name={`${prefix}base_yaw_target`} joint={baseJoints[2]} kp={3000} kv={600} forcerange={[-800, 800]}/>,
    <position name={`${prefix}torso_target`} joint={baseJoints[3]} kp={20000} kv={3000} ctrlrange={[0, LIFT]} forcerange={[-3000, 3000]}/>,
  ] : [];

  return {
    name, class: kind.class, base: kind.base, arms, footprint, baseJoints,
    envelope: {reach: spec.reach + (holonomic ? 0.05 : 0), height: spec.height, standoff: holonomic ? 0.2 : 0.04,
               shoulder: (holonomic ? MOBILE_MOUNT : mount) + 0.3, lift: holonomic ? LIFT : 0, home: homeBox(name),
               shoulders: kind.dual ? [[0, 0.32], [0, -0.32]] : name === "baxter" ? [[0.06, 0.26], [0.06, -0.26]] : [[0, 0]]},
    render: () => (
      <mujoco>
        <compiler angle="radian" autolimits="true"/>
        <extension>{plugins}</extension>
        <worldbody>{body}</worldbody>
        {equalities.length ? <equality>{equalities}</equality> : null}
        <actuator>{actuators}{servos}</actuator>
      </mujoco>
    ),
    declare({noise = 0.02, keyboard = false} = {}) {
      for (const [joint, value] of locked) task.initial(joint, value);
      if (holonomic && options.torso) task.initial(baseJoints[3], options.torso);
      for (const a of arms) {
        a.home.forEach((v, i) => task.initial(a.joints[i], noise > 0 ? dist.normal(v, noise) : v));
        task.controls([...a.poseControls, a.closure], [
          ...[0, 1, 2].map(i => e.index(e.pos("site", a.site), i)),
          ...[0, 1, 2, 3].map(i => e.index(e.quat("site", a.site), i)),
          -1,
        ], {instance: a.osc, joints: a.joints});
      }
      if (holonomic) {
        task.controls(["x", "y", "yaw", "torso"].map(j => `${prefix}${j === "torso" ? "torso" : "base_" + j}_target`),
                      baseJoints.map(j => e.qpos(j)));
      }
      arms.forEach((a, k) => {
        task.observe(`robot_arm${k}_eef_pos`, e.pos("site", a.site));
        task.observe(`robot_arm${k}_eef_quat`, e.quat("site", a.site));
        task.observe(`robot_arm${k}_joint_pos`, a.joints.map(j => e.qpos(j)));
        task.observe(`robot_arm${k}_gripper_qpos`, a.fingers.slice(0, 2).map(j => e.qpos(j)));
      });
      if (holonomic) task.observe("robot_base_qpos", baseJoints.map(j => e.qpos(j)));
      if (keyboard && arms[0]) armKeyboard(arms[0]);
    },
    targetHome() {
      for (const a of arms) a.home.forEach((v, i) => task.target(a.joints[i], v));
    },
  };
}

/// The procedural arm: alternating yaw/pitch joints like a 7-DoF collaborative arm,
/// capsule links, and a two-finger slide gripper with its grip site between the pads.
function proceduralArm(p: string): {tree: Node; gripper: {fingers: [string, number, number][]; site: string}} {
  const grey = [0.82, 0.83, 0.85, 1], dark = [0.2, 0.21, 0.23, 1];
  const geom = (from: number[], to: number[], r: number, rgba = grey, mass = 1.5) =>
    <geom type="capsule" fromto={[...from, ...to]} size={r} rgba={rgba} mass={mass} contype={2} conaffinity={1}/>;
  const joint = (n: number, axis: number[], range: number[]) =>
    <joint name={`${p}j${n}`} type="hinge" axis={axis} range={range} damping={0.5} armature={0.1} frictionloss={0.05}/>;
  const Z = [0, 0, 1], Y = [0, 1, 0], PI = 2.9;
  const fingers: [string, number, number][] = [[`${p}finger_l`, 0.04, 0], [`${p}finger_r`, -0.04, 0]];
  const tree = (
    <mujoco>
      <worldbody>
        <body name={`${p}b_link0`}>
          {geom([0, 0, 0], [0, 0, 0.1], 0.07, dark, 4)}
          <body name={`${p}b_link1`} pos={[0, 0, 0.12]}>{joint(1, Z, [-PI, PI])}{geom([0, 0, 0], [0, 0, 0.1], 0.06, grey, 3)}
            <body name={`${p}b_link2`} pos={[0, 0, 0.1]}>{joint(2, Y, [-1.8, 1.8])}{geom([0, 0, 0], [0, 0, 0.18], 0.055, grey, 3)}
              <body name={`${p}b_link3`} pos={[0, 0, 0.18]}>{joint(3, Z, [-PI, PI])}{geom([0, 0, 0], [0, 0, 0.17], 0.05, grey, 2.5)}
                <body name={`${p}b_link4`} pos={[0, 0, 0.17]}>{joint(4, Y, [-0.1, 3.0])}{geom([0, 0, 0], [0, 0, 0.18], 0.045, grey, 2)}
                  <body name={`${p}b_link5`} pos={[0, 0, 0.18]}>{joint(5, Z, [-PI, PI])}{geom([0, 0, 0], [0, 0, 0.17], 0.04, grey, 1.5)}
                    <body name={`${p}b_link6`} pos={[0, 0, 0.17]}>{joint(6, Y, [-0.1, 3.6])}{geom([0, 0, 0], [0, 0, 0.06], 0.04, dark, 1)}
                      <body name={`${p}b_link7`} pos={[0, 0, 0.06]}>{joint(7, Z, [-PI, PI])}{geom([0, 0, 0], [0, 0, 0.04], 0.035, dark, 0.6)}
                        <body name={`${p}b_hand`} pos={[0, 0, 0.05]}>
                          <geom type="box" size={[0.03, 0.08, 0.02]} rgba={dark} mass={0.5} contype={2} conaffinity={1}/>
                          <camera name={`${p}eye_in_hand`} pos={[0.06, 0, 0]} xyaxes={[0, -1, 0, 1, 0, 0]} fovy={75}/>
                          {fingers.map(([name], i) => (
                            <body name={`${name}_body`} pos={[0, 0, 0.065]}>
                              <joint name={name} type="slide" axis={[0, i ? -1 : 1, 0]} range={[0, 0.04]} damping={20} armature={0.5}/>
                              <geom type="box" pos={[0, i ? -0.012 : 0.012, 0]} size={[0.01, 0.006, 0.045]} rgba={grey} mass={0.1} friction={[1.5, 0.01, 0.001]} contype={2} conaffinity={1}/>
                            </body>
                          ))}
                          <site name={`${p}grip_site`} pos={[0, 0, 0.1]} size={[0.01]} group={5} rgba={[0, 0, 0, 0]}/>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
  ) as unknown as Node;
  // The right finger slides along -y, so its joint coordinate grows as it opens too.
  return {tree, gripper: {fingers: [[fingers[0][0], 0.04, 0], [fingers[1][0], 0.04, 0]], site: `${p}grip_site`}};
}

function armKeyboard(a: Arm) {
  const t = [["ArrowLeft", "Move −X", 0, -0.15], ["ArrowRight", "Move +X", 0, 0.15], ["ArrowDown", "Move −Y", 1, -0.15],
             ["ArrowUp", "Move +Y", 1, 0.15], ["KeyS", "Move −Z", 2, -0.15], ["KeyW", "Move +Z", 2, 0.15]] as const;
  task.keyboard([
    ...t.map(([code, label, i, rate]) => ({code, label, command: {type: "increment" as const, control: a.poseControls[i], rate}})),
    {code: "KeyR", label: "Open gripper", command: {type: "set" as const, control: a.closure, value: -1}},
    {code: "KeyF", label: "Close gripper", command: {type: "set" as const, control: a.closure, value: 1}},
  ]);
}

export {update};
