// The robomimic benchmark tasks (robosuite v1.5 scenes driven by the shared Panda):
// lift, can, square, tool_hang and transport. Observations follow robomimic's
// low-dimensional keys; success, resets and planning targets follow robosuite.
import {task, e} from "mjcf";
import {
  type Expr, type MjcfElement, canonical, eef, find, children, lagged, notReaching, numbers, place, relative, robosuite,
  rootFrame, rotate, qmul, xyzw,
} from "./scene.tsx";

export const parameters = {
  task: {type: "string", default: "lift"},
};

const collides = (g: MjcfElement) => !(g.attributes.contype === "0" && g.attributes.conaffinity === "0");
const boxes = (body: MjcfElement) => children(body, "geom").filter(g => g.attributes.type === "box" && collides(g));
const HANG = [Math.SQRT1_2, 0, Math.SQRT1_2, 0];  // a quarter turn about y

function lift() {
  const {scene, home} = robosuite("lift");
  place("cube_joint0", {x: [-0.03, 0.03], y: [-0.03, 0.03]});
  const cube = e.pos("body", "cube_main");
  task.observe("object", [cube, xyzw(e.quat("body", "cube_main")), e.sub(cube, eef("robot0_").pos)]);
  task.success(e.gt(e.index(cube, 2), 0.84));  // table top 0.8, lifted 0.04 above
  task.target("cube_joint0", 0.90, 2);
  home();
  return scene;
}

// [obj_to_eef_pos, obj_to_eef_quat, obj_pos, obj_quat] of PickPlace and NutAssembly.
function observeObject(body: string) {
  const [previous] = lagged([["body", body]]);
  task.observe("object", [...relative(previous), e.pos("body", body), xyzw(e.quat("body", body))]);
}

function can() {
  const {scene, home, archive} = robosuite("can");
  place("Can_joint0", {x: [-0.02, 0.22], y: [-0.42, -0.08]});
  observeObject("Can_main");
  const pos = e.pos("body", "Can_main");
  // The can's quadrant of bin2: x, y at least the bin centre's.
  const bin = find(archive, "body", "bin2");
  const [bx, by, bz] = numbers(bin, "pos");
  const xy = e.index(pos, [0, 1]);
  const z = e.index(pos, 2);
  const inBin = e.and(
    e.and(e.all(e.lt([bx, by], xy)), e.all(e.lt(xy, [bx + 0.39 / 2, by + 0.49 / 2]))),
    e.and(e.lt(bz, z), e.lt(z, bz + 0.1)));
  task.success(e.and(inBin, notReaching(pos)));
  // Target: on bin2's floor at the quadrant's centre.
  const [cx, cy] = [bx + 0.39 / 4, by + 0.49 / 4];
  const top = Math.max(...boxes(bin).filter(g => {
    const [gx, gy] = numbers(g, "pos", [0, 0, 0]);
    const [sx, sy] = numbers(g, "size");
    return Math.abs(cx - bx - gx) <= sx && Math.abs(cy - by - gy) <= sy;
  }).map(g => bz + numbers(g, "pos", [0, 0, 0])[2] + numbers(g, "size")[2]));
  task.target("Can_joint0", [cx, cy, e.add(top + 1e-4, e.bottom("Can_main")), 1, 0, 0, 0]);
  home();
  return scene;
}

function square() {
  const {scene, home, archive} = robosuite("square");
  place("SquareNut_joint0", {x: [-0.115, -0.11], y: [0.11, 0.225]});
  observeObject("SquareNut_main");
  const pos = e.pos("body", "SquareNut_main");
  const peg = e.pos("body", "peg1");
  const onPeg = e.and(
    e.all(e.lt(e.abs(e.sub(e.index(pos, [0, 1]), e.index(peg, [0, 1]))), 0.03)),
    e.lt(e.index(pos, 2), 0.87));  // table top 0.82, within 0.05 above
  task.success(e.and(onPeg, notReaching(pos)));
  // Target: on peg1, resting on the table.
  const table = find(archive, "body", "table");
  const floor = Math.max(...boxes(table).map(g =>
    numbers(table, "pos")[2] + numbers(g, "pos", [0, 0, 0])[2] + numbers(g, "size")[2]));
  const [px, py] = numbers(find(archive, "body", "peg1"), "pos");
  task.target("SquareNut_joint0", [px, py, e.add(floor + 1e-4, e.bottom("SquareNut_main")), 1, 0, 0, 0]);
  home();
  return scene;
}

const site = (name: string) => e.pos("site", name);
const geom = (name: string) => e.pos("geom", name);
const unit = (v: Expr) => e.unit(v);

function frameAssembled() {
  const base = geom("stand_base");
  const shaft = unit(e.sub(site("stand_mount_site"), base));
  const vertical = e.lt(e.abs(e.arccos(e.index(shaft, 2))), Math.PI / 18);
  const close = e.lt(e.norm(e.sub(site("frame_tip_site"), base)), 0.05);
  const end = site("frame_mount_site");
  const hook = unit(e.sub(site("frame_intersection_site"), end));
  const wall = (i: number) => e.cross(e.sub(geom(`stand_wall${i}`), end), hook);
  const between = e.and(e.lt(e.dot(wall(0), wall(2)), 0), e.lt(e.dot(wall(1), wall(3)), 0));
  return e.and(e.and(vertical, close), between);
}

function toolOnFrame() {
  const fingers = ["finger1_collision", "finger1_pad_collision", "finger2_collision", "finger2_pad_collision"]
    .map(g => "robot0_gripper_right_" + g);
  const holes = Array.from({length: 8}, (_, i) => `tool_hole1_hc_${i}`);
  const tool = [...holes, ...Array.from({length: 8}, (_, i) => `tool_hole2_hc_${i}`), "tool_handle_g0", "tool_grip_g0"];
  const touched = e.sampled_contact(fingers, tool, 0);
  const hung = e.sampled_contact(holes, ["frame_horizontal_frame"]);
  const end = site("frame_hang_site");
  const hook = e.sub(site("frame_intersection_site"), end);
  const length = e.norm(hook);
  const direction = e.div(hook, length);
  const hole = e.sub(site("tool_hole1_center"), end);
  const along = e.dot(hole, direction);
  const close = e.lt(e.norm(e.sub(hole, e.mul(along, direction))), 2.1 / 200 - 0.75 / 100 / 2);
  const ring = (i: number) => e.cross(e.sub(geom(`tool_hole1_hc_${i}`), end), direction);
  const between = e.lt(e.dot(ring(0), ring(4)), 0);
  const fraction = e.div(along, length);
  const inserted = e.and(e.gt(fraction, 0.05), e.lt(fraction, 1));
  return [e.not(touched), hung, close, between, inserted].reduce((a, b) => e.and(a, b));
}

function toolHang() {
  const {scene, home, archive, initial} = robosuite("tool_hang");
  place("frame_joint0", {
    x: [-0.06, -0.02], y: [-0.26, -0.22], axis: "y",
    rotation: [-Math.PI / 2 + Math.PI / 6 - Math.PI / 18, -Math.PI / 2 + Math.PI / 6 + Math.PI / 18],
    quats: [[-0.5, -0.5, 0.5, 0.5]],  // HookFrame.init_quat
  });
  place("tool_joint0", {
    x: [0.02, 0.06], y: [-0.22, -0.18],
    rotation: [-Math.PI / 2 - Math.PI / 9 - Math.PI / 18, -Math.PI / 2 - Math.PI / 9 + Math.PI / 18],
  });
  const frames = [["geom", "stand_base"], ["site", "frame_intersection_site"], ["body", "tool_root"]];
  const previous = lagged(frames);
  const assembled = frameAssembled();
  const hung = toolOnFrame();
  task.observe("object", [
    ...frames.flatMap(([kind, name], i) =>
      [...relative(previous[i]), e.pos(kind, name), canonical(e.quat(kind, name))]),
    e.float(assembled), e.float(hung),
  ]);
  task.success(e.and(assembled, hung));
  // Target: the frame inserted in the (fixed) stand, the tool hung on the frame.
  const stand = initial("stand_joint0");
  const [pos, quat] = [stand.slice(0, 3), stand.slice(3)];
  const place3 = (offset: number[], q = quat) => rotate(q, offset).map((x, i) => x + pos[i]);
  const local = (tag: string, name: string) => rootFrame(archive, tag, name).pos;
  const base = local("geom", "stand_base");
  const baseHalf = numbers(find(archive, "geom", "stand_base"), "size")[2];
  const guide = [0, 1, 2].map(k => [0, 1, 2, 3].reduce((s, i) => s + local("geom", `stand_wall${i}`)[k], 0) / 4);
  const tip = local("site", "frame_tip_site");
  const frame = place3([guide[0] - tip[0], guide[1] - tip[1], base[2] + baseHalf + 1e-4 - tip[2]]);
  task.target("stand_joint0", stand);
  task.target("frame_joint0", [...frame, ...quat]);
  const end = local("site", "frame_hang_site");
  const intersection = local("site", "frame_intersection_site");
  const hole = end.map((x, k) => x + 0.55 * (intersection[k] - x));
  const ring = find(archive, "geom", "tool_hole1_hc_0");
  const bar = find(archive, "geom", "frame_horizontal_frame");
  hole[2] -= Math.abs(numbers(ring, "pos")[0]) - numbers(ring, "size")[0] - numbers(bar, "size")[2];
  const toolHole = rotate(HANG, local("site", "tool_hole1_center"));
  const tool = rotate(quat, hole.map((x, k) => x - toolHole[k])).map((x, k) => x + frame[k]);
  task.target("tool_joint0", [...tool, ...qmul(quat, HANG)]);
  home();
  return scene;
}

function transport() {
  const {scene, home, archive} = robosuite("transport");
  const start = place("transport_start_bin_joint0", {x: [0.195, 0.205], y: [-0.455, -0.445], rotation: [0, 0]});
  place("transport_start_bin_lid_joint0", {rotation: [0, 0], follow: start});
  place("payload_joint0", {
    rotation: [Math.PI / 2 - Math.PI / 6, Math.PI / 2 + Math.PI / 6], axis: "y", follow: start,
    quats: [[0.5, -0.5, 0.5, -0.5], [-0.5, -0.5, -0.5, -0.5]],  // Hammer.init_quat: head either way
  });
  const goal = place("transport_target_bin_joint0", {x: [-0.205, -0.195], y: [0.445, 0.455], rotation: [0, 0]});
  place("trash_joint0", {rotation: [-0.3 * Math.PI, 0.3 * Math.PI], follow: goal});
  place("transport_trash_bin_joint0", {x: [0.195, 0.205], y: [0.445, 0.455], rotation: [0, 0]});
  const payloadGeoms = ["handle", "head", "neck", "face", "claw"].map(g => `payload_${g}`);
  const delivered = e.sampled_contact(["transport_target_bin_base"], payloadGeoms);
  const binned = e.sampled_contact(["transport_trash_bin_base"], ["trash_g0"]);
  const [payload, trash] = [e.pos("body", "payload_root"), e.pos("body", "trash_main")];
  const lid = geom("transport_start_bin_lid_handle");
  task.observe("object", [
    payload, canonical(e.quat("body", "payload_root")),
    trash, canonical(e.quat("body", "trash_main")),
    lid, canonical(e.quat("geom", "transport_start_bin_lid_handle")),
    geom("transport_target_bin_base"), geom("transport_trash_bin_base"),
    e.float(delivered), e.float(binned),
    e.sub(payload, eef("robot0_").pos), e.sub(lid, eef("robot0_").pos),
    e.sub(payload, eef("robot1_").pos), e.sub(trash, eef("robot1_").pos),
  ]);
  task.success(e.and(delivered, binned));
  // Targets: the payload and the trash resting on their bins' floors.
  for (const [joint, root, bin, base, quat] of [
    ["payload_joint0", "payload_root", "transport_target_bin_joint0", "transport_target_bin_base", HANG],
    ["trash_joint0", "trash_main", "transport_trash_bin_joint0", "transport_trash_bin_base", [1, 0, 0, 0]],
  ] as const) {
    const floor = find(archive, "geom", base);
    const [x, y, z] = numbers(floor, "pos", [0, 0, 0]);
    const local = [x, y, e.add(z + numbers(floor, "size")[2], e.bottom(root, quat))];
    const binPose = e.qpos(bin);
    const binQuat = e.index(binPose, [3, 4, 5, 6]);
    task.target(joint, [e.add(e.index(binPose, [0, 1, 2]), e.rotate(binQuat, local)), e.qmul(binQuat, quat)]);
  }
  home();
  return scene;
}

const TASKS = {lift, can, square, tool_hang: toolHang, transport};

export default function Robomimic({props: {task: name}}: {props: {task: string}}) {
  if (!Object.hasOwn(TASKS, name)) throw new Error(`unknown robomimic task ${name}; choose one of ${Object.keys(TASKS)}`);
  return TASKS[name as keyof typeof TASKS]();
}
