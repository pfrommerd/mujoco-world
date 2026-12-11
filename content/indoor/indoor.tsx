// Indoor manipulation benchmark: procedurally generated homes and offices, 300 tasks,
// any supported robot. See CONTENT_PLAN.md and content/indoor/README.md.
//
// The compile seed picks the world (floorplan, furniture, materials, objects, robot
// station); the reset seed picks the episode (object jitter, articulation noise, arm
// noise). Parameters:
//   task     task id ("K055") or name ("load_plate_dishwasher")
//   robot    embodiment (panda, ur5e, kinova3, iiwa, sawyer, xarm7, jaco, mobile_panda,
//            mobile_ur5e, mobile_kinova3, tiago, bimanual_panda, bimanual_ur5e, baxter, gr1)
//   house    any | studio | apartment1-3 | house | office_suite | loft | room:<type>
//   style    any | modern | farmhouse | industrial | midcentury | scandinavian | rental | traditional | coastal | bold
//   clutter  0-3 distractor density
//   assets   full | procedural (procedural objects and builtin textures only; no downloads)
import {task, e} from "mjcf";
import {Rand} from "./lib/rand.ts";
import {render, describe} from "./scene.tsx";
import {bind} from "./tasks/bind.ts";
import {compileTask, instructions} from "./tasks/compile.ts";
import {findTask} from "./tasks/registry.ts";
import {embodiment, EMBODIMENTS} from "@robots/embodiment";
import {yawQuat, r4, values} from "./lib/math.ts";
import {Fixture} from "./lib/fixture.ts";

export const parameters = {
  task: {type: "string", default: "K005"},
  robot: {type: "string", default: "panda"},
  house: {type: "string", default: "any"},
  style: {type: "string", default: "any"},
  clutter: {type: "number", default: 1},
  assets: {type: "string", default: "full"},
};

type Props = {task: string; robot: string; house: string; style: string; clutter: number; assets: string};

const STEP = 0.002;
const SECONDS = {atomic: 40, composite: 90, long: 240};

export default function Indoor({props}: {props: Props}) {
  const def = findTask(props.task);
  const robot = embodiment(props.robot);
  const kind = EMBODIMENTS[props.robot];
  // A pair that can never work is an error naming it incompatible (validation reports it
  // as such rather than as an invalid world).
  if (!kind) throw new Error(`Unknown robot ${props.robot}`);
  if ((def.arms ?? 1) > kind.arms) throw new Error(`Task ${def.id} is incompatible with ${props.robot}: needs ${def.arms} arms, ${props.robot} has ${kind.arms}`);
  // Room- and house-scale tasks need a base that moves (CONTENT_PLAN §3.11).
  if ((def.reach ?? "station") !== "station" && kind.base === "fixed") throw new Error(`Task ${def.id} is incompatible with ${props.robot}: it needs ${def.reach}-scale reach and ${props.robot} has a fixed base`);
  const procedural = props.assets === "procedural";
  // Single-room scenes for station tasks unless a house was asked for explicitly.
  const b = bind(def, {
    house: props.house, style: props.style, clutter: props.clutter, robot,
    policy: procedural ? {sources: ["procedural"]} : {sources: ["simready", "robocasa", "procedural"]},
    images: procedural ? false : undefined,
  });
  // A fixed arm that cannot reach the task from any station in this home gets no world:
  // the generator says so instead of returning one that cannot be solved.
  if (!b.reach.ok) throw new Error(`Task ${def.id} is out of reach for ${props.robot} in this home: ${b.reach.limit} is ${b.reach.worst} m beyond its reach`);
  // Rebuild the robot at the pedestal height (or torso height) the station chose.
  const placed = embodiment(props.robot, "robot_", {mount: b.robot.mount, torso: b.robot.torso});
  const rand = Rand.stage("task");
  const compiled = compileTask(b, rand.fork("compile"));
  const texts = instructions(def, b, rand.fork("instructions"));
  task.instruction(texts);

  // Episode randomisation: object jitter, articulation noise, arm noise.
  for (const o of b.scene.objects) {
    const p = b.poses.get(o.id);
    if (p && !p.pos.every(Number.isFinite)) throw new Error(`Task ${def.id}: pose of ${o.id} is not finite`);
    if (!p || !(p.jitter > 0)) continue;
    task.initial(o.joint, e.add(p.pos[0], e.uniform(-p.jitter, p.jitter)), 0);
    task.initial(o.joint, e.add(p.pos[1], e.uniform(-p.jitter, p.jitter)), 1);
  }
  for (const [joint, value] of Object.entries(b.q0)) {
    if (!Number.isFinite(value)) throw new Error(`Task ${def.id}: initial value of ${joint} is not finite`);
    task.initial(joint, value);
  }
  placed.declare({noise: 0.02});
  placed.targetHome();
  // Observations: task objects and articulations.
  for (const os of Object.values(b.objects)) for (const o of os) {
    task.observe(`${o.id}_pos`, e.pos("body", o.part.name));
    task.observe(`${o.id}_quat`, e.quat("body", o.part.name));
  }
  const artJoints = new Set<string>();
  for (const refs of Object.values(b.arts)) refs.forEach(a => artJoints.add(a.art.name));
  for (const refs of Object.values(b.controls)) refs.forEach(c => artJoints.add(c.art.name));
  if (artJoints.size) task.observe("articulations", values(artJoints).map(j => e.qpos(j)));

  const seconds = def.horizon ?? SECONDS[def.tier ?? "atomic"];
  task.horizon(Math.round(seconds / STEP));
  task.settle(150);
  task.camera(`robot_head_cam`);
  task.image(256, 256);
  task.controller(kind.class);
  const roles = {
    fixtures: Object.fromEntries(Object.entries(b.fixtures).map(([k, f]) => [k, f.id])),
    objects: Object.fromEntries(Object.entries(b.objects).map(([k, os]) => [k, os.map(o => ({body: o.part.name, category: o.category, source: o.source}))])),
    regions: Object.fromEntries(Object.entries(b.regions).map(([k, rs]) => [k, rs.map(r => r.region.name)])),
    arts: Object.fromEntries(Object.entries(b.arts).map(([k, as]) => [k, as.map(a => a.art.name)])),
    controls: Object.fromEntries(Object.entries(b.controls).map(([k, cs]) => [k, cs.map(c => c.control.name)])),
    rooms: Object.fromEntries(Object.entries(b.rooms).map(([k, r]) => [k, r.id])),
  };
  const meta = {
    id: def.id, name: def.name, family: def.family, tier: def.tier, reach: def.reach, arms: def.arms, tags: def.tags,
    provenance: def.provenance, robot: props.robot, robot_class: kind.class, archetype: b.scene.program.archetype,
    style: b.scene.look.style.name, rooms: b.scene.plan.rooms.length, reachable: b.reach.ok, reach_excess: b.reach.worst, reach_limit: b.reach.limit, bind_attempt: b.attempt, bind_failures: b.failures,
    teleportable: compiled.teleportable, subgoals: compiled.subgoals.map(s => s[0]), assets: props.assets,
    objects: b.scene.objects.length, fixtures: b.scene.fixtures.length, roles,
  };
  task.meta(meta);

  b.scene.extra.push(
    <body name="robot_station" pos={b.robot.pos} quat={yawQuat(b.robot.yaw).map(r4)}>{placed.render()}</body>,
    // A fixed overview camera above and just behind the robot, looking at the task.
    <camera name="overview" pos={[r4(b.robot.pos[0] - Math.cos(b.robot.yaw) * 0.6), r4(b.robot.pos[1] - Math.sin(b.robot.yaw) * 0.6), r4(Math.min(2.3, b.scene.plan.rooms[0].height - 0.1))]}
            xyaxes={[r4(Math.sin(b.robot.yaw)), r4(-Math.cos(b.robot.yaw)), 0, r4(Math.cos(b.robot.yaw) * 0.7), r4(Math.sin(b.robot.yaw) * 0.7), 0.71]} fovy={75}/>,
  );
  const info = describe(b.scene, {task: meta, instructions: texts, robot: {name: props.robot, pos: b.robot.pos, yaw: b.robot.yaw, room: b.robot.room}});
  void Fixture;
  return render(b.scene, `indoor_${def.id}`, info);
}
