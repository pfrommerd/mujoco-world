// Task binding: generate a scene that can host the task, resolve its roles to fixtures,
// regions, articulations, controls, rooms and objects, place objects from the initial
// conditions, add clutter, and choose the robot's station.
import {Rand} from "../lib/rand.ts";
import {Fixture, Control} from "../lib/fixture.ts";
import {Region, Articulation, Part} from "../lib/part.tsx";
import {Obj} from "../objects/object.ts";
import {makeObject, categories, tagsOf, hasProcedural, SourcePolicy} from "../objects/catalog.ts";
import {generate, Scene} from "../scene.tsx";
import {KINDS} from "../fixtures/index.ts";
import {hostUse} from "../place/furnish.ts";
import {Room} from "../plan/floorplan.ts";
import {RoomLayout} from "../place/layout.ts";
import {compose, Pose, qrot, rot2, yawQuat, qmul, Q, V3, r4, overlaps, Rect, contains, corners, values} from "../lib/math.ts";
import {TaskDef, Pred, ObjectRole, RegionRole, ArtRole, ControlRole} from "./dsl.ts";
import {Embodiment, HomeBox, MOUNT_RANGE} from "@robots/embodiment";

export type Owner = Fixture | Obj;
export type RegionRef = {owner: Owner; key: string; region: Region};
export type ArtRef = {owner: Owner; key: string; art: Articulation};
export type CtlRef = {owner: Fixture; key: string; control: Control; art: Articulation};

export type Bound = {
  def: TaskDef;
  scene: Scene;
  fixtures: Record<string, Fixture>;
  objects: Record<string, Obj[]>;
  regions: Record<string, RegionRef[]>;
  /// Every region matching a region role's query (fallbacks when the chosen one is full).
  candidates: Record<string, RegionRef[]>;
  /// Every matching articulation and control per single-choice role.
  artCandidates: Record<string, ArtRef[]>;
  ctlCandidates: Record<string, CtlRef[]>;
  arts: Record<string, ArtRef[]>;
  controls: Record<string, CtlRef[]>;
  rooms: Record<string, Room>;
  /// Initial joint values (articulations set by `init`).
  q0: Record<string, number>;
  /// Joints whose initial value may be jittered at reset (nothing rests on them).
  jitter: Set<string>;
  /// Placed object poses: body position and yaw, plus reset jitter bound.
  poses: Map<string, {pos: V3; quat: Q; jitter: number}>;
  distractors: Obj[];
  heavy: Obj[];
  /// Footprints taken by initial placements, per region (goal placements avoid them).
  occupancy: Map<string, Rect[]>;
  robot: {pos: V3; yaw: number; room: string; mount?: number; torso?: number;
    /// Lowest pedestal height that clears the objects placed under the arm's home pose.
    minMount?: number};
  /// The space the arm takes in its home pose (robot frame).
  home: HomeBox;
  mobile: boolean;
  /// The staging table added beside a fixed arm (false: none fits).
  staging?: Fixture | false;
  anchor?: Fixture;
  reach: {ok: boolean; worst: number; points: number; limit?: string};
  /// Scene attempts the binding needed, and why earlier ones failed (diagnostics).
  attempt?: number;
  failures?: string[];
};

export type BindOptions = {house: string; style: string; clutter: number; robot: Embodiment; policy: SourcePolicy; images?: boolean};

const BLANK_ROOMS = ["door", "window", "light_switch"];

export class BindError extends Error {}

/// Generate and bind, retrying with fresh scene streams when a role cannot be met.
export function bind(def: TaskDef, options: BindOptions): Bound {
  let last: unknown;
  const failures: string[] = [];
  for (let attempt = 0; attempt < ATTEMPTS; attempt++) {
    try {
      const b = tryBind(def, options, attempt);
      b.attempt = attempt;
      b.failures = failures;
      return b;
    } catch (error) {
      if (!(error instanceof BindError)) throw error;
      last = error;
      failures.push((error as Error).message);
    }
  }
  throw new Error(`Task ${def.id}: could not generate a scene satisfying its roles: ${(last as Error).message}`);
}

const ATTEMPTS = 8;

/// Gap kept between the arm's home pose and anything under it (grippers settle a little
/// after reset).
const ARM_CLEARANCE = 0.05;

/// Categories whose procedural builders can be sized to nest in a host (`fitRadius`).
const NESTING = ["bowl", "cup", "glass"];

// Role matching, shared by binding and by the checks that pick fixtures and objects able
// to serve every role that refers to them.
const DOORS = ["door", "dropdown", "flipup", "sliding_door"];
const artMatches = (role: ArtRole, key: string, a: Articulation) =>
  role.tags.every(t => key.includes(t) || a.tags.includes(t) || a.kind === t || (t === "door" && DOORS.includes(a.kind)));
const regionMatches = (role: RegionRole, owner: Owner, key: string, region: Region) =>
  (!role.kind || region.kind === role.kind) &&
  // A fixture's kind stands in for a tag only in "*" queries (reg("*", "dining_table")).
  role.tags.every(t => region.tags.includes(t) || key === t || key.startsWith(t + "_") || (role.of === "*" && owner instanceof Fixture && owner.kind === t));
const controlMatches = (role: ControlRole, c: Control) => (!role.drives || c.drives.includes(role.drives)) && (!role.kind || c.kind === role.kind);

/// Whether `owner` has a region, articulation and control for every role bound to role `name`.
function serves(def: TaskDef, name: string, owner: Owner): boolean {
  return Object.values(def.roles).every(role => {
    if (role.role === "region" && role.of === name) return Object.entries(owner.regions).some(([k, r]) => regionMatches(role, owner, k, r));
    if (role.role === "art" && role.of === name) return Object.entries(owner.arts).some(([k, a]) => artMatches(role, k, a));
    if (role.role === "control" && role.of === name) return owner instanceof Fixture && Object.values(owner.controls).some(c => controlMatches(role, c));
    return true;
  });
}

function tryBind(def: TaskDef, options: BindOptions, attempt: number): Bound {
  const rand = Rand.stage(`bind/${def.id}/${attempt}`);
  // Choose concrete fixture kinds for every fixture role.
  const kinds: Record<string, string> = {};
  for (const [name, role] of Object.entries(def.roles)) {
    if (role.role !== "fixture") continue;
    const options = role.kinds.filter(k => KINDS[k]);
    if (!options.length) throw new Error(`Task ${def.id}: role ${name} names no known fixture kind (${role.kinds})`);
    // Later attempts try the role's other kinds (some may not fit every house).
    kinds[name] = options[(rand.fork("kind" + name).int(0, options.length) + attempt) % options.length];
  }
  const roomTypes = [...(def.rooms ?? []), ...Object.values(def.roles).flatMap(r => r.role === "room" && r.type ? [r.type] : [])];
  const scene = generate({house: options.house, style: options.style, fixtures: Object.values(kinds), rooms: roomTypes, images: options.images, salt: def.id}, attempt);
  const b: Bound = {
    def, scene, fixtures: {}, objects: {}, regions: {}, candidates: {}, artCandidates: {}, ctlCandidates: {}, arts: {}, controls: {}, rooms: {}, q0: {}, jitter: new Set(),
    poses: new Map(), distractors: [], heavy: [], occupancy: new Map(), robot: {pos: [0, 0, 0], yaw: 0, room: ""}, reach: {ok: true, worst: 0, points: 0},
    home: options.robot.envelope.home, mobile: options.robot.base !== "fixed",
  };
  const r = rand.fork("roles");
  // Rooms.
  for (const [name, role] of Object.entries(def.roles)) {
    if (role.role !== "room") continue;
    const other = role.other ? b.rooms[role.other] : undefined;
    const options = scene.plan.rooms.filter(x => (!role.type || x.type === role.type) && x !== other);
    if (!options.length) throw new BindError(`no room for ${name}`);
    b.rooms[name] = r.fork(name).choice(options);
  }
  // Fixtures: the anchor first, then the others preferring the anchor's room.
  const order = Object.entries(def.roles).filter(([, x]) => x.role === "fixture").sort(([, a], [, c]) => Number((c as {anchor?: boolean}).anchor ?? false) - Number((a as {anchor?: boolean}).anchor ?? false));
  for (const [name, role] of order) {
    if (role.role !== "fixture") continue;
    const available = (kind: string) => scene.fixtures.filter(f => f.kind === kind && !Object.values(b.fixtures).includes(f) &&
      (!role.room || scene.plan.rooms.find(x => x.id === f.room)?.type === role.room) && serves(def, name, f));
    let options = available(kinds[name]);
    // The requested kind did not fit this home (no room for an island): another of the
    // role's kinds that the home has.
    if (!options.length) {
      const other = role.kinds.find(k => KINDS[k] && available(k).length);
      if (other) { kinds[name] = other; options = available(other); }
    }
    const anchorRoom = Object.values(b.fixtures)[0]?.room;
    const same = options.filter(f => f.room === anchorRoom);
    if (same.length && !BLANK_ROOMS.includes(kinds[name])) options = same;
    if (!options.length) throw new BindError(`no ${kinds[name]} for ${name} (missing: ${scene.furnishing.missing.join(", ") || "none"})`);
    b.fixtures[name] = r.fork(name).choice(options);
  }
  const anchorRole = order.find(([, x]) => (x as {anchor?: boolean}).anchor)?.[0] ?? order[0]?.[0];
  b.anchor = anchorRole ? b.fixtures[anchorRole] : undefined;

  // Heavy furniture objects (chairs, stools) from furnishing.
  const look = scene.look;
  // Seats are laid out before their model (and size) is known: each is checked at its
  // real size against the walls and the fixtures around it (its own table excepted),
  // nudged toward or away from its table if needed, and left out if it does not fit.
  scene.furnishing.heavy.forEach((h, i) => {
    const o = makeObject(`heavy${i}_${h.category}`, h.category, r.fork("heavy" + i), look, options.policy);
    const z = o.half[2] - o.offset[2] + 0.002;
    const quat = yawQuat(h.yaw);
    const table = scene.fixtures.find(f => f.id === h.near);
    const toward = table ? [table.pos[0] - h.pos[0], table.pos[1] - h.pos[1]] : [0, 0];
    const len = Math.hypot(toward[0], toward[1]) || 1;
    const room = scene.plan.rooms.find(x => x.id === h.room);
    for (const shift of [0, 0.05, -0.05, 0.1, -0.1, 0.15]) {
      const pos: V3 = [h.pos[0] + toward[0] / len * shift, h.pos[1] + toward[1] / len * shift, z];
      const off = qrot(quat, o.offset);
      const box = aabb([pos[0] + off[0], pos[1] + off[1], pos[2] + off[2]], quat, o.half);
      const lo = [box.lo[0] + 0.01, box.lo[1] + 0.01, box.lo[2] + 0.02], hi = [box.hi[0] - 0.01, box.hi[1] - 0.01, box.hi[2] - 0.01];
      if (room && (lo[0] < room.inner[0] || lo[1] < room.inner[1] || hi[0] > room.inner[2] || hi[1] > room.inner[3])) continue;
      if (obstacles(b, b.q0).some(x => x.owner !== h.near && x.lo[0] < hi[0] && x.hi[0] > lo[0] && x.lo[1] < hi[1] && x.hi[1] > lo[1] && x.lo[2] < hi[2] && x.hi[2] > lo[2])) continue;
      b.poses.set(o.id, {pos: [r4(pos[0]), r4(pos[1]), r4(z)], quat, jitter: 0.01});
      o.params = {near: h.near, room: h.room};
      b.heavy.push(o);
      break;
    }
  });

  // Objects: create task objects (or bind existing heavy ones).
  const taskCats = new Set<string>();
  // Lids that must cover another role's object (stacked(lid, pot)) are built to fit it,
  // after it.
  // Likewise a cup or bowl that must go inside another object's interior (nesting) is
  // built small enough to fit it.
  const covers: Record<string, string> = {};
  const nests: Record<string, string> = {};
  for (const p of flatten([def.goal, ...(def.init ?? [])])) {
    const role = p.p === "stacked" ? def.roles[p.a] : undefined;
    if (p.p === "stacked" && role?.role === "object" && role.cats.includes("lid")) covers[p.a] = p.b;
    if (p.p === "in") {
      const into = def.roles[p.r], what = def.roles[p.o];
      const host = into?.role === "region" ? def.roles[into.of] : undefined;
      // A cup in a cup, a bowl in a bowl: both nesting kinds (a cup on a tray is not nesting).
      if (host?.role === "object" && host.cats.every(c => NESTING.includes(c)) && what?.role === "object" && what.cats.every(c => NESTING.includes(c))) nests[p.o] = p.r;
    }
  }
  const containerHosts = new Set<string>();
  // ... and what goes into them: simple procedural shapes rather than many-part meshes,
  // which jam against a container's walls.
  const contents = new Set<string>();
  for (const p of flatten([def.goal, ...(def.init ?? [])])) {
    const leaves = (x: Pred): Pred[] => ("xs" in x ? x.xs.flatMap(leaves) : x.p === "not" ? leaves(x.x) : [x]);
    for (const leaf of leaves(p)) {
      const into = leaf.p === "in" ? def.roles[leaf.r] : undefined;
      if (into?.role === "region" && def.roles[into.of]?.role === "object") {
        containerHosts.add(into.of);
        if (leaf.p === "in") contents.add(leaf.o);
      }
    }
  }
  const later = (x: string) => Number(x in covers || x in nests);
  const objectRoles = Object.entries(def.roles).sort(([x], [y]) => later(x) - later(y));
  for (const [name, role] of objectRoles) {
    if (role.role !== "object") continue;
    const n = role.n ?? 1;
    if (role.existing) {
      const pool = b.heavy.filter(h => role.cats.includes(h.category) && !Object.values(b.objects).flat().includes(h));
      const anchorRoom = b.anchor?.room;
      const sorted = pool.filter(h => (h.params as {room: string}).room === anchorRoom).concat(pool);
      if (sorted.length < n) throw new BindError(`no existing ${role.cats} for ${name}`);
      b.objects[name] = sorted.slice(0, n);
      continue;
    }
    const cats = expandCats(role);
    if (!cats.length) throw new Error(`Task ${def.id}: object role ${name} matches no category (${role.cats})`);
    const rr = r.fork("obj" + name);
    // Only instances that serve the roles bound to them (a box with a lid for a lid role):
    // a category whose instance does not is replaced by the next one that does.
    const base = covers[name] ? b.objects[covers[name]]?.[0] : undefined;
    const host = nests[name] ? b.objects[(def.roles[nests[name]] as RegionRole).of]?.[0] : undefined;
    const interior = host ? Object.values(host.regions).find(x => x.kind === "container") : undefined;
    const hints = base ? {fitRadius: Math.min(base.half[0], base.half[1]) + 0.012}
      : interior ? {fitRadius: Math.min(interior.half[0], interior.half[1]) - 0.004} : {};
    // Objects the task puts things into (baskets, boxes, nesting hosts) are procedural:
    // their interiors are hollow by construction, where a scanned mesh's convex parts may
    // fill them.
    const isHost = containerHosts.has(name) || contents.has(name);
    const fitted = (c: string) => (base && c === "lid") || (interior && NESTING.includes(c)) || (isHost && hasProcedural(c));
    const make = (c: string, i: number, policy = options.policy) => makeObject(`${name}${n > 1 ? i : ""}_${c}`.replace(/[^A-Za-z0-9_]/g, "_"), c, rr.fork(i), look,
      fitted(c) ? {...policy, sources: ["procedural"]} : policy, fitted(c) && !isHost ? hints : {});
    const order = rr.fork("order").shuffle(cats.slice());
    // The sampled instance; else the category from each asset source in turn (a procedural
    // food container has a lid, a scanned one may not); else the next category.
    const serving = (c: string, i: number): Obj => {
      for (const other of [c, ...order.filter(x => x !== c)]) {
        const first = make(other, i);
        if (serves(def, name, first)) return first;
        for (const source of options.policy.sources) {
          const o = make(other, i, {...options.policy, sources: [source]});
          if (serves(def, name, o)) return o;
        }
      }
      throw new Error(`Task ${def.id}: no category of ${name} (${role.cats}) has what its roles need`);
    };
    const chosen = role.same ? Array(n).fill(rr.choice(cats)) : role.distinct ? rr.sample(cats, Math.min(n, cats.length)) : Array.from({length: n}, () => rr.choice(cats));
    while (chosen.length < n) chosen.push(rr.choice(cats));
    const objs: Obj[] = [];
    chosen.forEach((c, i) => {
      // Same-category roles keep the first instance's (serving) category.
      const o = role.same && i > 0 ? serving(objs[0].category, i) : serving(c, i);
      taskCats.add(o.category);
      if (role.color && !o.color) o.color = undefined;
      objs.push(o);
    });
    b.objects[name] = objs;
  }

  // Regions, articulations and controls.
  for (const [name, role] of Object.entries(def.roles)) {
    if (role.role === "region") b.regions[name] = resolveRegions(b, name, role, r.fork("reg" + name));
    if (role.role === "art") {
      const owners = ownersOf(b, role.of);
      const found: ArtRef[] = [];
      for (const owner of owners) for (const [key, a] of Object.entries(owner.arts)) if (artMatches(role, key, a)) found.push({owner, key, art: a});
      if (!found.length) throw new BindError(`no articulation ${role.tags} on ${role.of} for ${name}`);
      b.arts[name] = role.set ? found : [r.fork("art" + name).choice(found)];
      b.artCandidates[name] = found;
    }
    if (role.role === "control") {
      const owners = ownersOf(b, role.of).filter((o): o is Fixture => o instanceof Fixture);
      const found: CtlRef[] = [];
      for (const owner of owners) for (const [key, c] of Object.entries(owner.controls)) {
        if (!controlMatches(role, c)) continue;
        found.push({owner, key, control: c, art: owner.arts[c.art]});
      }
      if (!found.length) throw new BindError(`no control ${role.drives ?? ""} on ${role.of} for ${name}`);
      b.controls[name] = role.set ? found : [r.fork("ctl" + name).choice(found)];
      b.ctlCandidates[name] = found;
    }
  }

  // Initial articulation states.
  const init = flatten(def.init ?? []);
  const applyInit = () => {
    b.q0 = {};
    b.jitter.clear();
    for (const p of init) {
      const set = (a: Articulation, frac: number) => { b.q0[a.name] = r4(a.closed + (a.open - a.closed) * frac); };
      if (p.p === "open") for (const a of b.arts[p.a]) set(a.art, p.f ?? (["lid", "flap", "flipup"].includes(a.art.kind) ? 1 : r.fork("open" + p.a).float(0.55, 0.9)));
      if (p.p === "closed") for (const a of b.arts[p.a]) { set(a.art, 0); b.jitter.add(a.art.name); }
      if (p.p === "set") for (const a of b.arts[p.a]) set(a.art, p.v);
      if (p.p === "turned_on") for (const c of b.controls[p.c]) set(c.art, 1);
      if (p.p === "turned_off") for (const c of b.controls[p.c]) set(c.art, 0);
    }
  };
  applyInit();

  // Robot station. Fixed arms then take, for every single-choice role, a candidate they
  // can reach from it (the drawer at arm height rather than the bottom one), and the
  // station is chosen again for those.
  station(b, options.robot, r.fork("robot"));
  if (options.robot.base === "fixed") {
    for (let pass = 0; pass < 2; pass++) {
      const saved = {regions: {...b.regions}, arts: {...b.arts}, controls: {...b.controls}, robot: b.robot};
      if (!reachableChoices(b, options.robot, r.fork("reachable" + pass))) break;
      applyInit();
      try {
        station(b, options.robot, r.fork("robot" + pass));
      } catch (error) {
        // No station for the new choices: keep the previous ones.
        if (!(error instanceof BindError)) throw error;
        Object.assign(b, saved);
        applyInit();
        break;
      }
    }
  }

  // Single-region roles used only to set up the episode (where objects start) take
  // the candidate nearest the robot, so the task stays within its reach.
  {
    const goalOnly = new Set(flatten([def.goal]).flatMap(function regionsOf(p: Pred): string[] {
      if ("xs" in p) return p.xs.flatMap(regionsOf);
      return [(p as {r?: string}).r].filter((x): x is string => !!x);
    }));
    for (const [name, role] of Object.entries(def.roles)) {
      if (role.role !== "region" || role.set || goalOnly.has(name) || !b.candidates[name]?.length) continue;
      const dist = (ref: RegionRef) => { const p = regionPose(b, ref).pos; return Math.hypot(p[0] - b.robot.pos[0], p[1] - b.robot.pos[1]); };
      b.regions[name] = [b.candidates[name].slice().sort((x, y) => dist(x) - dist(y))[0]];
    }
  }
  // Regions the goal refers to (fallback placements avoid them).
  const walkRegions = (p: Pred): string[] => {
    if ("xs" in p) return p.xs.flatMap(walkRegions);
    if (p.p === "not") return walkRegions(p.x);
    return [(p as {r?: string}).r].filter((x): x is string => !!x);
  };
  const goalRoles = new Set(flatten([def.goal]).flatMap(walkRegions));
  // Fixtures (or objects) that own a goal region: no fallback placement on any of their regions.
  // (Sets are listed with forEach, not spread: see lib/math.ts on Boa's iterators.)
  const goalOwners = new Set(values(goalRoles).flatMap(role => (b.regions[role] ?? []).map(ref => ref.owner)));
  // Object placement: containers referenced by other objects first.
  const occupancy = b.occupancy;
  const placed = new Set<string>();
  // Objects that start knocked over (`not(upright(o))`) are placed lying on their side.
  for (const p of init) if (p.p === "not" && p.x.p === "upright") for (const o of b.objects[(p.x as {o: string}).o] ?? []) o.params.lying = true;
  // Containers and stack bases first, so what goes in or on them can be placed.
  const holds = (x: string) => init.some(p => ((p.p === "in" || p.p === "on") && regionOwnerRole(def, p.r) === x) || (p.p === "stacked" && p.b === x));
  const nearGoals = flatten([def.goal]).flatMap(p => (p.p === "near" ? [{a: p.a, b: p.b, d: p.d ?? 0.15}] : []));
  const roleOrder = Object.keys(b.objects).sort((x, y) => Number(holds(y)) - Number(holds(x)));
  for (const name of roleOrder) {
    if (def.roles[name].role === "object" && (def.roles[name] as ObjectRole).existing) continue;
    const where = init.find(p => (p.p === "in" || p.p === "on") && p.o === name) as {r: string} | undefined;
    const onTop = init.find(p => p.p === "stacked" && p.a === name) as {b: string} | undefined;
    if (onTop && b.objects[onTop.b]) {
      // Initially resting on another object (a lid on its pot).
      const base = b.objects[onTop.b][0];
      const bp = b.poses.get(base.id);
      if (!bp) throw new BindError(`${onTop.b} must be placed before ${name}`);
      b.objects[name].forEach((o, i) => {
        const z = bp.pos[2] + base.offset[2] + base.half[2] + o.half[2] - o.offset[2] + 0.004 + i * 2 * o.half[2];
        b.poses.set(o.id, {pos: [bp.pos[0], bp.pos[1], r4(z)], quat: bp.quat, jitter: 0});
        o.params = {room: (base.params as {room?: string}).room ?? "", region: "stacked"};
        placed.add(o.id);
      });
      continue;
    }
    b.objects[name].forEach((o, i) => {
      let ok = false;
      if (!where && (o.heavy || o.hasTag("heavy") || (def.roles[name] as ObjectRole).floor)) {
        if (!placeOnFloor(b, o, r.fork("floor" + o.id), options.robot)) throw new BindError(`no floor space for ${o.id}`);
        placed.add(o.id);
        return;
      }
      const refs = where ? b.regions[where.r] : defaultSurfaces(b);
      if (!refs?.length) throw new BindError(`no region to place ${name}`);
      const rr = r.fork("place" + o.id);
      // The chosen region first, then the role's other matches if it is full.
      const generic = where && (def.roles[where.r] as RegionRole).of === "*";
      // Fallbacks never put an object where its goal already holds.
      const fallback = where ? [...(b.candidates[where.r] ?? []), ...(generic ? defaultSurfaces(b) : [])]
        .filter(c => !refs.includes(c) && !goalOwners.has(c.owner)) : [];
      // A start region that is not part of the goal is only a setup detail: if it is
      // full (or under the arm), any nearby surface will do.
      if (where && !generic && !goalRoles.has(where.r)) fallback.push(...defaultSurfaces(b).filter(c => !refs.includes(c) && !fallback.includes(c) && !goalOwners.has(c.owner)));
      const byDistance = (xs: RegionRef[]) => xs.map(x => ({x, d: regionDistance(b, x) + rr.float(0, 0.3)})).sort((p, q) => p.d - q.d).map(p => p.x);
      // Fixed arms: a setup-only region is any of its matches, nearest the arm first.
      const pooled = options.robot.base === "fixed" && where && !goalRoles.has(where.r);
      // An object never starts where its own goal puts it (the sink-side shelf also counts
      // as counter).
      // (Unless it starts in that same region: standing a frame up where it lies.)
      const goalHere = new Set(flatten([def.goal]).flatMap(p => (p.p === "on" || p.p === "in") && p.o === name && p.r !== where?.r ? (b.regions[p.r] ?? []).map(x => x.region.name) : []));
      const unique = (xs: RegionRef[]) => xs.filter((x, i) => xs.findIndex(y => y.region.name === x.region.name) === i && !goalHere.has(x.region.name));
      const choices = unique(pooled ? byDistance([...refs, ...fallback]) : [...byDistance(refs), ...byDistance(fallback)]);
      // A goal "near(o, x, d)" must not already hold: start farther than d from x.
      const far = nearGoals.filter(n => n.a === name).flatMap(n => (b.objects[n.b] ?? []).map(x => ({x, d: n.d})));
      const reject = (pos: V3) => far.some(({x, d}) => {
        const p = b.poses.get(x.id);
        return !!p && Math.hypot(p.pos[0] - pos[0], p.pos[1] - pos[1]) < d + 0.05;
      });
      // Fixed arms: spots within horizontal reach of the station first, then anywhere.
      const robot = options.robot;
      // (The object's centre within the envelope at some feasible pedestal height.)
      const stationLayout = b.scene.furnishing.layouts.find(l => l.room.id === b.robot.room);
      const reachable = (pos: V3) => robot.base !== "fixed" || fixedReach(b, robot, [[pos[0], pos[1], pos[2] + 0.03]], b.robot.pos, b.robot.yaw, stationLayout) <= 0;
      // Passes: within reach, clear of the arm; within reach, raising the pedestal over
      // the object if needed; anywhere.
      const passes = robot.base === "fixed" ? [true, true, false] : [false];
      for (let pass = 0; pass < passes.length; pass++) {
        const strict = passes[pass];
        // Fixed arms with nowhere in reach to start a setup object: a small side table
        // beside the arm (a staging table), before anywhere out of reach.
        if (!strict && robot.base === "fixed" && pooled) {
          const table = stagingTable(b, robot, rr.fork("staging"));
          if (table && placeObject(b, o, {owner: table, key: "top", region: table.regions.top}, rr.fork("staging_top"), occupancy, b.q0, reject, undefined, true)) { ok = true; break; }
        }
        for (const ref of choices) {
          const spread = Math.max(...robot.envelope.shoulders.map(o => Math.hypot(o[0], o[1])));
          const focus = strict ? {x: b.robot.pos[0], y: b.robot.pos[1], r: robot.envelope.reach + spread} : undefined;
          if (placeObject(b, o, ref, rr.fork(ref.region.name + (pass ? "_p" + pass : "")), occupancy, b.q0, pos => reject(pos) || (strict && !reachable(pos)), focus, pass === 1)) { ok = true; break; }
        }
        if (ok) break;
      }
      // Nowhere with room for a setup object (more dishes than free counter): a side table
      // near the task, for any robot.
      if (!ok && where && !goalRoles.has(where.r)) {
        const table = stagingTable(b, robot, rr.fork("staging"));
        if (table) ok = placeObject(b, o, {owner: table, key: "top", region: table.regions.top}, rr.fork("staging_any"), occupancy, b.q0, reject, undefined, true);
      }
      if (!ok) throw new BindError(`could not place ${o.id}${where ? " in " + where.r : ""}`);
      placed.add(o.id);
      void i;
    });
  }

  // A line-up goal (ordered, left of) must not already hold: if the objects happen to
  // start in order (within the reset jitter), the first and last trade places.
  for (const p of flatten([def.goal])) {
    if (p.p !== "ordered" && p.p !== "left_of") continue;
    const os = p.p === "ordered" ? p.os.flatMap(x => b.objects[x] ?? []) : [...(b.objects[p.a] ?? []), ...(b.objects[p.b] ?? [])];
    const frame = b.regions[p.frame]?.[0] ? regionPose(b, b.regions[p.frame][0]) : b.fixtures[p.frame] ? {pos: b.fixtures[p.frame].pos, quat: yawQuat(b.fixtures[p.frame].yaw)} : undefined;
    if (!frame || os.length < 2 || !os.every(o => b.poses.has(o.id))) continue;
    const ax = qrot(frame.quat, [1, 0, 0]);
    const along = (o: Obj) => { const q = b.poses.get(o.id)!.pos; return q[0] * ax[0] + q[1] * ax[1]; };
    if (os.slice(1).every((o, i) => along(o) - along(os[i]) > -0.05)) {
      // Place the first object again in its region, beyond the last one along the line
      // (with every placement check), so the line starts out of order.
      // (Or the last one before the first.)
      const first = os[0], last = os[os.length - 1];
      const refs = [...Object.values(b.regions).flat(), ...Object.values(b.candidates).flat(), ...allSurfaces(b)];
      const move = (o: Obj, bad: (x: number) => boolean) => {
        const regionName = (o.params as {region?: string}).region;
        const ref = refs.find(x => x.region.name === regionName);
        const saved = b.poses.get(o.id)!;
        b.poses.delete(o.id);
        // (Fixed arms: still within reach.)
        const robot = options.robot, layout = b.scene.furnishing.layouts.find(l => l.room.id === b.robot.room);
        const unreachable = (pos: V3) => robot.base === "fixed" && fixedReach(b, robot, [[pos[0], pos[1], pos[2] + 0.03]], b.robot.pos, b.robot.yaw, layout) > 0;
        const focus = robot.base === "fixed" ? {x: b.robot.pos[0], y: b.robot.pos[1], r: robot.envelope.reach} : undefined;
        const ok = !!ref && placeObject(b, o, ref, r.fork("unorder" + o.id), occupancy, b.q0, pos => bad(pos[0] * ax[0] + pos[1] * ax[1]) || unreachable(pos), focus);
        if (!ok) b.poses.set(o.id, saved);
        return ok;
      };
      const beyond = along(last) + 0.08, before = along(first) - 0.08;
      if (!move(first, x => x < beyond) && !move(last, x => x > before)) {
        // Or two neighbours trade places, where both fit (clear and supported).
        const all = [...Object.values(b.objects).flat(), ...b.heavy, ...b.distractors];
        for (let i = 0; i + 1 < os.length; i++) {
          const pa = b.poses.get(os[i].id)!, pb = b.poses.get(os[i + 1].id)!;
          const na = {pos: [pb.pos[0], pb.pos[1], pa.pos[2]] as V3, quat: pa.quat}, nb = {pos: [pa.pos[0], pa.pos[1], pb.pos[2]] as V3, quat: pb.quat};
          const room = (os[i].params as {room?: string}).room ?? "";
          b.poses.delete(os[i].id); b.poses.delete(os[i + 1].id);
          const fits = freeSpot(b, b.q0, os[i], na, room, all) && freeSpot(b, b.q0, os[i + 1], nb, room, all);
          b.poses.set(os[i].id, fits ? {...pa, ...na} : pa);
          b.poses.set(os[i + 1].id, fits ? {...pb, ...nb} : pb);
          if (fits) break;
        }
      }
    }
  }

  // Clutter: graspable distractors of other categories, near the task first.
  const clutter = options.clutter;
  if (clutter > 0) {
    const cr = rand.fork("clutter");
    const pool = categories().filter(c => !taskCats.has(c) && tagsOf(c).includes("graspable") && !tagsOf(c).includes("heavy") && c !== "granule");
    const surfaces = allSurfaces(b);
    const nearRoom = b.anchor?.room ?? b.robot.room;
    const local = surfaces.filter(s => roomOf(s.owner) === nearRoom);
    const count = [0, 3, 7, 14][Math.min(3, clutter)] + cr.int(0, 3);
    for (let i = 0; i < count && pool.length; i++) {
      const c = cr.fork(i).choice(pool);
      const o = makeObject(`clutter${i}_${c}`, c, cr.fork("o" + i), look, options.policy);
      const candidates = cr.fork("s" + i).shuffle(i < count * 0.7 && local.length ? local : surfaces).slice(0, 6);
      for (const ref of candidates) if (placeObject(b, o, ref, cr.fork("p" + i + ref.region.name), occupancy)) { b.distractors.push(o); break; }
    }
  }
  // Seats that block the robot's station are left out.
  const robotRect = {cx: b.robot.pos[0], cy: b.robot.pos[1], hx: options.robot.footprint[0] + 0.25, hy: options.robot.footprint[1] + 0.25, yaw: b.robot.yaw};
  const bound = new Set(Object.values(b.objects).flat());
  b.heavy = b.heavy.filter(h => bound.has(h) || !overlaps(robotRect, {cx: b.poses.get(h.id)!.pos[0], cy: b.poses.get(h.id)!.pos[1], hx: h.half[0], hy: h.half[1], yaw: 0}));
  reach(b, options.robot);
  scene.objects = [...Object.values(b.objects).flat().filter(o => !b.heavy.includes(o)), ...b.heavy, ...b.distractors];
  for (const o of scene.objects) {
    const p = b.poses.get(o.id);
    if (p) o.part.pose = {pos: p.pos, quat: p.quat};
  }
  return b;
}

function expandCats(role: ObjectRole): string[] {
  const all = categories();
  const out: string[] = [];
  for (const c of role.cats) {
    if (c.startsWith("tag:")) {
      const tag = c.slice(4);
      out.push(...all.filter(x => tagsOf(x).includes(tag) && !tagsOf(x).includes("heavy")));
    } else if (all.includes(c)) out.push(c);
  }
  return out.filter((x, i) => out.indexOf(x) === i);
}

const regionOwnerRole = (def: TaskDef, regionRole: string): string | undefined => {
  const r = def.roles[regionRole];
  return r && r.role === "region" ? r.of : undefined;
};

function ownersOf(b: Bound, of: string): Owner[] {
  if (b.fixtures[of]) return [b.fixtures[of]];
  if (b.objects[of]) return b.objects[of];
  throw new Error(`Task ${b.def.id}: unknown role ${of}`);
}

const roomOf = (o: Owner): string => (o instanceof Fixture ? o.room : ((o.params as {room?: string})?.room ?? ""));

function resolveRegions(b: Bound, name: string, role: RegionRole, rand: Rand): RegionRef[] {
  let owners: Owner[];
  if (role.of === "*") {
    owners = b.scene.fixtures;
    const roomId = role.room ? b.rooms[role.room]?.id : role.near ? ownersOf(b, role.near)[0] && roomOf(ownersOf(b, role.near)[0]) : b.anchor?.room;
    if (roomId) owners = owners.filter(f => roomOf(f) === roomId);
    if (role.not) owners = owners.filter(f => !role.not!.some(n => b.fixtures[n] === f));
  } else {
    owners = ownersOf(b, role.of);
  }
  const matching = (xs: Owner[]) => xs.flatMap(owner => Object.entries(owner.regions).filter(([key, region]) => regionMatches(role, owner, key, region)).map(([key, region]) => ({owner, key, region})));
  let found: RegionRef[] = matching(owners);
  // Nothing in the room (an entry without a shelf): the nearest match elsewhere in the home.
  if (!found.length && role.of === "*" && !role.room) {
    const ref = role.near ? ownersOf(b, role.near)[0] : b.anchor;
    const at = ref instanceof Fixture ? ref.pos : b.robot.pos;
    found = matching(b.scene.fixtures.filter(f => !role.not?.some(n => b.fixtures[n] === f)))
      .map(f => ({f, d: f.owner instanceof Fixture ? Math.hypot(f.owner.pos[0] - at[0], f.owner.pos[1] - at[1]) : 99}))
      .sort((x, y) => x.d - y.d).slice(0, 3).map(x => x.f);
  }
  if (role.near) {
    const ref = ownersOf(b, role.near)[0];
    const at = ref instanceof Fixture ? ref.pos : [0, 0, 0];
    found = found.map(f => ({f, d: f.owner instanceof Fixture ? Math.hypot(f.owner.pos[0] - at[0], f.owner.pos[1] - at[1]) : 9}))
      .sort((x, y) => x.d - y.d).slice(0, 3).map(x => x.f);
  }
  if (!found.length) throw new BindError(`no region ${role.tags} on ${role.of} for ${name}`);
  b.candidates[name] = found;
  return role.set ? found : [rand.choice(found)];
}

/// World pose of a region with the initial joint values (objects at their placed pose).
export function regionPose(b: Bound, ref: RegionRef, q: Record<string, number> = b.q0): Pose {
  if (ref.owner instanceof Fixture) return ref.owner.regionPose(ref.key, q);
  const p = b.poses.get(ref.owner.id);
  if (!p) throw new Error(`object ${ref.owner.id} is not placed`);
  return compose({pos: p.pos, quat: p.quat}, compose(ref.region.part.rootPose(q), {pos: ref.region.pos, quat: ref.region.quat ?? [1, 0, 0, 0]}));
}

/// Horizontal distance from the robot's station to the closest point of a region.
function regionDistance(b: Bound, ref: RegionRef): number {
  const pose = regionPose(b, ref);
  const inv: Q = [pose.quat[0], -pose.quat[1], -pose.quat[2], -pose.quat[3]];
  const loc = qrot(inv, [b.robot.pos[0] - pose.pos[0], b.robot.pos[1] - pose.pos[1], 0]);
  const c = [0, 1].map(i => Math.max(-ref.region.half[i], Math.min(ref.region.half[i], loc[i])));
  const w = qrot(pose.quat, [c[0], c[1], 0]);
  return Math.hypot(pose.pos[0] + w[0] - b.robot.pos[0], pose.pos[1] + w[1] - b.robot.pos[1]);
}

function defaultSurfaces(b: Bound): RegionRef[] {
  const roomId = b.anchor?.room ?? b.robot.room;
  const s = allSurfaces(b).filter(r => roomOf(r.owner) === roomId && r.region.kind === "surface");
  return s.length ? s : allSurfaces(b);
}

function allSurfaces(b: Bound): RegionRef[] {
  const out: RegionRef[] = [];
  for (const f of b.scene.fixtures) {
    for (const [key, region] of Object.entries(f.regions)) {
      if (["drain", "drain2", "stream", "board", "mirror", "dock", "under", "spout", "seat"].some(k => key === k || key.startsWith(k))) continue;
      if (region.tags.some(t => ["windowsill", "vanity_back", "burner", "slot", "hook", "rod", "pod_slot", "mail_slot", "detergent_cup", "kettle_base", "blender_seat", "mixer_seat"].includes(t))) continue;
      if (region.access && region.kind === "container" && !f.hasTag("shelf")) continue;
      // Nothing starts out of reach on top of tall or wall-mounted furniture.
      if (f.regionPose(key, b.q0).pos[2] > 1.6) continue;
      out.push({owner: f, key, region});
    }
  }
  return out;
}

/// Place `o` in a region: upright, at a free spot, within the region's footprint.
export function placeObject(b: Bound, o: Obj, ref: RegionRef, rand: Rand, occupancy: Map<string, Rect[]>, q = b.q0, reject?: (pos: V3) => boolean,
  focus?: {x: number; y: number; r: number}, underArm = false, others?: Obj[]): boolean {
  // Objects already standing somewhere (all placed ones by default) that this one must not
  // overlap, whichever region they are in (a table's top and its place settings overlap).
  // Its own container is exempt.
  const standing = (others ?? [...Object.values(b.objects).flat(), ...b.heavy, ...b.distractors])
    .filter(x => x !== o && x !== ref.owner && b.poses.has(x.id))
    .map(x => { const p = b.poses.get(x.id)!; return aabb(compose({pos: p.pos, quat: p.quat}, {pos: x.offset as V3, quat: [1, 0, 0, 0]}).pos, p.quat as Q, x.half); });
  const pose = regionPose(b, ref, q);
  // Sampling window around a world point (in the region frame), e.g. a fixed arm's base.
  let window: [number, number] | undefined;
  if (focus) {
    const inv: Q = [pose.quat[0], -pose.quat[1], -pose.quat[2], -pose.quat[3]];
    const loc = qrot(inv, [focus.x - pose.pos[0], focus.y - pose.pos[1], 0]);
    window = [loc[0], loc[1]];
  }
  const [hx, hy, hz] = ref.region.half;
  const container = ref.region.kind === "container";
  const height = 2 * o.half[2];
  // Open containers (bowls, baskets) may hold things taller than their rim; lidded ones may not.
  const rim = ref.owner instanceof Obj && !Object.keys(ref.owner.arts).length ? 0.25 : 0;
  if (container && height > 2 * hz - 0.004 + rim && !o.hasTag("flat")) return false;
  if (!container && height > 0.6) return false;
  const used = occupancy.get(ref.region.name) ?? seedOccupancy(ref);
  // Granular proxies pile up: no footprint bookkeeping, each one a little higher.
  const pile = o.hasTag("granular") ? used.filter(u => u.yaw === -1).length : -1;
  // Orientations that fit the region come first; overhanging ones only as a fallback.
  const fits = (yaw: number) => {
    const c = Math.abs(Math.cos(yaw)), s = Math.abs(Math.sin(yaw));
    const h = o.params.lying ? [o.half[0], o.half[2]] : [o.half[0], o.half[1]];
    return c * h[0] + s * h[1] <= hx + 0.005 && s * h[0] + c * h[1] <= hy + 0.005;
  };
  const quarter = rand.shuffle([0, Math.PI / 2, Math.PI, -Math.PI / 2]);
  const yaws = [...quarter.filter(fits), ...quarter.filter(y => !fits(y))];
  for (let t = 0; t < (focus ? 24 : 12); t++) {
    const yaw = yaws[t % yaws.length] + (container ? 0 : rand.float(-0.3, 0.3) * (fits(yaws[t % yaws.length]) ? 1 : 0));
    const c = Math.abs(Math.cos(yaw)), s = Math.abs(Math.sin(yaw));
    // Lying objects are turned onto their side (90 degrees about x): y and z swap.
    const lying = !!o.params.lying && !(occupancy as {goal?: boolean}).goal;
    const half = lying ? [o.half[0], o.half[2], o.half[1]] : o.half;
    const fx = c * half[0] + s * half[1], fy = s * half[0] + c * half[1];
    // Containers must hold the whole footprint; surfaces may be overhung (a pan on a
    // burner, a plate on a place setting) as long as the centre is supported.
    let rx = hx - fx, ry = hy - fy;
    const overhang = rx < -0.005 || ry < -0.005;
    if (overhang) {
      // Narrow ledges (sills) are overhung only by goal placements: nothing starts there precariously.
      const support = ref.region.tags.some(t => OVERHANG.includes(t) || ((occupancy as {goal?: boolean}).goal && LEDGES.includes(t)));
      if (container || !support || fx > 2.5 * hx + 0.05 || fy > 2.5 * hy + 0.05) continue;
      rx = Math.max(0, rx); ry = Math.max(0, ry);
    }
    const span = (lim: number, c: number | undefined) => {
      const lo = -Math.max(0, lim), hi = Math.max(0, lim);
      if (c === undefined || !focus) return [lo, hi];
      const a = Math.max(lo, c - focus.r), z = Math.min(hi, c + focus.r);
      return a <= z ? [a, z] : [lo, hi];
    };
    const [x0, x1] = span(rx, window?.[0]), [y0, y1] = span(ry, window?.[1]);
    const x = rand.float(x0, x1), y = rand.float(y0, y1);
    const rect: Rect = {cx: x, cy: y, hx: fx + 0.01, hy: fy + 0.01, yaw: pile >= 0 ? -1 : 0};
    if (pile < 0 && used.some(u => u.yaw !== -1 && overlaps(u, rect))) continue;
    // Body origin from the bounding-box centre resting on the region floor.
    const quat = lying ? qmul(qmul(pose.quat, yawQuat(yaw)), [0.7071, 0.7071, 0, 0]) : qmul(pose.quat, yawQuat(yaw));
    const lift = pile > 0 ? pile * 2 * o.half[2] + 0.002 : 0;
    const centre = compose(pose, {pos: [x, y, -hz + half[2] + 0.003 + lift], quat: [1, 0, 0, 0]}).pos;
    // Clear of fixture geometry (shelves above, a backsplash behind, a whiteboard over a
    // desk) and inside the room's walls.
    // (Granules in a pile overlap one another by design, but not the fixtures.)
    if (obstructed(b, ref, q, centre, quat, o.half)) continue;
    if (pile < 0 && standing.length) {
      const box = aabb(centre, quat, o.half);
      if (standing.some(x => x.lo[0] < box.hi[0] - 0.004 && x.hi[0] > box.lo[0] + 0.004 && x.lo[1] < box.hi[1] - 0.004 && x.hi[1] > box.lo[1] + 0.004 && x.lo[2] < box.hi[2] - 0.004 && x.hi[2] > box.lo[2] + 0.004)) continue;
    }
    // ... including the object's own moving parts at their starting angles (an open
    // laptop lid must not stand in the wall behind the desk).
    if (pile < 0 && Object.keys(o.arts).length) {
      const off0 = qrot(quat, o.offset);
      const body = {pos: [centre[0] - off0[0], centre[1] - off0[1], centre[2] - off0[2]] as V3, quat};
      if (movingBoxes(o, body, q).some(box => blocked(b, ref, q, box))) continue;
    }
    // An object wider than its support region must still rest on fixture geometry under
    // its centre and corners (a pan over a cooktop, not a laptop over a printer tray).
    if (overhang && !supported(b, q, centre, quat, o.half)) continue;
    // Under the arm's home pose: fine if the object clears the arm at the lowest pedestal
    // height; otherwise (fixed arms, when allowed) the pedestal is raised to clear it.
    let raise = 0;
    if (b.robot.room && !o.heavy && pose.pos[2] > 0.3 && contains(armRect(b), centre[0], centre[1], -Math.max(fx, fy))) {
      // (Mobile bases: the torso height is not known yet, so nothing goes under the arm.)
      const top = centre[2] + half[2] + ARM_CLEARANCE;
      const layout = b.scene.furnishing.layouts.find(l => l.room.id === b.robot.room);
      const bottom = b.mobile ? -Infinity : lowestMount(b, layout, b.robot.pos, b.robot.yaw) + b.home.dz;
      if (top > bottom) {
        if (b.mobile || !underArm) continue;
        raise = top - b.home.dz;
      }
    }
    const off = qrot(quat, o.offset);
    const pos: V3 = [r4(centre[0] - off[0]), r4(centre[1] - off[1]), r4(centre[2] - off[2])];
    if (reject?.(pos)) continue;
    const slack = pile >= 0 ? 0 : Math.max(0, Math.min(hx - fx - Math.abs(x), hy - fy - Math.abs(y), 0.02));
    used.push({...rect, hx: rect.hx + slack, hy: rect.hy + slack});
    occupancy.set(ref.region.name, used);
    b.poses.set(o.id, {pos, quat: quat.map(r4) as Q, jitter: o.heavy ? 0 : r4(slack * 0.8)});
    if (raise > 0) b.robot.minMount = r4(Math.max(b.robot.minMount ?? 0, raise));
    (o as Obj & {params?: unknown}).params = {room: roomOf(ref.owner), region: ref.region.name};
    return true;
  }
  return false;
}

// ---------------------------------------------------------------- clearance

type Box3 = {lo: V3; hi: V3; owner?: string};
const obstacleCache = new WeakMap<Bound, Map<Record<string, number>, Box3[]>>();

/// World AABB of a box with half extents `half`, centre `c` and orientation `quat`.
function aabb(c: number[], quat: Q, half: number[]): Box3 {
  const ex = [0, 1, 2].map(i => [0, 1, 2].reduce((sum, j) => {
    const axis = [0, 0, 0]; axis[j] = 1;
    return sum + Math.abs(qrot(quat, axis)[i]) * half[j];
  }, 0));
  return {lo: [c[0] - ex[0], c[1] - ex[1], c[2] - ex[2]], hi: [c[0] + ex[0], c[1] + ex[1], c[2] + ex[2]]};
}

/// AABBs of every collidable primitive geom of every fixture, with joints at `q`.
function obstacles(b: Bound, q: Record<string, number>): Box3[] {
  let byQ = obstacleCache.get(b);
  if (!byQ) { byQ = new Map(); obstacleCache.set(b, byQ); }
  const hit = byQ.get(q);
  if (hit) return hit;
  const out: Box3[] = [];
  for (const fx of b.scene.fixtures) {
    const walk = (part: Part) => {
      const pose = fx.partPose(part, q);
      for (const g of part.geoms) {
        const a = g.attrs as Record<string, unknown>;
        if (a.contype === 0 && a.conaffinity === 0) continue;
        const size = a.size as number[] | undefined, pos = (a.pos as number[] | undefined) ?? [0, 0, 0];
        if (!size) continue;
        const half = a.type === "box" ? size : a.type === "cylinder" ? [size[0], size[0], size[1]] : a.type === "sphere" ? [size[0], size[0], size[0]] : undefined;
        if (!half) continue;
        const world = compose(pose, {pos: pos as V3, quat: (a.quat as Q | undefined) ?? [1, 0, 0, 0]});
        out.push({...aabb(world.pos, world.quat, half), owner: fx.id});
      }
      part.children.forEach(walk);
    };
    walk(fx.root);
  }
  byQ.set(q, out);
  return out;
}

/// Whether an object box at `centre` (orientation `quat`) would overlap fixture geometry
/// or cross the walls of the room its region is in. Resting contact is allowed: the box
/// is shrunk a little, more at the bottom.
function obstructed(b: Bound, ref: RegionRef, q: Record<string, number>, centre: number[], quat: Q, half: number[]): boolean {
  return blocked(b, ref, q, aabb(centre, quat, half));
}

/// World AABBs of an object's articulated parts that are away from their closed position
/// in `q`, with the object's body at `body`.
function movingBoxes(o: Obj, body: Pose, q: Record<string, number>): Box3[] {
  const out: Box3[] = [];
  for (const a of Object.values(o.arts)) {
    if (Math.abs((q[a.name] ?? a.closed) - a.closed) < 0.05) continue;
    const walk = (part: Part) => {
      const pose = compose(body, part.rootPose(q));
      for (const g of part.geoms) {
        const attrs = g.attrs as Record<string, unknown>;
        const size = attrs.size as number[] | undefined;
        const half = attrs.type === "box" ? size : attrs.type === "cylinder" && size ? [size[0], size[0], size[1]] : undefined;
        if (!half) continue;
        const world = compose(pose, {pos: ((attrs.pos as V3 | undefined) ?? [0, 0, 0]), quat: (attrs.quat as Q | undefined) ?? [1, 0, 0, 0]});
        out.push(aabb(world.pos, world.quat, half));
      }
      part.children.forEach(walk);
    };
    walk(a.part);
  }
  return out;
}

function blocked(b: Bound, ref: RegionRef, q: Record<string, number>, box: Box3): boolean {
  const lo: V3 = [box.lo[0] + 0.006, box.lo[1] + 0.006, box.lo[2] + 0.008], hi: V3 = [box.hi[0] - 0.006, box.hi[1] - 0.006, box.hi[2] - 0.002];
  const room = b.scene.plan.rooms.find(r => r.id === roomOf(ref.owner));
  if (room) {
    const [x0, y0, x1, y1] = room.inner;
    if (lo[0] < x0 || lo[1] < y0 || hi[0] > x1 || hi[1] > y1) return true;
  }
  return obstacles(b, q).some(o => o.lo[0] < hi[0] && o.hi[0] > lo[0] && o.lo[1] < hi[1] && o.hi[1] > lo[1] && o.lo[2] < hi[2] && o.hi[2] > lo[2]);
}

/// Whether an object can rest at `body` (its body pose): supported by fixture geometry,
/// clear of fixtures and the walls of `room`, and clear of `others` (goal targets that are
/// not placed in a region: beside another object, lined up).
export function freeSpot(b: Bound, q: Record<string, number>, o: Obj, body: Pose, room: string, others: Obj[]): boolean {
  const off = qrot(body.quat as Q, o.offset);
  const centre = [body.pos[0] + off[0], body.pos[1] + off[1], body.pos[2] + off[2]];
  const box = aabb(centre, body.quat as Q, o.half);
  const r = b.scene.plan.rooms.find(x => x.id === room);
  if (r && (box.lo[0] < r.inner[0] || box.lo[1] < r.inner[1] || box.hi[0] > r.inner[2] || box.hi[1] > r.inner[3])) return false;
  const lo = [box.lo[0] + 0.006, box.lo[1] + 0.006, box.lo[2] + 0.008], hi = [box.hi[0] - 0.006, box.hi[1] - 0.006, box.hi[2] - 0.002];
  const hit = (x: Box3) => x.lo[0] < hi[0] && x.hi[0] > lo[0] && x.lo[1] < hi[1] && x.hi[1] > lo[1] && x.lo[2] < hi[2] && x.hi[2] > lo[2];
  if (obstacles(b, q).some(hit)) return false;
  if (!supported(b, q, centre, body.quat as Q, o.half)) return false;
  return !others.filter(x => x !== o && b.poses.has(x.id)).some(x => {
    const p = b.poses.get(x.id)!;
    const c = compose({pos: p.pos, quat: p.quat}, {pos: x.offset as V3, quat: [1, 0, 0, 0]}).pos;
    return hit(aabb(c, p.quat as Q, x.half));
  });
}

/// Whether fixture geometry lies just below an object's bottom at its centre and corners.
function supported(b: Bound, q: Record<string, number>, centre: number[], quat: Q, half: number[]): boolean {
  const box = aabb(centre, quat, half);
  const z = box.lo[2];
  const inset = 0.15;
  const points = [[0.5, 0.5], [inset, inset], [inset, 1 - inset], [1 - inset, inset], [1 - inset, 1 - inset]]
    .map(([u, v]) => [box.lo[0] + u * (box.hi[0] - box.lo[0]), box.lo[1] + v * (box.hi[1] - box.lo[1])]);
  const near = obstacles(b, q).filter(o => o.hi[2] > z - 0.025 && o.hi[2] < z + 0.01);
  return points.every(([x, y]) => near.some(o => o.lo[0] <= x && x <= o.hi[0] && o.lo[1] <= y && y <= o.hi[1]));
}

/// Small support regions an object may overhang (a pan on a burner, a plate on a place
/// setting); on other surfaces objects must fit.
const OVERHANG = ["burner", "place_setting", "kettle_base", "blender_seat", "mixer_seat", "coffee_spout", "dock_pad",
  "iron_rest", "printer_output", "toilet_tank", "drain", "seat", "bed_head", "coaster"];
const LEDGES = ["windowsill", "vanity_back"];

/// Heavy objects without a placement go on free floor near the robot's station.
function placeOnFloor(b: Bound, o: Obj, rand: Rand, robotSpec?: Embodiment): boolean {
  const roomId = b.anchor?.room ?? b.robot.room;
  const layout = b.scene.furnishing.layouts.find(l => l.room.id === roomId);
  if (!layout) return false;
  const [x0, y0, x1, y1] = layout.room.inner;
  const margin = robotSpec && !b.mobile ? Math.max(robotSpec.footprint[0], robotSpec.footprint[1]) + 0.08 : 0.45;
  const robot: Rect = {cx: b.robot.pos[0], cy: b.robot.pos[1], hx: margin, hy: margin, yaw: 0};
  // Fixed arms: spots within reach first (sampled around the arm), then anywhere.
  const fixed = !!robotSpec && !b.mobile;
  // Only the swing zones of fixtures the task operates must stay clear.
  const operated = new Set<string>();
  for (const refs of Object.values(b.arts)) for (const a of refs) if (a.owner instanceof Fixture) operated.add(a.owner.id);
  for (const refs of Object.values(b.controls)) for (const c of refs) operated.add(c.owner.id);
  const long = Math.max(o.half[0], o.half[1]) > 0.35;
  for (let t = 0; t < (fixed ? 320 : 160); t++) {
    const near = fixed && t < 160;
    const ang = rand.float(-Math.PI, Math.PI), rad = rand.float(0.2, robotSpec ? robotSpec.envelope.reach : 0.8);
    const x = near ? b.robot.pos[0] + Math.cos(ang) * rad : rand.float(x0 + 0.1, x1 - 0.1);
    const y = near ? b.robot.pos[1] + Math.sin(ang) * rad : rand.float(y0 + 0.1, y1 - 0.1);
    if (Math.hypot(x - b.robot.pos[0], y - b.robot.pos[1]) > (long ? 3.5 : 2.2)) continue;
    if (near && fixedReach(b, robotSpec!, [[x, y, 2 * o.half[2]]], b.robot.pos, b.robot.yaw, layout) > 0) continue;
    // Long things (a broom) lie along a wall direction.
    const yaw = long ? rand.choice([0, Math.PI / 2]) : rand.float(-Math.PI, Math.PI);
    const rect: Rect = {cx: x, cy: y, hx: o.half[0] + 0.05, hy: o.half[1] + 0.05, yaw};
    // Clear of furniture, of the floor where doors and drawers swing, and inside the walls.
    if (!layout.floorFree(rect) || !layout.inside(rect, 0.02) || overlaps(rect, robot) || layout.keepouts.some(k => overlaps(rect, k))) continue;
    if (layout.clearances.some(c => operated.has(c.id) && overlaps(rect, c.rect))) continue;
    const taken = [...b.heavy, ...Object.values(b.objects).flat()].some(h => {
      const p = b.poses.get(h.id);
      return p && h !== o && overlaps(rect, {cx: p.pos[0], cy: p.pos[1], hx: h.half[0] + 0.05, hy: h.half[1] + 0.05, yaw: 0});
    });
    if (taken) continue;
    const off = rot2(o.offset[0], o.offset[1], yaw);
    b.poses.set(o.id, {pos: [r4(x - off[0]), r4(y - off[1]), r4(o.half[2] - o.offset[2] + 0.002)], quat: yawQuat(yaw).map(r4) as Q, jitter: 0.02});
    o.params = {room: roomId, region: "floor"};
    return true;
  }
  return false;
}

/// Countertop appliances occupy the back of their host regions.
function seedOccupancy(ref: RegionRef): Rect[] {
  if (!(ref.owner instanceof Fixture)) return [];
  const used = hostUse.get(ref.owner.id + ref.key) ?? [];
  // Counter appliances stand at the back of the counter, leaving the front free.
  const h = ref.region.half[1];
  return used.map(([a, c, d]) => {
    const depth = Math.min(2 * h + 0.1, (d ?? 2 * h) + 0.04);
    return {cx: (a + c) / 2, cy: h + 0.05 - depth / 2, hx: (c - a) / 2 + 0.01, hy: depth / 2, yaw: 0};
  });
}

function flatten(ps: Pred[]): Pred[] {
  return ps.flatMap(p => (p.p === "all" ? flatten(p.xs) : [p]));
}

// ---------------------------------------------------------------- robot station

/// The robot stands in front of the anchor fixture (or the floor fixture carrying it),
/// facing it, on free floor; mobile robots may start in a named room instead.
function station(b: Bound, robot: Embodiment, rand: Rand) {
  const layouts = b.scene.furnishing.layouts;
  const footprint = robot.footprint;
  // Chairs and stools the task uses stay where they are, so the robot stands clear of them
  // (other seats in the way are removed later).
  const used = new Set(Object.values(b.objects).flat());
  const seats = b.heavy.filter(h => used.has(h)).map(h => {
    const p = b.poses.get(h.id)!;
    return {cx: p.pos[0], cy: p.pos[1], hx: h.half[0] + 0.05, hy: h.half[1] + 0.05, yaw: 0} as Rect;
  });
  const free = (layout: RoomLayout | undefined, x: number, y: number, yaw: number, ignore: string[]) => {
    const rect: Rect = {cx: x, cy: y, hx: footprint[0] + 0.03, hy: footprint[1] + 0.03, yaw};
    if (seats.some(sr => overlaps(rect, sr))) return false;
    if (layout) return layout.floorFree(rect, ignore) && !layout.keepouts.some(k => overlaps(rect, k) && false);
    return b.scene.plan.rooms.some(r => contains({cx: (r.inner[0] + r.inner[2]) / 2, cy: (r.inner[1] + r.inner[3]) / 2, hx: (r.inner[2] - r.inner[0]) / 2, hy: (r.inner[3] - r.inner[1]) / 2, yaw: 0}, x, y, 0.3));
  };
  if (b.def.start && b.rooms[b.def.start]) {
    const room = b.rooms[b.def.start];
    const layout = layouts.find(l => l.room.id === room.id);
    const [x0, y0, x1, y1] = room.inner;
    for (let t = 0; t < 60; t++) {
      const x = rand.float(x0 + 0.5, x1 - 0.5), y = rand.float(y0 + 0.5, y1 - 0.5);
      const yaw = Math.atan2((y0 + y1) / 2 - y, (x0 + x1) / 2 - x);
      if (free(layout, x, y, yaw, []) && lowestTorso(b, robot, layout, [x, y], yaw) <= robot.envelope.lift) { b.robot = {pos: [r4(x), r4(y), 0], yaw: r4(yaw), room: room.id}; return; }
    }
    throw new BindError(`no free floor for the robot in ${room.id}`);
  }
  const anchor = b.anchor;
  if (!anchor) {
    const room = b.scene.plan.rooms[0];
    b.robot = {pos: [(room.inner[0] + room.inner[2]) / 2, (room.inner[1] + room.inner[3]) / 2, 0], yaw: 0, room: room.id};
    return;
  }
  // Counter appliances: stand in front of their host; doors and windows: in their room.
  const hostId = anchor.params.host as string | undefined;
  const floor = hostId ? b.scene.fixtures.find(f => f.id === hostId) ?? anchor : anchor;
  const layout = layouts.find(l => l.room.id === anchor.room);
  const [ax, ay] = [anchor.pos[0] - floor.pos[0], anchor.pos[1] - floor.pos[1]];
  const [u] = rot2(ax, ay, -floor.yaw);
  const depth = anchor.kind === "door" || anchor.kind === "window" || anchor.kind === "light_switch" ? 0.05 : 0;
  const yaw = floor.yaw + Math.PI / 2;
  const facing = yaw;
  // Wall-mounted anchors above counters: stand beyond the base units below.
  const below = floor.mount === "wall" && floor.elevation > 0.5 ? Math.max(0, 0.62 - floor.d) : 0;
  const standoff = robot.envelope.standoff + footprint[0] + depth + below;
  // Stand beside drawers and doors that open toward the robot; centred otherwise.
  const swings = Object.values(anchor.arts).some(a => ["drawer", "dropdown", "rack", "door"].includes(a.kind)) && robot.base === "fixed";
  // (Wide anchors with several doors, wide robots: offsets out to beside the anchor.)
  const beside = Math.max(1.0, anchor.w / 2 + Math.max(robot.envelope.home.y, robot.footprint[1]) + 0.1);
  const offsets = swings ? [0.4, -0.4, 0.55, -0.55, 0.7, -0.7, 0.85, -0.85, 0.3, -0.3, 0, 0.15, -0.15, 1.0, -1.0, beside, -beside]
    : [0, 0.15, -0.15, 0.3, -0.3, 0.45, -0.45, 0.6, -0.6, 0.75, -0.75];
  // Among free stations, take the one that best reaches the task's fixtures (the first
  // free one per lateral offset, ties broken by the preference order).
  const targets3 = fixturePoints(b);
  const targets = targets3;
  // The robot (base plus the arm reaching forward) stays out of the floor area swept by
  // the task's doors, drawers and racks when they open.
  const swept = sweptAreas(b, [anchor, floor]);
  const tall = (layout?.footprints ?? []).filter(f => f.h > 1.3).map(f => ({...f.rect, hx: f.rect.hx + 0.03, hy: f.rect.hy + 0.03}));
  const mountZ = robot.envelope.shoulder - 0.3;
  const clear = (p: V3, yaw = facing) => {
    // The base up to the mount, and the arm reaching forward above it in its home pose.
    const [bx, by] = rot2(0.05, 0, yaw);
    const base = {rect: {cx: p[0] + bx, cy: p[1] + by, hx: footprint[0] + 0.05, hy: footprint[1] + 0.02, yaw}, z0: 0, z1: mountZ};
    // The arm's measured home-pose box, from the lowest it can be (lowest feasible pedestal
    // or torso height at this spot; the height itself is chosen after the station) up.
    const lowestArm = robot.base === "fixed" ? lowestMount(b, layout, p, yaw) + b.home.dz
      : robot.envelope.shoulder - 0.3 + lowestTorso(b, robot, layout, p, yaw) + b.home.dz;
    const arm = {rect: armRect(b, p, yaw, true), z0: Math.max(0.3, lowestArm - 0.03), z1: 2.2};
    if (swept.some(s => [base, arm].some(r => s.z1 > r.z0 && s.z0 < r.z1 && overlaps(r.rect, s.rect)))) return false;
    // The arm reaches forward at shoulder height: keep it out of tall furniture.
    return !tall.some(t => overlaps(arm.rect, t));
  };
  let best: {p: V3; score: number; yaw: number} | undefined;
  // The robot must not stand where the task's doors and drawers swing; a blocked
  // station means a new scene.
  for (const strict of [true]) {
    offsets.forEach((du, rank) => {
      // Mobile robots may start further back: they drive up to the task.
      // (Fixed arms standing back clear the counter with their home pose, so the pedestal
      // can go low for low drawers and racks.)
      for (const extra of robot.base === "fixed" ? [0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8] : [0, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.1]) {
        const p = floor.front(standoff + extra, u + du);
        // Fixed arms may also stand turned toward the anchor (wide robots beside a fridge).
        const turned = Math.atan2(anchor.pos[1] - p[1], anchor.pos[0] - p[0]);
        const yaws = robot.base === "fixed" && Math.abs(Math.atan2(Math.sin(turned - yaw), Math.cos(turned - yaw))) > 0.1 ? [yaw, turned] : [yaw];
        let found = false;
        yaws.forEach((y, k) => {
          if (!free(layout, p[0], p[1], y, [floor.id, anchor.id])) return;
          if (strict && !clear(p, y)) return;
          // Mobile arms must clear the furniture in front at some torso height.
          if (robot.base !== "fixed" && lowestTorso(b, robot, layout, p, y) > robot.envelope.lift) return;
          // Fixed arms: the reach excess at the best feasible pedestal height for this
          // spot (standing back lets the pedestal go lower without the arm hitting the
          // counter). Mobile robots: just stay close.
          const score = robot.base === "fixed"
            ? fixedReach(b, robot, targets3, p, y, layout) * 10 + rank * 0.01 + extra * 0.02 + k * 0.03
            : targets.reduce((m, q) => Math.max(m, Math.hypot(q[0] - p[0], q[1] - p[1])), 0) + rank * 0.02 + extra * 0.1;
          if (!best || score < best.score) best = {p, score, yaw: y};
          found = true;
        });
        if (found && robot.base !== "fixed") break;
      }
    });
    if (best) break;
  }
  // Mobile bases drive to the task: start on any free floor of the room, facing the anchor,
  // nearest the spot in front of it first.
  if (!best && robot.base !== "fixed") {
    const room = b.scene.plan.rooms.find(x => x.id === anchor.room);
    const front = floor.front(standoff + 0.3, u);
    const spots: {p: V3; yaw: number; d: number}[] = [];
    if (room) {
      const [x0, y0, x1, y1] = room.inner;
      for (let x = x0 + footprint[0] + 0.05; x <= x1 - footprint[0] - 0.05; x += 0.1) {
        for (let y = y0 + footprint[1] + 0.05; y <= y1 - footprint[1] - 0.05; y += 0.1) {
          const facing = Math.atan2(anchor.pos[1] - y, anchor.pos[0] - x);
          spots.push({p: [x, y, 0], yaw: facing, d: Math.hypot(x - front[0], y - front[1])});
        }
      }
    }
    spots.sort((a, c) => a.d - c.d);
    const spot = spots.find(s => free(layout, s.p[0], s.p[1], s.yaw, [floor.id, anchor.id]) && clear(s.p, s.yaw) && lowestTorso(b, robot, layout, s.p, s.yaw) <= robot.envelope.lift);
    if (spot) {
      b.robot = {pos: [r4(spot.p[0]), r4(spot.p[1]), 0], yaw: r4(spot.yaw), room: anchor.room};
      return;
    }
  }
  if (!best) throw new BindError(`no free floor in front of ${anchor.id}`);
  b.robot = {pos: [r4(best.p[0]), r4(best.p[1]), 0], yaw: r4(best.yaw), room: anchor.room};
}

/// The floor area under the robot's arm in its home pose (forward of the base).
function armRect(b: Bound, pos: number[] = b.robot.pos, yaw = b.robot.yaw, column = false): Rect {
  // With `column`, back over the base too (the elbow can rise above it).
  const {x1, y} = b.home;
  const x0 = column ? -0.1 : b.home.x0;
  const [ax, ay] = rot2((x0 + x1) / 2, 0, yaw);
  return {cx: pos[0] + ax, cy: pos[1] + ay, hx: (x1 - x0) / 2 + 0.03, hy: y + 0.03, yaw};
}

/// The lowest pedestal height at which the arm's home pose clears the furniture below it
/// (and the objects placed there).
function lowestMount(b: Bound, layout: RoomLayout | undefined, pos: number[], yaw: number): number {
  const under = underArm(b, layout, pos, yaw);
  const objects = pos === b.robot.pos ? b.robot.minMount ?? 0 : 0;
  return Math.max(MOUNT_RANGE[0], under - b.home.dz + ARM_CLEARANCE, objects);
}

/// Height of the furniture under the arm's home pose from `pos` (0 if none).
function underArm(b: Bound, layout: RoomLayout | undefined, pos: number[], yaw: number): number {
  // The fixture geometry itself (knob panels and backguards stand above a range's top),
  // up to the height of tall furniture, which stations avoid separately.
  const rect = armRect(b, pos, yaw);
  const box = corners(rect);
  const [x0, x1] = [Math.min(...box.map(c => c[0])), Math.max(...box.map(c => c[0]))];
  const [y0, y1] = [Math.min(...box.map(c => c[1])), Math.max(...box.map(c => c[1]))];
  const geometry = obstacles(b, b.q0).filter(o => o.hi[2] <= 1.3 && o.lo[0] < x1 && o.hi[0] > x0 && o.lo[1] < y1 && o.hi[1] > y0).map(o => o.hi[2]);
  void layout;
  return Math.max(0, ...geometry);
}

/// Lowest torso lift at which a mobile arm's home pose clears the furniture under it.
function lowestTorso(b: Bound, robot: Embodiment, layout: RoomLayout | undefined, pos: number[], yaw: number): number {
  const under = underArm(b, layout, pos, yaw);
  const mount = robot.envelope.shoulder - 0.3;
  return under > 0 ? Math.max(0, under + ARM_CLEARANCE - (mount + b.home.dz)) : 0;
}

/// A side table beside a fixed arm, within its reach and clear of the task's swinging
/// parts, added to the scene on first use (undefined if there is no room).
function stagingTable(b: Bound, robot: Embodiment, rand: Rand): Fixture | undefined {
  if (b.staging !== undefined) return b.staging || undefined;
  b.staging = false;
  const layout = b.scene.furnishing.layouts.find(l => l.room.id === b.robot.room);
  if (!layout) return undefined;
  const fx = KINDS["end_table"].make("staging_table", {rand, look: b.scene.look, room: b.robot.room});
  fx.clearance = 0;
  const robotRect: Rect = {cx: b.robot.pos[0], cy: b.robot.pos[1], hx: robot.footprint[0] + 0.05, hy: robot.footprint[1] + 0.05, yaw: b.robot.yaw};
  const swept = b.anchor ? sweptAreas(b, [b.anchor]) : [];
  // Fixed arms: right beside the arm, within reach. Mobile bases: anywhere near the start
  // (they drive over), clear of where the robot stands.
  const spots: [number, number][] = robot.base === "fixed" ? [] : Array.from({length: 40}, (_, k) => [rand.float(-1.5, 1.5), rand.float(-1.5, 1.5)] as [number, number])
    .filter(([fwd, lat]) => Math.abs(fwd) > robot.footprint[0] + 0.35 || Math.abs(lat) > robot.footprint[1] + 0.35);
  if (robot.base === "fixed") for (const side of rand.shuffle([-1, 1])) for (const fwd of [0.15, 0.3, 0, 0.45]) spots.push([fwd, side * (robot.footprint[1] + 0.06 + fx.w / 2)]);
  {
    for (const [fwd, lateral] of spots) {
      const [dx, dy] = rot2(fwd, lateral, b.robot.yaw);
      fx.place([b.robot.pos[0] + dx, b.robot.pos[1] + dy, 0], b.robot.yaw);
      const fp = fx.footprint();
      // Free floor (the robot itself stands in the counters' clearance zones, so those do
      // not apply), clear of the robot and of what the task swings open.
      if (!layout.floorFree(fp) || !layout.inside(fp, 0.02) || overlaps(fp, robotRect) || swept.some(sw => overlaps(fp, sw.rect))) continue;
      // Clear of the chairs and stools standing about.
      if (b.heavy.some(h => { const p = b.poses.get(h.id); return !!p && overlaps(fp, {cx: p.pos[0], cy: p.pos[1], hx: h.half[0] + 0.03, hy: h.half[1] + 0.03, yaw: 0}); })) continue;
      if (robot.base === "fixed" && fixedReach(b, robot, [fx.regionPose("top", b.q0).pos], b.robot.pos, b.robot.yaw, layout) > 0) continue;
      layout.commit(fx);
      b.scene.fixtures.push(fx);
      obstacleCache.delete(b);
      b.staging = fx;
      return fx;
    }
  }
  return undefined;
}

/// Horizontal distance from the nearest arm's shoulder of a robot at `pos` (facing `yaw`) to `p`.
function armDistance(robot: Embodiment, pos: number[], yaw: number, p: number[]): number {
  return Math.min(...robot.envelope.shoulders.map(([sx, sy]) => {
    const [ox, oy] = rot2(sx, sy, yaw);
    return Math.hypot(p[0] - pos[0] - ox, p[1] - pos[1] - oy);
  }));
}

/// Worst reach excess over `points` from a fixed arm at `pos`, at its best pedestal height.
function fixedReach(b: Bound, robot: Embodiment, points: V3[], pos: number[], yaw: number, layout: RoomLayout | undefined): number {
  const lowest = lowestMount(b, layout, pos, yaw);
  let best = Infinity;
  for (let m = lowest; m <= MOUNT_RANGE[1] + 1e-6; m += 0.05) {
    const sh = m + 0.3;
    const worst = Math.max(0, ...points.map(p => Math.hypot(armDistance(robot, pos, yaw, p), p[2] - sh) - robot.envelope.reach));
    best = Math.min(best, worst);
  }
  return best;
}

/// Floor rectangles swept by the task's articulations on `owners` between closed and open.
function sweptAreas(b: Bound, owners: Fixture[]): {rect: Rect; z0: number; z1: number}[] {
  const arts: Articulation[] = [];
  for (const refs of Object.values(b.arts)) for (const a of refs) if (owners.includes(a.owner as Fixture)) arts.push(a.art);
  for (const refs of Object.values(b.controls)) for (const c of refs) if (owners.includes(c.owner)) arts.push(c.art);
  const out: {rect: Rect; z0: number; z1: number}[] = [];
  for (const a of arts) {
    if (!["door", "drawer", "dropdown", "rack", "lid", "sliding_door", "flipup"].includes(a.kind)) continue;
    const owner = owners.find(o => Object.values(o.arts).includes(a))!;
    const site = a.handle ? a.part.sites.find(s => s.name === a.handle) : undefined;
    const handle = (site?.pos as number[] | undefined) ?? [0, 0, 0];
    // The part's extent: its box geoms' corners in the part frame (plus the handle).
    const corners: number[][] = [[0, 0, 0], handle];
    for (const g of a.part.geoms) {
      const gp = g.attrs.pos as number[] | undefined, gs = g.attrs.size as number[] | undefined;
      if (!gp || !gs || g.attrs.type !== "box") continue;
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) corners.push([gp[0] + sx * gs[0], gp[1] + sy * gs[1], gp[2] + sz * gs[2]]);
    }
    const pts: V3[] = [];
    for (const f of [0, 0.25, 0.5, 0.75, 1]) {
      const pose = owner.partPose(a.part, {...b.q0, [a.name]: a.closed + (a.open - a.closed) * f});
      for (const c of corners) {
        const w = qrot(pose.quat, c);
        pts.push([pose.pos[0] + w[0], pose.pos[1] + w[1], pose.pos[2] + w[2]]);
      }
    }
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    // Height band of the moving part: tall doors span the floor to their top.
    const tall = a.kind === "door" && owner.kind === "door";
    const zs = pts.map(p => p[2]);
    const z0 = tall ? 0 : Math.min(...zs) - 0.25, z1 = tall ? 2.2 : Math.max(...zs) + 0.25;
    out.push({rect: {cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, hx: (x1 - x0) / 2 + 0.04, hy: (y1 - y0) / 2 + 0.04, yaw: 0}, z0, z1});
  }
  return out;
}

/// Horizontal positions of the task's fixture regions and handles (station scoring).
/// Articulation and control roles the goal operates (opens, closes, sets, turns, presses).
function operatedRoles(def: TaskDef): Set<string> {
  const operated = new Set<string>();
  const walk = (p: Pred) => {
    if ("xs" in p) p.xs.forEach(walk);
    else if (p.p === "not") walk(p.x);
    else if (p.p === "open" || p.p === "closed" || p.p === "set") operated.add(p.a);
    else if (p.p === "turned_on" || p.p === "turned_off" || p.p === "pressed") operated.add(p.c);
  };
  walk(def.goal);
  return operated;
}

function fixturePoints(b: Bound): V3[] {
  const pts: V3[] = [];
  const operated = operatedRoles(b.def);
  for (const refs of Object.values(b.regions)) for (const ref of refs.slice(0, 2)) if (ref.owner instanceof Fixture) pts.push(ref.owner.regionPose(ref.key, b.q0).pos);
  // Articulations and controls by their handles (a drop-down door's hinge is at the floor).
  for (const [role, refs] of Object.entries(b.arts)) if (operated.has(role)) for (const a of refs.slice(0, 2)) if (a.owner instanceof Fixture) pts.push(handlePoint(b, a.owner, a.art));
  for (const [role, refs] of Object.entries(b.controls)) if (operated.has(role)) for (const c of refs.slice(0, 2)) pts.push(handlePoint(b, c.owner, c.art));
  return pts;
}

/// For a fixed arm at its station: re-pick each single-choice region, articulation and
/// control role among its candidates, at random among those within reach (or the
/// closest). Returns whether anything changed.
function reachableChoices(b: Bound, robot: Embodiment, rand: Rand): boolean {
  const layout = b.scene.furnishing.layouts.find(l => l.room.id === b.robot.room);
  const excess = (p: V3) => fixedReach(b, robot, [p], b.robot.pos, b.robot.yaw, layout);
  let changed = false;
  const pick = <T>(name: string, current: T[], found: T[] | undefined, point: (x: T) => V3 | undefined) => {
    if (!found || found.length < 2 || current.length !== 1) return current;
    const scored = found.map(x => ({x, e: (() => { const p = point(x); return p ? excess(p) : Infinity; })()}));
    const ok = scored.filter(s => s.e < 0.02);
    const chosen = ok.length ? (ok.some(s => s.x === current[0]) ? current[0] : rand.fork(name).choice(ok).x)
      : scored.slice().sort((a, c) => a.e - c.e)[0].x;
    if (chosen !== current[0]) changed = true;
    return [chosen];
  };
  for (const [name, role] of Object.entries(b.def.roles)) {
    if (role.role === "region" && !role.set) {
      b.regions[name] = pick(name, b.regions[name], b.candidates[name], ref => ref.owner instanceof Fixture ? closestPoint(b, ref, [b.robot.pos[0], b.robot.pos[1], robot.envelope.shoulder]) : undefined);
    }
    if (role.role === "art" && !role.set) {
      b.arts[name] = pick(name, b.arts[name], b.artCandidates[name], a => a.owner instanceof Fixture ? handlePoint(b, a.owner, a.art) : undefined);
    }
    if (role.role === "control" && !role.set) {
      b.controls[name] = pick(name, b.controls[name], b.ctlCandidates[name], c => handlePoint(b, c.owner, c.art));
    }
  }
  return changed;
}

/// The point of a region (shrunk to 80%) closest to `from`.
function closestPoint(b: Bound, ref: RegionRef, from: V3): V3 {
  const pose = regionPose(b, ref);
  const inv: Q = [pose.quat[0], -pose.quat[1], -pose.quat[2], -pose.quat[3]];
  const loc = qrot(inv, [from[0] - pose.pos[0], from[1] - pose.pos[1], from[2] - pose.pos[2]]);
  const clamped = loc.map((v, i) => Math.max(-ref.region.half[i] * 0.8, Math.min(ref.region.half[i] * 0.8, v)));
  const w = qrot(pose.quat, clamped);
  return [pose.pos[0] + w[0], pose.pos[1] + w[1], pose.pos[2] + w[2]];
}

/// World position of an articulation's handle site (its part origin without one).
function handlePoint(b: Bound, owner: Owner, a: Articulation): V3 {
  const site = a.handle ? a.part.sites.find(s => s.name === a.handle) : undefined;
  const local = (site?.pos as number[] | undefined) ?? [0, 0, 0];
  const pose = owner instanceof Fixture ? owner.partPose(a.part, b.q0) : compose({pos: b.poses.get(owner.id)?.pos ?? [0, 0, 0], quat: b.poses.get(owner.id)?.quat ?? [1, 0, 0, 0]}, a.part.rootPose(b.q0));
  const w = qrot(pose.quat, local);
  return [pose.pos[0] + w[0], pose.pos[1] + w[1], pose.pos[2] + w[2]];
}

/// Whether every role region and handle is inside the robot's envelope from its station.
function reach(b: Bound, robot: Embodiment) {
  const {shoulder: sz} = robot.envelope;
  const shoulder: V3 = [b.robot.pos[0], b.robot.pos[1], sz];
  const points: V3[] = [];
  const labels: string[] = [];
  // Regions: their closest point to the shoulder (the gripper only has to get inside).
  const names = (p: Pred): string[] => {
    if ("xs" in p) return p.xs.flatMap(names);
    if (p.p === "not") return names(p.x);
    return [(p as {r?: string}).r, (p as {frame?: string}).frame].filter((x): x is string => !!x);
  };
  const goalRegions = new Set(flatten([b.def.goal]).flatMap(names));
  for (const [role, refs] of Object.entries(b.regions)) for (const ref of (goalRegions.has(role) ? refs.slice(0, 4) : [])) {
    const pose = regionPose(b, ref);
    const inv: Q = [pose.quat[0], -pose.quat[1], -pose.quat[2], -pose.quat[3]];
    const loc = qrot(inv, [shoulder[0] - pose.pos[0], shoulder[1] - pose.pos[1], shoulder[2] - pose.pos[2]]);
    const clamped = loc.map((v, i) => Math.max(-ref.region.half[i] * 0.8, Math.min(ref.region.half[i] * 0.8, v)));
    const w = qrot(pose.quat, clamped);
    points.push([pose.pos[0] + w[0], pose.pos[1] + w[1], pose.pos[2] + w[2]]);
    labels.push("region:" + ref.region.name);
  }
  // Articulations: their handles.
  const handle = (owner: Owner, a: Articulation): V3 => {
    const site = a.handle ? a.part.sites.find(s => s.name === a.handle) : undefined;
    const local = (site?.pos as number[] | undefined) ?? [0, 0, 0];
    const pose = owner instanceof Fixture ? owner.partPose(a.part, b.q0) : compose({pos: b.poses.get(owner.id)?.pos ?? [0, 0, 0], quat: b.poses.get(owner.id)?.quat ?? [1, 0, 0, 0]}, a.part.rootPose(b.q0));
    const w = qrot(pose.quat, local);
    return [pose.pos[0] + w[0], pose.pos[1] + w[1], pose.pos[2] + w[2]];
  };
  // Articulations and controls the goal operates (not ones that only set the scene up, such
  // as a dishwasher door that starts open), plus closed doors in front of goal regions.
  const operated = operatedRoles(b.def);
  const gates: {owner: Owner; art: Articulation}[] = [];
  for (const [role, refs] of Object.entries(b.regions)) {
    if (!goalRegions.has(role)) continue;
    for (const ref of refs.slice(0, 4)) {
      const gate = ref.region.access ? ref.owner.arts[ref.region.access] : undefined;
      if (gate && Math.abs((b.q0[gate.name] ?? gate.closed) - gate.closed) < 0.1) gates.push({owner: ref.owner, art: gate});
    }
  }
  for (const [role, refs] of Object.entries(b.arts)) if (operated.has(role)) for (const a of refs.slice(0, 4)) { points.push(handle(a.owner, a.art)); labels.push("art:" + a.art.name); }
  for (const g of gates) { points.push(handle(g.owner, g.art)); labels.push("art:" + g.art.name); }
  for (const [role, refs] of Object.entries(b.controls)) if (operated.has(role)) for (const c of refs.slice(0, 4)) { points.push(handle(c.owner, c.art)); labels.push("control:" + c.art.name); }
  for (const os of Object.values(b.objects)) for (const o of os) { const p = b.poses.get(o.id); if (p && !o.heavy) { points.push(p.pos); labels.push("object:" + o.id); } }
  const yaw = b.robot.yaw;
  const mobile = robot.base === "holonomic";
  const excess = (sh: number, lift: number) => Math.max(0, ...points.map(p => {
    const dz = p[2] < sh ? p[2] - sh : Math.max(0, p[2] - sh - lift);
    return Math.max(Math.hypot(armDistance(robot, b.robot.pos, yaw, p), dz) - robot.envelope.reach, 0);
  }));
  if (!mobile) {
    // Fixed arms: the pedestal height that brings every point closest to the envelope,
    // but high enough that the arm's home pose clears the furniture in front of it.
    const layout = b.scene.furnishing.layouts.find(l => l.room.id === b.robot.room);
    const lowest = lowestMount(b, layout, b.robot.pos, b.robot.yaw);
    let best = Math.max(lowest, robot.envelope.shoulder - 0.3), score = Infinity;
    for (let m = lowest; m <= MOUNT_RANGE[1] + 1e-6; m += 0.05) {
      const x = excess(m + 0.3, 0) + Math.abs(m - (robot.envelope.shoulder - 0.3)) * 0.01;
      if (x < score) { score = x; best = m; }
    }
    b.robot.mount = r4(best);
  } else {
    // Mobile bases start with the torso at the median task height.
    const zs = points.map(p => p[2]).sort((a, c) => a - c);
    const mid = zs.length ? zs[Math.floor(zs.length / 2)] : robot.envelope.shoulder;
    // ... but high enough that the arm's home pose clears the furniture in front of it.
    const layout = b.scene.furnishing.layouts.find(l => l.room.id === b.robot.room);
    const lowest = lowestTorso(b, robot, layout, b.robot.pos, b.robot.yaw);
    b.robot.torso = r4(Math.min(robot.envelope.lift, Math.max(lowest, mid - robot.envelope.shoulder)));
  }
  let worst = 0, worstLabel = "";
  points.forEach((p, i) => {
    // A sphere around the nearest arm's shoulder (raised by the torso lift on mobile bases).
    const shoulder = mobile ? robot.envelope.shoulder : (b.robot.mount ?? 0) + 0.3, lift = robot.envelope.lift;
    const dz = p[2] < shoulder ? p[2] - shoulder : Math.max(0, p[2] - shoulder - lift);
    const excess = Math.max(Math.hypot(armDistance(robot, b.robot.pos, yaw, p), dz) - robot.envelope.reach, 0);
    if (excess > worst) { worst = excess; worstLabel = `${labels[i]} (dz ${r4(dz)})`; }
  });
  b.reach = {ok: mobile || b.def.reach !== "station" ? true : worst < 0.05, worst: r4(worst), points: points.length, limit: worstLabel};
}

export {flatten};
