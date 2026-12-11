// Goal compilation: predicates over bound roles become task expressions (success,
// latched sub-goals and a stage reward), goal-state targets for validation, and
// language instructions.
import {e, task, type Expr} from "mjcf";
import {Bound, RegionRef, regionPose, placeObject, flatten, freeSpot} from "./bind.ts";
import {Pred, TaskDef} from "./dsl.ts";
import {Obj} from "../objects/object.ts";
import {Fixture} from "../lib/fixture.ts";
import {Articulation} from "../lib/part.tsx";
import {Rand} from "../lib/rand.ts";
import {qrot, r4, Rect, V3, yawQuat, Q, values, copyMap} from "../lib/math.ts";


const centre = (o: Obj): Expr => e.add(e.pos("body", o.part.name), e.rotate(e.quat("body", o.part.name), o.offset));
/// A point just above the object's bottom (robust for tall objects on slabs).
const foot = (o: Obj): Expr => e.sub(centre(o), [0, 0, Math.max(0, o.half[2] - 0.015)]);
const local = (point: Expr, site: string): Expr => e.rotate(e.qinv(e.quat("site", site)), e.sub(point, e.pos("site", site)));
const within = (point: Expr, ref: RegionRef, slack: number[]): Expr =>
  e.all(e.le(e.abs(local(point, ref.region.name)), ref.region.half.map((h, i) => r4(h + slack[i]))));
/// A control's switching point as a fraction of its travel from closed to open. The
/// threshold is a distance from the closed position, so it holds for controls turning in
/// either direction (a cold tap opens toward negative angles).
const onFraction = (c: {control: {threshold: number}; art: Articulation}) =>
  r4(Math.abs(c.control.threshold - c.art.closed) / Math.abs(c.art.open - c.art.closed));
const frac = (a: Articulation): Expr => e.div(e.sub(e.qpos(a.name), a.closed), r4(a.open - a.closed));
const anyOf = (xs: Expr[]): Expr => xs.length === 1 ? xs[0] : xs.reduce((s, x) => e.or(s, x));
const allOf = (xs: Expr[]): Expr => xs.length === 1 ? xs[0] : xs.reduce((s, x) => e.and(s, x));

export type Compiled = {subgoals: [string, Expr][]; teleportable: boolean; targets: number};

export function compileTask(b: Bound, rand: Rand): Compiled {
  const def = b.def;
  let stateCount = 0;
  let teleportable = true;
  const latch = (name: string, value: Expr) => task.state(`${name}_${stateCount++}`, 0, e.maximum(e.state(`${name}_${stateCount - 1}`), e.float(value)));

  const objs = (role: string): Obj[] => {
    // "role#i" names one instance of a multi-object role (used by count).
    if (role.includes("#")) {
      const [base, i] = role.split("#");
      return [objs(base)[Number(i)]];
    }
    const os = b.objects[role];
    if (!os) throw new Error(`Task ${def.id}: unknown object role ${role}`);
    return os;
  };
  const regions = (role: string): RegionRef[] => {
    const rs = b.regions[role];
    if (!rs) throw new Error(`Task ${def.id}: unknown region role ${role}`);
    return rs;
  };
  const artsOf = (role: string): Articulation[] => (b.arts[role] ?? b.controls[role]?.map(c => c.art) ?? (() => { throw new Error(`Task ${def.id}: unknown articulation role ${role}`); })()).map(a => "art" in a ? (a as {art: Articulation}).art : a as Articulation);
  const ctrls = (role: string) => {
    const cs = b.controls[role];
    if (!cs) throw new Error(`Task ${def.id}: unknown control role ${role}`);
    return cs;
  };
  const anchorFrame = (role: string): {x: V3; y: V3} => {
    const fxr = b.fixtures[role] ?? (b.regions[role]?.[0]?.owner instanceof Fixture ? b.regions[role][0].owner as Fixture : undefined);
    const pose = b.regions[role] ? regionPose(b, b.regions[role][0]) : fxr ? {pos: fxr.pos, quat: yawQuat(fxr.yaw)} : {pos: [0, 0, 0] as V3, quat: [1, 0, 0, 0] as Q};
    return {x: qrot(pose.quat, [1, 0, 0]), y: qrot(pose.quat, [0, 1, 0])};
  };
  const pointOf = (role: string): Expr[] => b.objects[role] ? objs(role).map(centre) : regions(role).map(r => e.pos("site", r.region.name));

  const expr = (p: Pred): Expr => {
    switch (p.p) {
      case "in": return allOf(objs(p.o).map(o => anyOf(regions(p.r).filter(r => r.owner !== o).map(r => within(foot(o), r, [0.012, 0.012, 0.02])))));
      // On a surface: the foot inside the slab and resting near its bottom (not inside an
      // appliance standing on the counter, not held above it).
      case "on": return allOf(objs(p.o).map(o => anyOf(regions(p.r).filter(r => r.owner !== o).map(r =>
        e.and(within(foot(o), r, [0.015, 0.015, 0.03]), e.lt(e.index(local(foot(o), r.region.name), 2), r4(-r.region.half[2] + 0.04)))))));
      case "moved": return allOf(objs(p.o).map(o => {
        const p0 = b.poses.get(o.id)?.pos ?? [0, 0, 0];
        return e.gt(e.norm(e.mul(e.sub(e.pos("body", o.part.name), p0), [1, 1, 0])), p.d);
      }));
      case "open": return allOf(artsOf(p.a).map(a => e.ge(frac(a), p.f ?? 0.7)));
      case "closed": return allOf(artsOf(p.a).map(a => e.le(frac(a), 0.08)));
      case "turned_on": return allOf(ctrls(p.c).map(c => e.ge(frac(c.art), onFraction(c))));
      case "turned_off": return allOf(ctrls(p.c).map(c => e.lt(frac(c.art), onFraction(c))));
      case "pressed": {
        const pushed = allOf(ctrls(p.c).map(c => e.ge(frac(c.art), 0.6)));
        return latch("pressed", p.when ? e.and(pushed, expr(p.when)) : pushed);
      }
      case "set": return allOf(artsOf(p.a).map(a => e.lt(e.abs(e.sub(frac(a), p.v)), 0.12)));
      case "upright": return allOf(objs(p.o).map(o => e.gt(e.dot(e.rotate(e.quat("body", o.part.name), [0, 0, 1]), [0, 0, 1]), 0.85)));
      case "lifted": teleportable = false; return allOf(objs(p.o).map(o => e.gt(e.index(centre(o), 2), r4((b.poses.get(o.id)?.pos[2] ?? 0) + (p.dz ?? 0.08)))));
      case "near": return allOf(objs(p.a).map(o => anyOf(pointOf(p.b).map(q => e.lt(e.norm(e.sub(centre(o), q)), p.d ?? 0.15)))));
      case "stacked": return allOf(objs(p.a).map(a => anyOf(objs(p.b).filter(x => x !== a).map(c => {
        const d = e.sub(centre(a), centre(c));
        const xy = e.norm(e.mul(d, [1, 1, 0]));
        const dz = e.index(d, 2);
        const span = a.half[2] + c.half[2];
        return e.and(e.lt(xy, r4(Math.max(c.half[0], c.half[1]) * 0.8)), e.and(e.gt(dz, r4(span * 0.25)), e.lt(dz, r4(span + 0.04))));
      }))));
      case "left_of": {
        const {x, y} = anchorFrame(p.frame);
        return allOf(objs(p.a).map(a => anyOf(objs(p.b).map(c => {
          const d = e.sub(centre(a), centre(c));
          return e.and(e.lt(e.dot(d, x), -0.03), e.lt(e.abs(e.dot(d, y)), 0.2));
        }))));
      }
      case "ordered": {
        const {x} = anchorFrame(p.frame);
        const os = p.os.flatMap(objs);
        return allOf(os.slice(1).map((o, i) => e.gt(e.dot(e.sub(centre(o), centre(os[i])), x), 0.02)));
      }
      case "wiped": {
        teleportable = false;
        const tool = objs(p.tool)[0];
        const ref = regions(p.r)[0];
        const pose = regionPose(b, ref);
        const [hx, hy, hz] = ref.region.half;
        const vertical = hy < 0.05 && hz > hy;
        const pts: V3[] = [];
        const nu = 4, nv = 3;
        for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
          const u = -hx + (2 * hx * (i + 0.5)) / nu;
          const v = (vertical ? -hz + (2 * hz * (j + 0.5)) / nv : -hy + (2 * hy * (j + 0.5)) / nv);
          const loc = vertical ? [u, -hy, v] : [u, v, -hz];
          const w = qrot(pose.quat, loc);
          pts.push([r4(pose.pos[0] + w[0]), r4(pose.pos[1] + w[1]), r4(pose.pos[2] + w[2])]);
        }
        const states = pts.map(pt => latch("wipe", e.lt(e.norm(e.sub(centre(tool), pt)), 0.07)));
        return e.ge(e.div(states.reduce((s, x) => e.add(s, x)), pts.length), p.frac ?? 0.6);
      }
      case "in_room": {
        const room = b.rooms[p.room];
        if (!room) throw new Error(`Task ${def.id}: unknown room role ${p.room}`);
        const [x0, y0, x1, y1] = room.inner;
        return allOf(objs(p.o).map(o => {
          const c = centre(o);
          return e.and(e.and(e.ge(e.index(c, 0), x0), e.le(e.index(c, 0), x1)), e.and(e.ge(e.index(c, 1), y0), e.le(e.index(c, 1), y1)));
        }));
      }
      case "touch": teleportable = false; return allOf(objs(p.a).map(a => e.contact([{body: a.part.name}], b.objects[p.b] ? objs(p.b).map(o => ({body: o.part.name})) : [])));
      // Negated placements ("not in the box") hold in the goal state when the positive
      // leaves move the object elsewhere; other negations cannot be shown by a target.
      case "not": if (p.x.p !== "in" && p.x.p !== "on") teleportable = false; return e.not(expr(p.x));
      case "all": return allOf(p.xs.map(expr));
      case "any": return anyOf(p.xs.map(expr));
      case "count": {
        // Count instances: a predicate over a multi-object role counts each object.
        const xs = p.xs.flatMap(x => {
          const o = (x as {o?: string}).o;
          return o && b.objects[o] && b.objects[o].length > 1 ? b.objects[o].map((_, i) => ({...x, o: `${o}#${i}`}) as Pred) : [x];
        });
        return e.ge(xs.map(x => e.float(expr(x))).reduce((s, x) => e.add(s, x)), p.k);
      }
      case "seq": {
        let prev: Expr = e.float(true);
        let last: Expr = prev;
        p.xs.forEach(x => {
          const cond = expr(x);
          last = latch("seq", e.and(cond, e.gt(e.float(prev), 0.5)));
          prev = last;
        });
        return e.gt(last, 0.5);
      }
    }
  };

  const top = def.goal.p === "all" ? def.goal.xs : [def.goal];
  const subgoals: [string, Expr][] = top.map((p, i) => [`${i}_${describe(p)}`, expr(p)]);
  for (const [name, x] of subgoals) task.subgoal(name, x);
  task.success(allOf(subgoals.map(s => s[1])));
  task.reward(subgoals.length === 1 ? e.float(subgoals[0][1]) : e.div(subgoals.map(s => e.float(s[1])).reduce((s, x) => e.add(s, x)), subgoals.length));
  const targets = goalTargets(b, rand);
  return {subgoals, teleportable: teleportable && targets.complete, targets: targets.count};
}

const describe = (p: Pred): string => {
  const v = p as Record<string, unknown>;
  const parts = [p.p, v.o, v.a, v.c, v.r, v.b].filter(x => typeof x === "string");
  return parts.join("_").slice(0, 48);
};

/// Goal-state targets: objects at slots in their goal regions, articulations at their
/// goal values, arms at home. `complete` when every goal leaf has a target.
function goalTargets(b: Bound, rand: Rand): {count: number; complete: boolean} {
  const leaves = flatten([b.def.goal]).flatMap(function walk(p: Pred): Pred[] {
    if (p.p === "all" || p.p === "any" || p.p === "count" || p.p === "seq") return p.xs.flatMap(walk);
    return [p];
  });
  const q: Record<string, number> = {...b.q0};
  let complete = true;
  const setArt = (a: Articulation, f: number) => { q[a.name] = r4(a.closed + (a.open - a.closed) * f); };
  const artsOf = (role: string) => (b.arts[role]?.map(x => x.art) ?? b.controls[role]?.map(x => x.art) ?? []);
  for (const p of leaves) {
    // Lids and flaps open fully (past vertical, so they stay open); others most of the way.
    if (p.p === "open") artsOf(p.a).forEach(a => setArt(a, ["lid", "flap", "flipup"].includes(a.kind) ? 1 : Math.min(1, (p.f ?? 0.7) + 0.15)));
    else if (p.p === "closed") artsOf(p.a).forEach(a => setArt(a, 0));
    else if (p.p === "set") artsOf(p.a).forEach(a => setArt(a, p.v));
    else if (p.p === "turned_on") b.controls[p.c].forEach(c => setArt(c.art, 1));
    else if (p.p === "turned_off") b.controls[p.c].forEach(c => setArt(c.art, 0));
    else if (p.p === "pressed") b.controls[p.c].forEach(c => setArt(c.art, 1));
  }
  let count = 0;
  for (const [joint, value] of Object.entries(q)) {
    if (b.q0[joint] === value && !leaves.some(p => "a" in p || "c" in p)) continue;
    task.target(joint, value);
    count++;
  }
  // Objects: a slot in the goal region, evaluated with the goal articulation values.
  const goalBound = {...b, poses: copyMap(b.poses)};
  // Goal placements put objects upright, whatever their starting pose.
  const occupancy = Object.assign(new Map<string, Rect[]>(), {goal: true});
  // Start from the initial footprints, so goal placements do not land on what is
  // already there (a box being unpacked, clutter).
  b.occupancy.forEach((rects, region) => occupancy.set(region, rects.slice()));
  const moved = new Set<string>();
  // Objects that keep their place in the goal state, or already have their goal place:
  // goal placements must not overlap them.
  const objectsOf = (p: Pred): string[] => {
    if ("xs" in p) return p.xs.flatMap(x => objectsOf(x));
    if (p.p === "not") return objectsOf(p.x);
    return [(p as {o?: string}).o, (p as {a?: string}).a, (p as {b?: string}).b, ...((p as {os?: string[]}).os ?? [])]
      .filter((x): x is string => !!x && !!b.objects[x]).flatMap(x => b.objects[x].map(y => y.id));
  };
  const goalObjects = new Set(flatten([b.def.goal]).flatMap(x => objectsOf(x)));
  const staying = () => [...Object.values(b.objects).flat(), ...b.heavy, ...b.distractors].filter(x => !goalObjects.has(x.id) || moved.has(x.id));
  const place = (o: Obj, refs: RegionRef[]) => {
    // Hooks and horizontal rods hold things by hanging, which one goal pose cannot show.
    if (refs.every(r => r.region.tags.includes("hook") || (r.region.tags.includes("rod") && !r.region.tags.includes("paper_towel_holder")))) return false;
    for (const ref of rand.fork(o.id).shuffle(refs)) {
      if (ref.owner === o) continue;
      if (placeObject(goalBound, o, ref, rand.fork(o.id + ref.region.name), occupancy, q, undefined, undefined, false, staying())) { moved.add(o.id); return true; }
    }
    return false;
  };
  // Containers that hold other objects move first so their interiors are known.
  // Containers that hold other objects move first; line-ups before proximity goals.
  const rank = (x: Pred) => (x.p === "in" && !!b.objects[(b.def.roles[(x as {r: string}).r] as {of?: string})?.of ?? ""] ? 1 : 0) + (x.p === "near" ? 2 : 0);
  const ordered = leaves.slice().sort((x, y) => rank(x) - rank(y));
  for (const p of ordered) {
    if (p.p === "in" || p.p === "on") {
      for (const o of b.objects[p.o]) if (!place(o, b.regions[p.r])) complete = false;
    } else if (p.p === "stacked") {
      // Bounding boxes stacked centre over centre (body origins need not be at the centre:
      // a scanned pot's origin is at its base).
      const base = b.objects[p.b][0];
      const bp = goalBound.poses.get(base.id)!;
      const bc = qrot(bp.quat, base.offset);
      let z = bp.pos[2] + bc[2] + base.half[2];
      b.objects[p.a].forEach(o => {
        const oc = qrot(bp.quat, o.offset);
        const centre = [bp.pos[0] + bc[0], bp.pos[1] + bc[1], z + o.half[2] + 0.005];
        goalBound.poses.set(o.id, {pos: [r4(centre[0] - oc[0]), r4(centre[1] - oc[1]), r4(centre[2] - oc[2])], quat: bp.quat, jitter: 0});
        z = centre[2] + o.half[2];
        moved.add(o.id);
      });
    } else if (p.p === "near") {
      const others = b.objects[p.b];
      const ref = others?.[0];
      const target = ref ? goalBound.poses.get(ref.id)?.pos : b.regions[p.b] ? regionPose(goalBound, b.regions[p.b][0], q).pos : undefined;
      if (!target) { complete = false; continue; }
      b.objects[p.a].forEach(o => {
        // An object an earlier goal leaf already arranged keeps that arrangement.
        if (moved.has(o.id)) return;
        // Near a region's centre: resting on its surface, within the distance of the centre.
        if (!ref) {
          const r = b.regions[p.b][0];
          const at = regionPose(goalBound, r, q).pos;
          const d = (p.d ?? 0.15) * 0.6;
          if (placeObject(goalBound, o, r, rand.fork(o.id + "near"), occupancy, q, pos => Math.hypot(pos[0] - at[0], pos[1] - at[1]) > d, {x: at[0], y: at[1], r: d}, false, staying())) moved.add(o.id);
          else complete = false;
          return;
        }
        const cur = goalBound.poses.get(o.id)!;
        // Beside the reference object on the same resting plane (or at a region's centre),
        // on whichever side is clear of objects already arranged.
        const gap = ref ? Math.max(ref.half[0], ref.half[1]) + Math.max(o.half[0], o.half[1]) + 0.02 : 0;
        const z = ref ? target[2] + ref.offset[2] - ref.half[2] + o.half[2] - o.offset[2] + 0.003 : Math.max(cur.pos[2], target[2]) + 0.01;
        if (ref && gap > (p.d ?? 0.15)) { complete = false; return; }
        // A side (and gap within the distance) where it rests on the same surface, clear of
        // fixtures, walls and what is already arranged.
        const room = ((ref!.params as {room?: string}).room) ?? "";
        const spots: number[][] = [];
        for (const g of [gap, gap + 0.02, gap + 0.05]) if (g <= (p.d ?? 0.15) - 0.01 || g === gap) for (const [sx, sy] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) spots.push([target[0] + sx * g, target[1] + sy * g]);
        const spot = spots.find(([x, y]) => freeSpot(goalBound, q, o, {pos: [x, y, z], quat: cur.quat}, room, staying()));
        if (!spot) { complete = false; return; }
        goalBound.poses.set(o.id, {pos: [r4(spot[0]), r4(spot[1]), r4(z)], quat: cur.quat, jitter: 0});
        moved.add(o.id);
      });
    } else if (p.p === "left_of" || p.p === "ordered") {
      // Line objects up along the frame's x axis around their current centroid.
      const os = p.p === "left_of" ? [...b.objects[p.a], ...b.objects[p.b]] : p.os.flatMap(r => b.objects[r]);
      const pose = b.regions[p.frame] ? regionPose(goalBound, b.regions[p.frame][0], q) : {pos: b.fixtures[p.frame].pos, quat: yawQuat(b.fixtures[p.frame].yaw)};
      const x = qrot(pose.quat, [1, 0, 0]);
      const c = os.map(o => goalBound.poses.get(o.id)!.pos).reduce((s, v) => [s[0] + v[0] / os.length, s[1] + v[1] / os.length, Math.max(s[2], v[2])], [0, 0, 0]);
      // Side by side along the frame's x axis: each object's extent along that axis (at its
      // current orientation), 3 cm apart.
      const along = (o: Obj) => {
        const quat = goalBound.poses.get(o.id)!.quat as Q;
        const ox = qrot(quat, [1, 0, 0]), oy = qrot(quat, [0, 1, 0]);
        return Math.abs(ox[0] * x[0] + ox[1] * x[1]) * o.half[0] + Math.abs(oy[0] * x[0] + oy[1] * x[1]) * o.half[1];
      };
      const widths = os.map(o => 2 * along(o) + 0.02);
      const total = widths.reduce((s, w) => s + w, 0);
      const offsets: number[] = [];
      let cursor = -total / 2;
      widths.forEach(w => { offsets.push(cursor + w / 2); cursor += w; });
      // An object an earlier leaf already placed (a plate on its setting) stays put; the
      // others line up around it.
      const pinned = os.findIndex(o => moved.has(o.id));
      const origin = pinned >= 0 ? goalBound.poses.get(os[pinned].id)!.pos : c;
      const shift = pinned >= 0 ? offsets[pinned] : 0;
      const poseAt = (o: Obj, i: number, slide: number) => {
        const k = offsets[i] - shift + slide;
        const cur = goalBound.poses.get(o.id)!;
        // Same resting plane as the line-up's reference.
        const ref = pinned >= 0 ? os[pinned] : o;
        const z = pinned >= 0 ? origin[2] + ref.offset[2] - ref.half[2] + o.half[2] - o.offset[2] + 0.003 : cur.pos[2];
        return {pos: [r4(origin[0] + x[0] * k), r4(origin[1] + x[1] * k), r4(z)] as V3, quat: cur.quat};
      };
      // The line slides along its axis to where every member rests clear of fixtures,
      // walls and other objects (a pinned member keeps its place: no slide then).
      const room = ((os[0].params as {room?: string}).room) ?? "";
      const others = () => staying().filter(xo => !os.includes(xo));
      const slides = pinned >= 0 ? [0] : [0, 0.08, -0.08, 0.16, -0.16, 0.25, -0.25];
      const slide = slides.find(sl => os.every((o, i) => i === pinned || freeSpot(goalBound, q, o, poseAt(o, i, sl), room, others())));
      if (slide === undefined && pinned < 0) complete = false;
      os.forEach((o, i) => {
        if (i === pinned) return;
        goalBound.poses.set(o.id, {...poseAt(o, i, slide ?? 0), jitter: 0});
        moved.add(o.id);
      });
    } else if (p.p === "in_room") {
      const room = b.rooms[p.room];
      const surfaces: RegionRef[] = [];
      for (const f of b.scene.fixtures) if (f.room === room.id) for (const [key, region] of Object.entries(f.regions)) if (region.kind === "surface" && region.tags.includes("top")) surfaces.push({owner: f, key, region});
      for (const o of b.objects[p.o]) if (!place(o, surfaces)) complete = false;
    } else if (p.p === "not" && (p.x.p === "in" || p.x.p === "on")) {
      // Satisfied by the other leaves' placements.
    } else if (["lifted", "wiped", "touch", "not", "moved"].includes(p.p)) {
      complete = false;
    }
  }
  // A sequence that moves the same object twice cannot be shown by one goal state.
  for (const p of leaves.length ? [b.def.goal] : []) {
    const seqs = flatten([p]).filter(x => x.p === "seq") as {xs: Pred[]}[];
    for (const sq of seqs) {
      // Objects, articulations or controls that change twice in a sequence.
      for (const key of ["o", "a", "c"]) {
        const used = sq.xs.flatMap(x => flatten([x])).map(x => (x as Record<string, unknown>)[key]).filter(Boolean);
        if (new Set(used).size < used.length) complete = false;
      }
    }
  }
  for (const id of values(moved)) {
    const o = Object.values(b.objects).flat().find(x => x.id === id)!;
    const p = goalBound.poses.get(id)!;
    task.target(o.joint, [...p.pos, ...p.quat]);
    count++;
  }
  return {count, complete};
}

/// Expand an instruction template: {role} becomes the role's display name.
export function instructions(def: TaskDef, b: Bound, rand: Rand): string[] {
  const label = (role: string): string => {
    if (b.objects[role]) {
      const os = b.objects[role];
      const o = os[0];
      const name = (o.color && os.length === 1 ? o.color + " " : "") + o.label;
      return os.length > 1 ? (new Set(os.map(x => x.label)).size === 1 ? `${os.length} ${plural(o.label)}` : os.map(x => x.label).join(" and ")) : name;
    }
    if (b.fixtures[role]) return b.fixtures[role].kind.replace(/_/g, " ");
    if (b.regions[role]) {
      const ref = b.regions[role][0];
      const owner = ref.owner instanceof Fixture ? ref.owner.kind : ref.owner.label;
      const key = ref.key.replace(/\d+$/, "").replace(/_l\d+$/, "").replace(/_/g, " ").trim();
      return ["top", "interior"].includes(key) ? owner.replace(/_/g, " ") : `${owner.replace(/_/g, " ")} ${key}`.replace(/(\w+) \1/, "$1");
    }
    if (b.rooms[role]) return b.rooms[role].type.replace(/_/g, " ");
    if (b.arts[role]) return b.arts[role][0].key.replace(/\d+$/, "").replace(/_/g, " ");
    if (b.controls[role]) return b.controls[role][0].control.drives.replace(/\d+$/, "").replace(/_/g, " ");
    return role;
  };
  const out = def.instructions.map(t => t.replace(/\{(\w+)\}/g, (_, r) => label(r)));
  return rand.shuffle(out);
}

const plural = (w: string) => (w.endsWith("s") || w.endsWith("sh") || w.endsWith("ch") ? w + "es" : w.endsWith("y") && !/[aeiou]y$/.test(w) ? w.slice(0, -1) + "ies" : w + "s");
