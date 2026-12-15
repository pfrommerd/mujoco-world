// Stage 4: furnishing. Kitchens get wall runs packed from a module grammar (base
// cabinet | drawer stack | sink | dishwasher | range | fridge | pantry) with wall
// cabinets and a hood above, in single-wall, galley, L or U shapes, plus an island in
// large rooms. Other rooms place their recipe against walls, free-standing or on walls;
// countertop fixtures go on host surfaces. Fixtures required by the task are placed
// first and retried hardest.
import {Fixture} from "../lib/fixture.ts";
import {Rand} from "../lib/rand.ts";
import {Look} from "../look/materials.tsx";
import {RoomLayout} from "./layout.ts";
import {KINDS, RECIPES} from "../fixtures/index.ts";
import {Ctx} from "../fixtures/common.tsx";
import {Room} from "../plan/floorplan.ts";
import {Region} from "../lib/part.tsx";
import {overlaps, Rect, rot2, values} from "../lib/math.ts";
import {BASE_D} from "../fixtures/kitchen.tsx";

export type HeavySpec = {category: string; room: string; pos: [number, number]; yaw: number; near?: string};

export type Furnishing = {layouts: RoomLayout[]; fixtures: Fixture[]; heavy: HeavySpec[]; missing: string[]};

let counter = 0;
const nextId = (kind: string) => `${kind}${counter++}`;
const RUN_KINDS = new Set([
  "base_cabinet", "drawer_stack", "corner_unit", "sink", "dishwasher", "range",
  "cooktop", "fridge", "pantry", "wall_cabinet", "hood",
]);

export function furnish(rooms: Room[], required: Record<string, string[]>, look: Look, rand: Rand): Furnishing {
  counter = 0;
  const layouts: RoomLayout[] = [];
  const heavy: HeavySpec[] = [];
  const missing: string[] = [];
  for (const room of rooms) {
    const r = rand.fork(room.id);
    const layout = new RoomLayout(room);
    layouts.push(layout);
    const ctx = (kind: string): Ctx => ({rand: r.fork(kind + counter), look, room: room.id, roomType: room.type});
    const req = required[room.id] ?? [];
    const make = (kind: string, o?: Record<string, unknown>) => KINDS[kind].make(nextId(kind), ctx(kind), o);
    // Home and commercial kitchens are both packed from the run module grammar.
    const isKitchen = room.type === "kitchen" || room.type === "commercial_kitchen";
    if (isKitchen) kitchen(layout, req, make, r.fork("runs"), missing);
    // Required non-run fixtures first, then the recipe.
    const placed = (kind: string) => layout.fixtures.filter(f => f.kind === kind).length;
    const want: [string, boolean][] = [];
    for (const kind of req) if (!isKitchen || !RUN_KINDS.has(kind)) want.push([kind, true]);
    for (const [kind, p, max] of RECIPES[room.type]) {
      const n = r.fork("n" + kind).bool(p) ? 1 + (max > 1 && r.fork("m" + kind).bool(0.4) ? 1 : 0) : 0;
      for (let i = 0; i < Math.min(n, max); i++) want.push([kind, false]);
    }
    // Hosts before counter fixtures; big pieces before small ones.
    const order = (k: string) => (KINDS[k].place === "counter" ? 3 : KINDS[k].place === "wallmount" ? 2 : KINDS[k].place === "free" ? 1 : 0);
    // Hosts before what stands on them; within a stage, required before optional.
    const stage = (k: string) => (KINDS[k].place === "counter" ? 1 : 0);
    want.sort((a, b) => stage(a[0]) - stage(b[0]) || Number(b[1]) - Number(a[1]) || order(a[0]) - order(b[0]));
    for (const [kind, isRequired] of want) {
      if (!KINDS[kind] || KINDS[kind].place === "arch") continue;
      if (!isRequired && req.includes(kind) && placed(kind) > 0) continue;
      if (!isRequired && placed(kind) >= (RECIPES[room.type].find(x => x[0] === kind)?.[2] ?? 1)) continue;
      let ok = false;
      for (let attempt = 0; attempt < (isRequired ? 6 : 2) && !ok; attempt++) {
        const fx = make(kind);
        ok = placeOne(layout, fx, r.fork(kind + attempt), heavy, isRequired);
        // A required countertop appliance with no counter wide enough goes on any top in
        // the room (an island, a sideboard, a shelf top).
        if (!ok && isRequired && KINDS[kind].place === "counter" && attempt >= 2) ok = placeOnHost(layout, fx, ["top", "counter"], r.fork(kind + "any" + attempt));
      }
      // Still nowhere: a cabinet against a free wall to stand it on.
      if (!ok && isRequired && KINDS[kind].place === "counter") {
        const host = make("base_cabinet", {w: 0.8});
        if (layout.placeWall(host, r.fork(kind + "host"), {tries: 80}) >= 0) ok = placeOnHost(layout, make(kind), ["top", "counter"], r.fork(kind + "onhost"));
      }
      if (!ok && isRequired) missing.push(`${room.id}:${kind}`);
    }
    seats(layout, r.fork("seats"), heavy);
  }
  return {layouts, fixtures: layouts.flatMap(l => l.fixtures), heavy, missing};
}

function placeOne(layout: RoomLayout, fx: Fixture, rand: Rand, heavy: HeavySpec[], required: boolean): boolean {
  const kind = KINDS[fx.kind];
  switch (kind.place) {
    case "counter": return placeOnHost(layout, fx, kind.hosts ?? ["counter"], rand);
    case "wallmount": {
      if (fx.kind === "medicine_cabinet") return alignAbove(layout, fx, "vanity", rand);
      if (fx.kind === "toilet_paper_holder") return besides(layout, fx, "toilet", rand);
      if (fx.kind === "pegboard") return alignAbove(layout, fx, "workbench", rand);
      return layout.placeWallMount(fx, rand, {tries: required ? 60 : 30}) >= 0;
    }
    case "free": {
      if (fx.kind === "coffee_table") {
        const sofa = layout.fixtures.find(f => f.kind === "sofa");
        if (sofa) {
          const p = sofa.front(0.45 + fx.d / 2);
          if (layout.placeFree(fx, rand, {near: p, spread: 0.1, yaws: [sofa.yaw], tries: 20})) return true;
        }
      }
      const margin = fx.kind === "island" ? 1.0 : fx.kind === "exam_table" ? 0.4 : 0.6;
      return layout.placeFree(fx, rand, {tries: required ? 80 : 40, margin});
    }
    default: {
      // Beds and desks prefer long walls; nightstands go beside the bed.
      if (fx.kind === "nightstand") {
        const bed = layout.fixtures.find(f => f.kind === "bed");
        if (bed && besideOnWall(layout, fx, bed, rand)) return true;
      }
      if (fx.kind === "end_table") {
        const sofa = layout.fixtures.find(f => f.kind === "sofa");
        if (sofa && besideOnWall(layout, fx, sofa, rand)) return true;
      }
      if (fx.kind === "tv_stand") {
        const sofa = layout.fixtures.find(f => f.kind === "sofa");
        if (sofa) {
          const opposite = opposingSide(layout, sofa);
          if (opposite >= 0 && layout.placeWall(fx, rand, {sides: [opposite], tries: 20}) >= 0) return true;
        }
      }
      if (fx.kind === "dryer") {
        const washer = layout.fixtures.find(f => f.kind === "washer" || f.kind === "top_washer");
        if (washer && besideOnWall(layout, fx, washer, rand)) return true;
      }
      return layout.placeWall(fx, rand, {tries: required ? 80 : 30}) >= 0;
    }
  }
  void heavy;
}

/// The side a wall-placed fixture stands against.
function sideOf(layout: RoomLayout, fx: Fixture): number {
  return layout.walls.findIndex(slots => slots.some(s => s.id === fx.id));
}

function opposingSide(layout: RoomLayout, fx: Fixture): number {
  const i = sideOf(layout, fx);
  return i < 0 ? -1 : (i + 2) % 4;
}

function besideOnWall(layout: RoomLayout, fx: Fixture, anchor: Fixture, rand: Rand): boolean {
  const i = sideOf(layout, anchor);
  if (i < 0) return false;
  const slot = layout.walls[i].find(s => s.id === anchor.id)!;
  for (const s of rand.shuffle([slot.s0 - fx.w / 2 - 0.03, slot.s1 + fx.w / 2 + 0.03])) {
    if (layout.placeWall(fx, rand, {sides: [i], s}) >= 0) return true;
  }
  return false;
}

function alignAbove(layout: RoomLayout, fx: Fixture, anchorKind: string, rand: Rand): boolean {
  const anchor = layout.fixtures.find(f => f.kind === anchorKind);
  const i = anchor ? sideOf(layout, anchor) : -1;
  if (anchor && i >= 0) {
    const slot = layout.walls[i].find(s => s.id === anchor.id)!;
    fx.elevation = Math.max(fx.elevation, anchor.h + 0.35);
    // The mount check ignores the anchor itself below.
    const s = (slot.s0 + slot.s1) / 2;
    if (layout.wallFree(i, s - fx.w / 2, s + fx.w / 2, fx.elevation, fx.elevation + fx.h)) {
      layout.putOnSide(fx, i, s, 0.005);
      layout.walls[i].push({s0: s - fx.w / 2, s1: s + fx.w / 2, z0: fx.elevation, z1: fx.elevation + fx.h, id: fx.id});
      fx.room = layout.room.id;
      layout.fixtures.push(fx);
      return true;
    }
  }
  return layout.placeWallMount(fx, rand) >= 0;
}

function besides(layout: RoomLayout, fx: Fixture, anchorKind: string, rand: Rand): boolean {
  const anchor = layout.fixtures.find(f => f.kind === anchorKind);
  const i = anchor ? sideOf(layout, anchor) : -1;
  if (anchor && i >= 0) {
    const slot = layout.walls[i].find(s => s.id === anchor.id)!;
    for (const s of [slot.s1 + 0.15, slot.s0 - 0.15]) if (layout.placeWallMount(fx, rand, {sides: [i], s}) >= 0) return true;
  }
  return layout.placeWallMount(fx, rand) >= 0;
}

/// Countertop and tabletop fixtures: on a host region with one of `hosts` tags, at the
/// back of the region, clear of other items on it.
export function placeOnHost(layout: RoomLayout, fx: Fixture, hosts: string[], rand: Rand, all?: Fixture[]): boolean {
  const pool = all ?? layout.fixtures;
  const candidates: [Fixture, string, Region][] = [];
  for (const host of pool) {
    if (host === fx) continue;
    for (const [name, reg] of Object.entries(host.regions)) {
      if (reg.kind !== "surface" || reg.part !== host.root) continue;
      if (!hosts.some(h => reg.tags.includes(h) || host.kind === h) || !reg.tags.some(t => t === "top" || t === "counter" || t === "sink_side" || t === "vanity_top")) continue;
      if (2 * reg.half[0] < fx.w + 0.02 || 2 * reg.half[1] < fx.d * 0.8) continue;
      candidates.push([host, name, reg]);
    }
  }
  for (const [host, name, reg] of rand.shuffle(candidates)) {
    const used = hostUse.get(host.id + name) ?? [];
    for (let t = 0; t < 6; t++) {
      const x = rand.float(-reg.half[0] + fx.w / 2, reg.half[0] - fx.w / 2);
      if (used.some(([a, b]) => x + fx.w / 2 > a - 0.03 && x - fx.w / 2 < b + 0.03)) continue;
      const y = Math.max(-reg.half[1] + fx.d / 2, reg.half[1] - fx.d / 2 + 0.02);
      const local = [reg.pos[0] + x, reg.pos[1] + y, reg.pos[2] - reg.half[2]];
      const world = host.world(local);
      fx.place([world[0], world[1], world[2]], host.yaw);
      // Clear of wall cabinets and hoods above: they start well above any appliance.
      used.push([x - fx.w / 2, x + fx.w / 2, fx.d]);
      hostUse.set(host.id + name, used);
      fx.room = layout.room.id;
      fx.params.host = host.id;
      fx.params.hostRegion = name;
      layout.fixtures.push(fx);
      return true;
    }
  }
  return false;
}

/// Occupied x-intervals of host regions (in region coordinates), shared with object placement.
export const hostUse = new Map<string, [number, number, number?][]>();

// ---------------------------------------------------------------- kitchens

type Maker = (kind: string, o?: Record<string, unknown>) => Fixture;

function kitchen(layout: RoomLayout, required: string[], make: Maker, rand: Rand, missing: string[]) {
  const room = layout.room;
  const need = new Set(required.filter(k => RUN_KINDS.has(k)));
  // Every kitchen has a sink, a fridge and somewhere to cook.
  need.add("sink");
  need.add("fridge");
  if (!need.has("cooktop")) need.add("range");
  const optional: string[] = [];
  if (!need.has("dishwasher") && rand.bool(0.75)) optional.push("dishwasher");
  if (!need.has("pantry") && rand.bool(0.35)) optional.push("pantry");

  for (let attempt = 0; attempt < 12; attempt++) {
    const r = rand.fork(attempt);
    const trial = new RoomLayout(room);
    leftovers.length = 0;
    // Optional modules only while they fit: later attempts pack just what is needed.
    const modules = attempt < 4 ? [...values(need), ...optional] : attempt < 8 ? [...values(need), ...optional.slice(0, 1)] : values(need);
    const placed = runs(trial, modules, make, r);
    if (placed) {
      Object.assign(layout, {footprints: trial.footprints, clearances: trial.clearances, walls: trial.walls, fixtures: trial.fixtures});
      // An island in large kitchens.
      const [x0, y0, x1, y1] = room.inner;
      if (Math.min(x1 - x0, y1 - y0) > 3.8 && r.bool(0.6) || required.includes("island")) {
        // A required island gets more tries, then a little less walkway around it.
        const needed = required.includes("island");
        if (!layout.placeFree(make("island"), r.fork("island"), {margin: 1.1, tries: needed ? 120 : 40}) && needed) {
          layout.placeFree(make("island"), r.fork("island2"), {margin: 0.9, tries: 160});
        }
      }
      return;
    }
  }
  for (const k of values(need)) missing.push(`${room.id}:${k}`);
}

/// Free intervals of a side for floor modules, longest first.
function intervals(layout: RoomLayout, i: number, minLen: number): [number, number][] {
  const side = layout.room.sides[i];
  const cuts = side.blocked.filter(b => b.below < 0.92).map(b => [Math.max(0, b.from), Math.min(side.length, b.to)] as [number, number]).sort((a, b) => a[0] - b[0]);
  const out: [number, number][] = [];
  let s = 0;
  for (const [a, b] of cuts) {
    if (a - s >= minLen) out.push([s, a]);
    s = Math.max(s, b);
  }
  if (side.length - s >= minLen) out.push([s, side.length]);
  return out.sort((a, b) => (b[1] - b[0]) - (a[1] - a[0]));
}

const WIDTHS = [0.3, 0.4, 0.45, 0.5, 0.6, 0.6, 0.75, 0.8, 0.9];

function runs(layout: RoomLayout, need: string[], make: Maker, rand: Rand): boolean {
  const sides = layout.room.sides.map((s, i) => ({i, best: intervals(layout, i, 1.2)[0]})).filter(s => s.best);
  if (!sides.length) return false;
  sides.sort((a, b) => (b.best![1] - b.best![0]) - (a.best![1] - a.best![0]));
  const shape = rand.weighted({single: 2, L: 3, galley: 1.5, U: 1.5});
  const first = sides[0].i;
  const chosen = [first];
  const pick = (cand: number) => sides.some(s => s.i === cand) && !chosen.includes(cand) && chosen.push(cand);
  if (shape === "L" || shape === "U") pick(rand.bool() ? (first + 1) % 4 : (first + 3) % 4);
  if (shape === "galley") pick((first + 2) % 4);
  if (shape === "U") { pick((first + 1) % 4); pick((first + 3) % 4); }
  // Distribute required modules over the runs: tall ones and the sink first.
  const runModules: string[][] = chosen.map(() => []);
  const order = ["fridge", "sink", "dishwasher", "range", "cooktop", "pantry", ...need.filter(k => !["fridge", "sink", "dishwasher", "range", "cooktop", "pantry"].includes(k))];
  let k = 0;
  for (const kind of order) {
    if (!need.includes(kind)) continue;
    if (kind === "dishwasher") { runModules[runModules.findIndex(m => m.includes("sink"))].push(kind); continue; }
    if ((kind === "range" || kind === "cooktop") && chosen.length > 1) { runModules[(k + 1) % chosen.length].push(kind); continue; }
    runModules[k % chosen.length].push(kind);
    if (kind === "fridge") k++;
  }
  const placedSides = new Set<number>();
  for (let n = 0; n < chosen.length; n++) {
    const i = chosen[n];
    let [s0, s1] = intervals(layout, i, 1.2)[0] ?? [0, 0];
    // Leave the corner to the run already on the adjacent side.
    const side = layout.room.sides[i];
    // Leave the corner clear of the adjacent run, whose end modules may be a deeper
    // fridge or pantry.
    const CORNER = 0.76;
    for (const j of values(placedSides)) {
      if (j === (i + 3) % 4 && s0 < CORNER) s0 = CORNER;
      if (j === (i + 1) % 4 && s1 > side.length - CORNER) s1 = side.length - CORNER;
    }
    if (s1 - s0 < 1.0) { if (runModules[n].length) return false; continue; }
    if (!packRun(layout, i, s0, s1, runModules[n], make, rand.fork("run" + n))) return false;
    placedSides.add(i);
  }
  while (leftovers.length) {
    const f = leftovers.shift()!;
    if (layout.placeWall(f, rand.fork("tall" + f.id), {tries: 60}) < 0) { leftovers.length = 0; return false; }
  }
  return need.every(kind => layout.fixtures.some(f => f.kind === kind));
}

/// Tall modules that did not fit their run, placed elsewhere in the kitchen.
const leftovers: Fixture[] = [];

function packRun(layout: RoomLayout, i: number, s0: number, s1: number, modules: string[], make: Maker, rand: Rand): boolean {
  const fxs = modules.map(k => make(k));
  const tall = fxs.filter(f => KINDS[f.kind].tall);
  let mid = fxs.filter(f => !KINDS[f.kind].tall);
  // Keep the dishwasher next to the sink.
  const dw = mid.find(f => f.kind === "dishwasher");
  if (dw) mid = mid.filter(f => f !== dw);
  mid = rand.shuffle(mid);
  if (dw) {
    const si = mid.findIndex(f => f.kind === "sink");
    mid.splice(si + (rand.bool() ? 1 : 0), 0, dw);
  }
  // Modules stand 4 mm apart so neighbouring doors and drawers never touch.
  const GAP = 0.004;
  let used = fxs.reduce((s, f) => s + f.w + GAP, 0);
  const length = s1 - s0;
  if (used > length) return false;
  // Fill with cabinets and drawer stacks.
  const fill: Fixture[] = [];
  while (length - used >= 0.3) {
    const opts = WIDTHS.filter(w => w <= length - used + 1e-6);
    const w = rand.choice(opts);
    const g = make(rand.bool(0.65) ? "base_cabinet" : "drawer_stack", {w});
    fill.push(g);
    used += g.w + GAP;
  }
  // Interleave fillers between the required middle modules.
  const middle: Fixture[] = [];
  const slots = mid.length + 1;
  const per = fill.map((_, j) => j % slots);
  for (let j = 0; j <= mid.length; j++) {
    middle.push(...fill.filter((_, m) => per[m] === j));
    if (j < mid.length) middle.push(mid[j]);
  }
  const sequence = tall.length === 2 ? [tall[0], ...middle, tall[1]] : tall.length === 1 ? (rand.bool() ? [tall[0], ...middle] : [...middle, tall[0]]) : middle;
  // Tall modules cannot cover windows: try the sequence both ways round, and as a
  // last resort leave the tall modules out (they are then placed on another wall).
  const start = s0 + (length - used) / 2;
  const positions = (seq: Fixture[]) => {
    let s = start;
    return seq.map(f => { const c = s + f.w / 2; s += f.w + GAP; return c; });
  };
  const clear = (seq: Fixture[]) => {
    const cs = positions(seq);
    return seq.every((f, j) => !KINDS[f.kind].tall || layout.wallFree(i, cs[j] - f.w / 2, cs[j] + f.w / 2, 0, f.h));
  };
  let chosen = sequence;
  if (!clear(chosen)) chosen = sequence.slice().reverse();
  if (!clear(chosen)) {
    chosen = sequence.filter(f => !KINDS[f.kind].tall);
    leftovers.push(...sequence.filter(f => KINDS[f.kind].tall));
  }
  positions(chosen).forEach((c, j) => {
    layout.putOnSide(chosen[j], i, c, 0.005);
    layout.commit(chosen[j], i, c);
  });
  const final = chosen.slice();
  sequence.length = 0;
  sequence.push(...final);
  // Wall cabinets and a hood above the run.
  for (const f of sequence) {
    if (KINDS[f.kind].tall) continue;
    const c = layout.walls[i].find(w => w.id === f.id)!;
    const sc = (c.s0 + c.s1) / 2;
    if (f.kind === "range" || f.kind === "cooktop") {
      if (rand.bool(0.85)) {
        const hood = make("hood", {w: f.w});
        layout.placeWallMount(hood, rand, {sides: [i], s: sc, tries: 1});
      }
      continue;
    }
    if (!rand.bool(0.8)) continue;
    layout.placeWallMount(make("wall_cabinet", {w: f.w}), rand, {sides: [i], s: sc, tries: 1});
  }
  return true;
}

// ---------------------------------------------------------------- seating

/// Chairs around dining tables, stools at islands, office chairs at desks.
function seats(layout: RoomLayout, rand: Rand, heavy: HeavySpec[]) {
  // Seats keep clear of the furniture around them and 12 cm off the walls (window sills
  // and frames stand proud of the wall at seat-back height).
  const fits = (r: Rect, ignore: string[]) => layout.floorFree(r, ignore) && layout.inside(r, 0.12);
  for (const f of layout.fixtures) {
    if (f.kind === "dining_table") {
      const n = (f.params.seats as number) ?? 4;
      for (let i = 0; i < n; i++) {
        const reg = f.regions[`place${i}`];
        if (!reg) continue;
        const [lx, ly] = [reg.pos[0], reg.pos[1]];
        const len = Math.hypot(lx, ly) || 1;
        const out = (f.params.round as boolean) ? [lx / len, ly / len] : [0, Math.sign(ly)];
        // Chairs stand just clear of the table edge (and its legs).
        const dist = (f.params.round as boolean) ? f.w / 2 + 0.26 : f.d / 2 + 0.26;
        const local = (f.params.round as boolean) ? [out[0] * dist, out[1] * dist] : [lx, out[1] * dist];
        const [wx, wy] = rot2(local[0], local[1], f.yaw);
        const yaw = Math.atan2(-out[0], out[1]) + f.yaw;
        const p: [number, number] = [f.pos[0] + wx, f.pos[1] + wy];
        if (fits({cx: p[0], cy: p[1], hx: 0.26, hy: 0.26, yaw}, [f.id, f.id + "_ring"])) heavy.push({category: "dining_chair", room: layout.room.id, pos: p, yaw, near: f.id});
      }
    }
    if (f.kind === "desk") {
      const p = f.front(0.25, 0);
      if (fits({cx: p[0], cy: p[1], hx: 0.32, hy: 0.32, yaw: f.yaw}, [f.id])) heavy.push({category: "office_chair", room: layout.room.id, pos: [p[0], p[1]], yaw: f.yaw + Math.PI, near: f.id});
    }
    if (f.kind === "island" && rand.bool(0.7)) {
      const n = Math.max(1, Math.floor(f.w / 0.6));
      for (let i = 0; i < n; i++) {
        const [wx, wy] = rot2(-f.w / 2 + (i + 0.5) * (f.w / n), f.d / 2 + 0.15, f.yaw);
        if (!fits({cx: f.pos[0] + wx, cy: f.pos[1] + wy, hx: 0.2, hy: 0.2, yaw: f.yaw}, [f.id])) continue;
        heavy.push({category: "bar_stool", room: layout.room.id, pos: [f.pos[0] + wx, f.pos[1] + wy], yaw: f.yaw, near: f.id});
      }
    }
  }
  void overlaps;
}

export type {Rect};
