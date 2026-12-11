// Stage 2: the floorplan. A sampled footprint is recursively sliced into rectangles
// (a squarified treemap over an affinity-ordered room list), then doors connect the
// rooms along a maximum-affinity spanning tree, open-plan merges replace some walls by
// wide openings, and windows go on exterior walls.
import {Rand} from "../lib/rand.ts";
import {AABB, area} from "../lib/math.ts";
import {AFFINITY, Program, RoomProgram, RoomType} from "./program.ts";

export const WALL_T = 0.1;

export type Opening = {
  kind: "door" | "window" | "arch" | "open";
  /// Position of the opening centre along the wall from its start, and its width.
  at: number;
  width: number;
  /// Bottom and top heights of the opening.
  z0: number;
  z1: number;
  /// For doors: hinge side relative to the wall direction, swing into room `into`.
  hinge?: "start" | "end";
  into?: string;
  style?: string;
};

export type Wall = {
  id: string;
  /// Wall centre line, axis aligned.
  a: [number, number];
  b: [number, number];
  /// Rooms on the left and right of a -> b (left = +normal side), or "" for outside.
  left: string;
  right: string;
  openings: Opening[];
  exterior: boolean;
};

export type Side = {
  wall: string;
  /// Inner-face segment of the room, start/end points, and the normal into the room.
  a: [number, number];
  b: [number, number];
  normal: [number, number];
  length: number;
  /// Intervals along the side (from a) blocked for floor furniture, with the top
  /// height that remains free below (0 = fully blocked), e.g. under a window sill.
  blocked: {from: number; to: number; below: number; kind: string}[];
  exterior: boolean;
};

export type Room = {
  id: string;
  type: RoomType;
  /// Cell bounds on wall centre lines, and the usable interior.
  cell: AABB;
  inner: AABB;
  sides: Side[];
  height: number;
};

export type Floorplan = {rooms: Room[]; walls: Wall[]; footprint: AABB; entrance?: {wall: string; at: number}};

type Cell = {room: RoomProgram; rect: AABB};

function affinity(a: RoomType, b: RoomType) {
  let w = 0;
  for (const [x, y, v] of AFFINITY) if ((x === a && y === b) || (x === b && y === a)) w = Math.max(w, v);
  return w;
}

/// Order rooms so that high-affinity pairs are close in the list.
function order(rooms: RoomProgram[], rand: Rand): RoomProgram[] {
  const left = rand.shuffle(rooms);
  const out = [left.shift()!];
  while (left.length) {
    const last = out[out.length - 1];
    let best = 0, score = -1;
    left.forEach((r, i) => {
      const s = affinity(last.type, r.type) + rand.float(0, 1.5);
      if (s > score) { score = s; best = i; }
    });
    out.push(left.splice(best, 1)[0]);
  }
  return out;
}

function slice(rooms: RoomProgram[], rect: AABB, rand: Rand, out: Cell[]) {
  if (rooms.length === 1) { out.push({room: rooms[0], rect}); return; }
  const total = rooms.reduce((s, r) => s + r.area, 0);
  // Split point: closest to half the area, perturbed.
  let acc = 0, k = 1, best = Infinity;
  const target = total * rand.float(0.4, 0.6);
  for (let i = 1; i < rooms.length; i++) {
    acc += rooms[i - 1].area;
    if (Math.abs(acc - target) < best) { best = Math.abs(acc - target); k = i; }
  }
  const a = rooms.slice(0, k), b = rooms.slice(k);
  const fa = a.reduce((s, r) => s + r.area, 0) / total;
  const [x0, y0, x1, y1] = rect;
  const vertical = (x1 - x0) >= (y1 - y0);
  if (vertical) {
    const xm = x0 + (x1 - x0) * fa;
    slice(a, [x0, y0, xm, y1], rand, out);
    slice(b, [xm, y0, x1, y1], rand, out);
  } else {
    const ym = y0 + (y1 - y0) * fa;
    slice(a, [x0, y0, x1, ym], rand, out);
    slice(b, [x0, ym, x1, y1], rand, out);
  }
}

const q = (x: number) => Math.round(x * 100) / 100;

export function makeFloorplan(program: Program, rand: Rand): Floorplan {
  const total = program.rooms.reduce((s, r) => s + r.area, 0);
  let cells: Cell[] = [];
  let footprint: AABB = [0, 0, 1, 1];
  let bestScore = -Infinity;
  for (let attempt = 0; attempt < 24; attempt++) {
    const r = rand.fork(attempt);
    const aspect = program.rooms.length === 1 ? r.float(1, 1.5) : r.float(1.05, 1.9);
    const w = Math.sqrt(total * aspect), h = total / w;
    const fp: AABB = [0, 0, q(w), q(h)];
    const out: Cell[] = [];
    slice(order(program.rooms, r), fp, r, out);
    // Prefer layouts that respect minimum room sides and have adjacent affine rooms.
    let score = 0;
    for (const c of out) {
      const side = Math.min(c.rect[2] - c.rect[0], c.rect[3] - c.rect[1]);
      if (side < c.room.minSide) score -= 10 * (c.room.minSide - side);
    }
    for (const c of out) for (const d of out) if (c !== d && shared(c.rect, d.rect)) score += affinity(c.room.type, d.room.type) * 0.1;
    if (score > bestScore) { bestScore = score; cells = out; footprint = fp; }
  }
  cells = cells.map(c => ({room: c.room, rect: c.rect.map(q) as AABB}));
  return build(cells, footprint, program, rand.fork("openings"));
}

/// The shared edge of two rectangles: [axis, coordinate, from, to] or null.
function shared(a: AABB, b: AABB): [0 | 1, number, number, number] | null {
  const eps = 1e-6;
  if (Math.abs(a[2] - b[0]) < eps || Math.abs(b[2] - a[0]) < eps) {
    const x = Math.abs(a[2] - b[0]) < eps ? a[2] : a[0];
    const from = Math.max(a[1], b[1]), to = Math.min(a[3], b[3]);
    if (to - from > 0.3) return [0, x, from, to];
  }
  if (Math.abs(a[3] - b[1]) < eps || Math.abs(b[3] - a[1]) < eps) {
    const y = Math.abs(a[3] - b[1]) < eps ? a[3] : a[1];
    const from = Math.max(a[0], b[0]), to = Math.min(a[2], b[2]);
    if (to - from > 0.3) return [1, y, from, to];
  }
  return null;
}

function build(cells: Cell[], footprint: AABB, program: Program, rand: Rand): Floorplan {
  const walls: Wall[] = [];
  const byRoom = new Map(cells.map(c => [c.room.id, c]));
  // Interior walls: every shared edge.
  const pairs: {a: Cell; b: Cell; edge: [0 | 1, number, number, number]; wall: Wall}[] = [];
  for (let i = 0; i < cells.length; i++) {
    for (let j = i + 1; j < cells.length; j++) {
      const e = shared(cells[i].rect, cells[j].rect);
      if (!e) continue;
      const [axis, c, from, to] = e;
      // Orient so that `left` is cells[i] if it is on the +normal side.
      const a: [number, number] = axis === 0 ? [c, from] : [from, c];
      const b: [number, number] = axis === 0 ? [c, to] : [to, c];
      // For a wall along +y (axis 0) the left side is -x; along +x (axis 1) left is +y.
      const iCenter = center(cells[i].rect);
      const iLeft = axis === 0 ? iCenter[0] < c : iCenter[1] > c;
      const wall: Wall = {id: `w${walls.length}`, a, b, left: iLeft ? cells[i].room.id : cells[j].room.id, right: iLeft ? cells[j].room.id : cells[i].room.id, openings: [], exterior: false};
      walls.push(wall);
      pairs.push({a: cells[i], b: cells[j], edge: e, wall});
    }
  }
  // Exterior walls: the parts of each cell edge on the footprint boundary.
  for (const c of cells) {
    const [x0, y0, x1, y1] = c.rect;
    const edges: [[number, number], [number, number], boolean][] = [
      [[x0, y0], [x1, y0], Math.abs(y0 - footprint[1]) < 1e-6],
      [[x1, y0], [x1, y1], Math.abs(x1 - footprint[2]) < 1e-6],
      [[x1, y1], [x0, y1], Math.abs(y1 - footprint[3]) < 1e-6],
      [[x0, y1], [x0, y0], Math.abs(x0 - footprint[0]) < 1e-6],
    ];
    for (const [a, b, outside] of edges) {
      if (!outside) continue;
      // Counter-clockwise edges: the room is on the left.
      walls.push({id: `w${walls.length}`, a, b, left: c.room.id, right: "", openings: [], exterior: true});
    }
  }

  // Doors along a maximum-affinity spanning tree, plus some extra connections.
  const parent = new Map(cells.map(c => [c.room.id, c.room.id]));
  const find = (x: string): string => (parent.get(x) === x ? x : find(parent.get(x)!));
  const scored = pairs.map(p => ({p, s: affinity(p.a.room.type, p.b.room.type) + rand.float(0, 1) - (p.a.room.type === "bathroom" || p.b.room.type === "bathroom" ? 1.5 : 0) + (p.edge[3] - p.edge[2]) * 0.05}))
    .sort((x, y) => y.s - x.s);
  const doors = new Set<Wall>();
  for (const {p} of scored) {
    const ra = find(p.a.room.id), rb = find(p.b.room.id);
    if (ra !== rb) { parent.set(ra, rb); doors.add(p.wall); }
  }
  for (const {p, s} of scored) if (!doors.has(p.wall) && s > 3.5 && rand.bool(0.5) && p.a.room.type !== "bathroom" && p.b.room.type !== "bathroom") doors.add(p.wall);

  const OPEN: RoomType[] = ["kitchen", "dining", "living"];
  for (const p of pairs) {
    const len = p.edge[3] - p.edge[2];
    const merge = program.openPlan && OPEN.includes(p.a.room.type) && OPEN.includes(p.b.room.type);
    if (merge) {
      // Open plan: a wide opening leaving short wall returns at both ends.
      const width = Math.max(1.0, len - rand.float(0.6, 1.2));
      p.wall.openings.push({kind: "open", at: len / 2, width, z0: 0, z1: program.height - 0.25});
      continue;
    }
    if (!doors.has(p.wall) || len < 1.0) continue;
    const width = rand.choice([0.8, 0.85, 0.9]);
    const margin = 0.15 + width / 2;
    const at = len < 2 * margin + 0.05 ? len / 2 : rand.bool(0.6) ? margin + rand.float(0, 0.3) : len - margin - rand.float(0, 0.3);
    const arch = rand.bool(0.15) && !["bathroom", "bedroom"].includes(p.a.room.type) && !["bathroom", "bedroom"].includes(p.b.room.type);
    // Doors swing into the room that is not a hallway/entry, preferring bedrooms and baths.
    const into = ["bathroom", "bedroom", "office", "laundry"].includes(p.a.room.type) ? p.a.room.id : p.b.room.id;
    p.wall.openings.push({kind: arch ? "arch" : "door", at: Math.min(Math.max(at, margin), len - margin), width, z0: 0, z1: 2.05,
                          hinge: rand.bool() ? "start" : "end", into, style: rand.weighted({lever: 3, knob: 2, sliding: 1})});
  }

  // Entrance door and windows on exterior walls.
  let entrance: Floorplan["entrance"];
  const entry = cells.find(c => c.room.type === "entry") ?? cells[0];
  const extFor = (id: string) => walls.filter(w => w.exterior && w.left === id);
  const entryWalls = extFor(entry.room.id).filter(w => len(w) > 1.2);
  if (entryWalls.length && cells.length > 1) {
    const w = rand.choice(entryWalls);
    w.openings.push({kind: "door", at: len(w) / 2, width: 0.9, z0: 0, z1: 2.1, hinge: "start", into: entry.room.id, style: "lever"});
    entrance = {wall: w.id, at: len(w) / 2};
  }
  for (const c of cells) {
    if (c.room.type === "entry" && cells.length > 1) continue;
    for (const w of extFor(c.room.id)) {
      const L = len(w);
      if (L < 1.4 || w.openings.length || rand.bool(c.room.type === "bathroom" ? 0.6 : 0.25)) continue;
      // Kitchens keep most wall length for cabinets: at most one window.
      if (c.room.type === "kitchen" && walls.some(x => x.left === c.room.id && x.openings.some(o => o.kind === "window"))) continue;
      const n = L > 4 && rand.bool(0.4) && c.room.type !== "kitchen" ? 2 : 1;
      for (let i = 0; i < n; i++) {
        const width = Math.min(L / n - 0.5, rand.float(0.8, 1.4));
        if (width < 0.6) continue;
        const sill = c.room.type === "bathroom" ? 1.3 : c.room.type === "kitchen" ? 1.05 : rand.float(0.8, 0.95);
        w.openings.push({kind: "window", at: (L / n) * (i + 0.5), width, z0: sill, z1: Math.min(program.height - 0.2, sill + rand.float(0.9, 1.3))});
      }
    }
  }

  const rooms: Room[] = cells.map(c => roomOf(c, walls, program.height));
  void byRoom;
  return {rooms, walls, footprint, entrance};
}

const center = (r: AABB) => [(r[0] + r[2]) / 2, (r[1] + r[3]) / 2];
export const len = (w: {a: number[]; b: number[]}) => Math.hypot(w.b[0] - w.a[0], w.b[1] - w.a[1]);

function roomOf(c: Cell, walls: Wall[], height: number): Room {
  const t = WALL_T / 2;
  const [x0, y0, x1, y1] = c.rect;
  const inner: AABB = [x0 + t, y0 + t, x1 - t, y1 - t];
  // Sides counter-clockwise; the normal points into the room.
  const defs: {a: [number, number]; b: [number, number]; n: [number, number]; axis: 0 | 1; c: number}[] = [
    {a: [inner[0], inner[1]], b: [inner[2], inner[1]], n: [0, 1], axis: 1, c: y0},
    {a: [inner[2], inner[1]], b: [inner[2], inner[3]], n: [-1, 0], axis: 0, c: x1},
    {a: [inner[2], inner[3]], b: [inner[0], inner[3]], n: [0, -1], axis: 1, c: y1},
    {a: [inner[0], inner[3]], b: [inner[0], inner[1]], n: [1, 0], axis: 0, c: x0},
  ];
  const sides: Side[] = [];
  for (const d of defs) {
    const length = Math.hypot(d.b[0] - d.a[0], d.b[1] - d.a[1]);
    const blocked: Side["blocked"] = [];
    let exterior = false;
    // Corners are blocked by the perpendicular walls' furniture depth; keep them usable.
    for (const w of walls) {
      if (w.left !== c.room.id && w.right !== c.room.id) continue;
      const wAxis: 0 | 1 = Math.abs(w.a[0] - w.b[0]) < 1e-6 ? 0 : 1;
      if (wAxis !== d.axis) continue;
      const wc = wAxis === 0 ? w.a[0] : w.a[1];
      if (Math.abs(wc - d.c) > 1e-6) continue;
      if (w.exterior) exterior = true;
      for (const o of w.openings) {
        // Opening centre in world coordinates, projected onto this side.
        const L = len(w);
        const ux = (w.b[0] - w.a[0]) / L, uy = (w.b[1] - w.a[1]) / L;
        const p = [w.a[0] + ux * o.at, w.a[1] + uy * o.at];
        const s = ((p[0] - d.a[0]) * (d.b[0] - d.a[0]) + (p[1] - d.a[1]) * (d.b[1] - d.a[1])) / length;
        if (s < -o.width || s > length + o.width) continue;
        const swing = o.kind === "door" && o.style !== "sliding" && o.into === c.room.id ? o.width + 0.1 : 0;
        const pad = o.kind === "window" ? 0.05 : 0.12;
        blocked.push({from: s - o.width / 2 - pad - (swing ? 0.05 : 0), to: s + o.width / 2 + pad + (swing ? 0.05 : 0),
                      below: o.kind === "window" ? o.z0 - 0.02 : 0, kind: o.kind});
      }
    }
    sides.push({wall: "", a: d.a, b: d.b, normal: d.n, length, blocked, exterior});
  }
  return {id: c.room.id, type: c.room.type, cell: c.rect, inner, sides, height};
}

export {area};
