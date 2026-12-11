// The generic case-goods builder. Cabinets, drawer stacks, dressers, nightstands,
// filing cabinets, wardrobes, vanities, TV stands and the boxes of most appliances are
// a carcass (sides, back, bottom, top) whose front is split into rows of cells. Each
// cell is a door, a pair of doors, a drawer, an open shelf, a fixed panel, a drop-down
// or flip-up door, or sliding doors, and contributes its interior as a container region
// and its moving front as an articulation.
import {Part} from "../lib/part.tsx";
import {Fixture, FixtureOptions} from "../lib/fixture.ts";
import {Rand} from "../lib/rand.ts";

export type HandleStyle = "bar" | "knob" | "edge" | "none" | "recess" | "long";

export type Cell = {
  type: "door" | "door2" | "drawer" | "open" | "panel" | "dropdown" | "flipup" | "sliding2";
  /// Relative width within the row (default 1).
  span?: number;
  shelves?: number;
  hinge?: "left" | "right";
  handle?: HandleStyle;
  /// Region and articulation name stem (defaults to type + index).
  name?: string;
  tags?: string[];
  /// Extra interior geometry and regions, called with the interior part, centre and half extents.
  interior?: (fx: Fixture, part: Part, center: number[], half: number[], name: string) => void;
  /// Front glass instead of an opaque panel.
  glass?: boolean;
};

export type Row = {h: number; cells: Cell[]};

export type CarcassSpec = {
  w: number; d: number; h: number;
  rows: Row[];
  /// Panel thickness.
  t?: number;
  /// Toe-kick height (recessed plinth).
  plinth?: number;
  /// Material names.
  body: string; front: string; handle: string; glass?: string;
  /// Countertop over the carcass.
  top?: {thickness: number; overhang: number; material: string; tags?: string[]};
  /// Whether the carcass has a top panel (false for sinks, cooktops).
  closedTop?: boolean;
  /// Handle placement rule for doors: near the top for base units, bottom for wall units.
  handleHeight?: "top" | "middle" | "bottom";
  legs?: {height: number; material: string};
};

const GAP = 0.003;

/// Hinge side for door `i` of a row of `n`: pairs open away from each other, and an odd
/// last door hinges on its outer edge (two hinges never share an edge, where opening
/// doors would collide).
export function hingeSide(i: number, n: number): "left" | "right" {
  return i % 2 || (n % 2 === 1 && i === n - 1 && n > 1) ? "right" : "left";
}

export function carcass(fx: Fixture, spec: CarcassSpec, rand: Rand): void {
  const {w, d, h} = spec;
  const t = spec.t ?? 0.018;
  const plinth = spec.plinth ?? 0;
  const legH = spec.legs?.height ?? 0;
  const base = plinth + legH;
  const body = fx.root;
  const mat = spec.body;
  // Interior bounds.
  const ix = w / 2 - t, iy0 = -d / 2 + t + 0.02, iy1 = d / 2 - t;
  const z0 = base, z1 = h - (spec.top ? spec.top.thickness : 0);
  // Carcass panels.
  body.box([-w / 2 + t / 2, 0.01, (z0 + z1) / 2], [t / 2, d / 2 - 0.01, (z1 - z0) / 2], {material: mat});
  body.box([w / 2 - t / 2, 0.01, (z0 + z1) / 2], [t / 2, d / 2 - 0.01, (z1 - z0) / 2], {material: mat});
  body.box([0, d / 2 - t / 2, (z0 + z1) / 2], [ix, t / 2, (z1 - z0) / 2], {material: mat});
  body.box([0, 0.01, z0 + t / 2], [ix, d / 2 - 0.01 - t / 2, t / 2], {material: mat});
  if (spec.closedTop !== false) body.box([0, 0.01, z1 - t / 2], [ix, d / 2 - 0.01 - t / 2, t / 2], {material: mat});
  if (plinth > 0) body.box([0, -d / 2 + 0.06, plinth / 2], [w / 2 - 0.005, 0.01, plinth / 2], {material: spec.front});
  if (legH > 0) {
    for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
      body.cylinder([sx * (w / 2 - 0.04), sy * (d / 2 - 0.04), legH / 2], 0.018, legH / 2, {material: spec.legs!.material});
    }
  }
  if (spec.top) {
    const {thickness, overhang, material} = spec.top;
    // Countertops overlap their neighbours slightly so run seams close.
    body.box([0, -overhang / 2, h - thickness / 2], [w / 2 + 0.0025, d / 2 + overhang / 2, thickness / 2], {material});
    fx.region("top", "surface", body, [0, -overhang / 2, h + 0.06], [w / 2 - 0.04, d / 2 - 0.03, 0.06],
              spec.top.tags ?? ["counter", "top"]);
  } else if (spec.closedTop !== false && h < 1.4) {
    fx.region("top", "surface", body, [0, 0, h + 0.06], [w / 2 - 0.03, d / 2 - 0.03, 0.06], ["top"]);
  }

  // Rows from the bottom up; leftover height goes to the last row.
  const available = z1 - z0 - t;
  const fixed = spec.rows.reduce((s, r) => s + r.h, 0);
  const stretch = available / fixed;
  let z = z0 + t;
  let count = 0;
  spec.rows.forEach((row, ri) => {
    const rh = row.h * stretch;
    const total = row.cells.reduce((s, c) => s + (c.span ?? 1), 0);
    let x = -ix;
    row.cells.forEach((cell, ci) => {
      const cw = (2 * ix) * (cell.span ?? 1) / total;
      const name = cell.name ?? `${cell.type}${count++}`;
      buildCell(fx, spec, cell, name, [x + cw / 2, z + rh / 2], [cw, rh], [iy0, iy1], rand);
      // Vertical divider to the right of every cell but the last.
      if (ci < row.cells.length - 1) body.box([x + cw, 0.01, z + rh / 2], [t / 4, (iy1 - iy0) / 2, rh / 2 - 0.001], {material: mat});
      x += cw;
    });
    // Horizontal panel above every row but the last.
    if (ri < spec.rows.length - 1) body.box([0, 0.01, z + rh], [ix, (iy1 - iy0) / 2 + 0.01, t / 2], {material: mat});
    z += rh;
  });
}

function buildCell(fx: Fixture, spec: CarcassSpec, cell: Cell, name: string, [cx, cz]: number[], [cw, ch]: number[],
                   [iy0, iy1]: number[], rand: Rand) {
  const body = fx.root;
  const d = spec.d;
  const ft = 0.018;
  const fy = -d / 2 + ft / 2;  // front panel centre plane
  const interiorHalf = [cw / 2 - 0.01, (iy1 - iy0) / 2 - 0.005, ch / 2 - 0.012];
  const interiorCenter = [cx, (iy0 + iy1) / 2, cz];
  const tags = cell.tags ?? [];
  const handle = cell.handle ?? "bar";
  const hh = spec.handleHeight ?? "top";

  const shelves = (part: Part, count: number, center: number[], half: number[], access?: string) => {
    // Shelves split the compartment into count+1 levels, each a container region.
    const levels = count + 1;
    const lh = (2 * half[2]) / levels;
    for (let i = 0; i < levels; i++) {
      const zb = center[2] - half[2] + i * lh;
      if (i > 0) part.box([center[0], center[1], zb], [half[0], half[1], 0.009], {material: spec.body});
      const rn = levels > 1 ? `${name}_l${i}` : name;
      fx.region(rn, "container", part, [center[0], center[1], zb + lh / 2], [half[0] - 0.01, half[1] - 0.01, lh / 2 - 0.012],
                [...tags, "shelf", levels > 1 ? `level${i}` : "level0"], access);
    }
  };

  switch (cell.type) {
    case "open":
    case "panel": {
      if (cell.type === "panel") {
        body.box([cx, fy, cz], [cw / 2 - GAP, ft / 2, ch / 2 - GAP], {material: spec.front});
        break;
      }
      shelves(body, cell.shelves ?? 0, interiorCenter, interiorHalf);
      cell.interior?.(fx, body, interiorCenter, interiorHalf, name);
      break;
    }
    case "door":
    case "dropdown":
    case "flipup": {
      const kind = cell.type;
      const hinge = cell.hinge ?? (rand.bool() ? "left" : "right");
      const door = makeDoor(fx, spec, kind, hinge, name, [cx, cz], [cw, ch], handle, hh, cell.glass);
      shelves(body, cell.shelves ?? (ch > 0.5 ? 1 : 0), interiorCenter, interiorHalf, name);
      cell.interior?.(fx, body, interiorCenter, interiorHalf, name);
      void door;
      break;
    }
    case "door2": {
      makeDoor(fx, spec, "door", "left", name + "_l", [cx - cw / 4, cz], [cw / 2, ch], handle, hh, cell.glass);
      makeDoor(fx, spec, "door", "right", name + "_r", [cx + cw / 4, cz], [cw / 2, ch], handle, hh, cell.glass);
      shelves(body, cell.shelves ?? (ch > 0.5 ? 1 : 0), interiorCenter, interiorHalf, name + "_l");
      cell.interior?.(fx, body, interiorCenter, interiorHalf, name);
      break;
    }
    case "sliding2": {
      // Two bypass panels on tracks; each covers half the opening when closed.
      for (const [i, side] of [[0, -1], [1, 1]] as const) {
        const travel = cw / 2 - 0.02;
        const panel = body.child(`${name}_${i}`, [cx + side * cw / 4, fy - i * 0.022, cz],
          {type: "slide", axis: [-side, 0, 0], range: [0, travel], damping: 4, frictionloss: 0.5});
        panel.box([0, 0, 0], [cw / 4 + 0.01, 0.009, ch / 2 - GAP], {material: cell.glass ? spec.glass ?? spec.front : spec.front, density: 400});
        const site = panel.site(`${fx.id}_${name}_${i}_handle`, [side * (cw / 4 - 0.04), -0.015, 0]);
        panel.box([side * (cw / 4 - 0.04), -0.012, 0], [0.008, 0.004, 0.06], {material: spec.handle});
        fx.art(`${name}_${i}`, "sliding_door", panel, 0, travel * 0.95, tags, site);
      }
      shelves(body, cell.shelves ?? (ch > 0.5 ? 1 : 0), interiorCenter, interiorHalf, `${name}_0`);
      cell.interior?.(fx, body, interiorCenter, interiorHalf, name);
      break;
    }
    case "drawer": {
      const depth = iy1 - iy0 - 0.02;
      const travel = depth * 0.8;
      const drawer = body.child(name, [cx, fy, cz],
        {type: "slide", axis: [0, -1, 0], range: [0, travel], damping: 6, frictionloss: 0.4});
      // Front panel, then the tray (bottom and four walls) behind it.
      drawer.box([0, 0, 0], [cw / 2 - GAP, ft / 2, ch / 2 - GAP], {material: spec.front, density: 500});
      const bw = cw / 2 - 0.015, bh = Math.min(ch / 2 - 0.02, 0.14), by = ft / 2 + depth / 2;
      const bz = -ch / 2 + 0.02 + bh;
      drawer.box([0, by, bz - bh + 0.005], [bw, depth / 2, 0.005], {material: spec.body, density: 400});
      drawer.box([-bw + 0.005, by, bz], [0.005, depth / 2, bh], {material: spec.body, density: 400});
      drawer.box([bw - 0.005, by, bz], [0.005, depth / 2, bh], {material: spec.body, density: 400});
      drawer.box([0, by + depth / 2 - 0.005, bz], [bw, 0.005, bh], {material: spec.body, density: 400});
      drawer.box([0, ft / 2 + 0.006, bz], [bw, 0.005, bh], {material: spec.body, density: 400});
      const site = addHandle(drawer, handle, [0, -ft / 2, ch / 2 - GAP > 0.12 ? ch * 0.25 : 0], cw, ch, spec.handle, "horizontal", fx.id + "_" + name);
      fx.art(name, "drawer", drawer, 0, travel * 0.95, tags, site);
      const inner = [0, by, bz + 0.005];
      const innerHalf = [bw - 0.015, depth / 2 - 0.015, bh - 0.005];
      fx.region(name, "container", drawer, inner, innerHalf, [...tags, "drawer"], name);
      cell.interior?.(fx, drawer, inner, innerHalf, name);
      break;
    }
  }
}

/// A hinged door. `kind`: side-hinged door, drop-down (bottom hinge) or flip-up (top hinge).
export function makeDoor(fx: Fixture, spec: {d: number; front: string; handle: string; glass?: string}, kind: "door" | "dropdown" | "flipup",
                         hinge: "left" | "right", name: string, [cx, cz]: number[], [cw, ch]: number[],
                         handle: HandleStyle, handleHeight: "top" | "middle" | "bottom", glass = false,
                         tags: string[] = []) {
  const ft = 0.018;
  const fy = -spec.d / 2 + ft / 2;
  let door: Part, open: number, site: string;
  const material = glass ? spec.glass ?? spec.front : spec.front;
  if (kind === "door") {
    const sx = hinge === "left" ? -1 : 1;
    // Body origin on the hinge line; the panel extends toward the other side.
    door = fx.root.child(name, [cx + sx * (cw / 2 - GAP), fy, cz],
      {type: "hinge", axis: [0, 0, 1], range: sx < 0 ? [-1.75, 0] : [0, 1.75], damping: 1.5, frictionloss: 0.3});
    door.box([-sx * (cw / 2 - GAP), 0, 0], [cw / 2 - 2 * GAP, ft / 2, ch / 2 - GAP], {material, density: 450});
    if (glass) door.box([-sx * (cw / 2 - GAP), 0.001, 0], [cw / 2 - 0.05, ft / 2 + 0.001, ch / 2 - 0.05], {material: spec.front, collide: false});
    // The handle sits near the free edge, away from the hinge.
    const hz = handleHeight === "top" ? ch / 2 - 0.08 : handleHeight === "bottom" ? -ch / 2 + 0.08 : 0;
    site = addHandle(door, handle, [-sx * (cw - 0.05), -ft / 2, hz], cw, ch, spec.handle, "vertical", fx.id + "_" + name);
    open = sx < 0 ? -1.4 : 1.4;
  } else if (kind === "dropdown") {
    door = fx.root.child(name, [cx, fy, cz - ch / 2 + GAP],
      {type: "hinge", axis: [1, 0, 0], range: [0, 1.6], damping: 3, frictionloss: 0.5});
    door.box([0, 0, ch / 2 - GAP], [cw / 2 - GAP, ft / 2, ch / 2 - GAP], {material, density: 450});
    site = addHandle(door, handle, [0, -ft / 2, ch - 0.06], cw, ch, spec.handle, "horizontal", fx.id + "_" + name);
    open = 1.45;
  } else {
    door = fx.root.child(name, [cx, fy, cz + ch / 2 - GAP],
      {type: "hinge", axis: [1, 0, 0], range: [-1.6, 0], damping: 2, frictionloss: 0.3});
    door.box([0, 0, -ch / 2 + GAP], [cw / 2 - GAP, ft / 2, ch / 2 - GAP], {material, density: 400});
    site = addHandle(door, handle, [0, -ft / 2, -ch + 0.06], cw, ch, spec.handle, "horizontal", fx.id + "_" + name);
    open = -1.35;
  }
  fx.art(name, kind === "door" ? "door" : kind, door, 0, open, tags, site);
  return door;
}

/// A handle on a front panel; returns its grasp site.
export function addHandle(part: Part, style: HandleStyle, pos: number[], w: number, h: number, material: string,
                          orientation: "vertical" | "horizontal", stem: string): string {
  const [x, y, z] = pos;
  const site = part.site(stem + "_handle", [x, y - 0.03, z]);
  const vertical = orientation === "vertical";
  switch (style) {
    case "bar":
    case "long": {
      const len = style === "long" ? (vertical ? Math.min(h * 0.6, 0.6) : Math.min(w * 0.7, 0.5)) / 2 : 0.07;
      const a = vertical ? [x, y - 0.03, z - len] : [x - len, y - 0.03, z];
      const b = vertical ? [x, y - 0.03, z + len] : [x + len, y - 0.03, z];
      part.bar(a, b, 0.006, {material, density: 2000});
      for (const p of [a, b]) part.box([p[0], y - 0.015, p[2]], [0.005, 0.015, 0.005], {material, density: 2000});
      break;
    }
    case "knob":
      part.cylinder([x, y - 0.015, z], 0.006, 0.015, {material, quat: [0.7071, 0.7071, 0, 0], density: 2000});
      part.sphere([x, y - 0.032, z], 0.014, {material, density: 2000});
      break;
    case "edge":
      part.box(vertical ? [x, y - 0.012, z] : [x, y - 0.012, z], vertical ? [0.006, 0.012, 0.08] : [Math.min(w * 0.4, 0.2), 0.012, 0.006], {material, density: 2000});
      break;
    case "recess":
      part.box([x, y - 0.002, z], vertical ? [0.012, 0.003, 0.05] : [0.05, 0.003, 0.012], {material, collide: false});
      break;
    case "none":
      break;
  }
  return site;
}

export function handleStyle(rand: Rand): HandleStyle {
  return rand.weighted({bar: 4, long: 2, knob: 2, edge: 1.5, recess: 0.5});
}

export function makeCarcassFixture(id: string, kind: string, spec: CarcassSpec, rand: Rand, options: FixtureOptions = {}) {
  const fx = new Fixture(id, kind, [spec.w, spec.d, spec.h], options);
  carcass(fx, spec, rand);
  return fx;
}
