// Non-articulated furniture: tables, sofas, armchairs, benches. Where a converted
// SimReady asset of the right class and size exists, it replaces the procedural body
// (see objects/simready.ts); the affordance regions stay the same.
import {COLLISION} from "@robots/groups.ts";
import {Fixture} from "../lib/fixture.ts";
import {Ctx} from "./common.tsx";
import {simreadyFor, simreadyBody} from "../objects/simready.ts";
import type {Make} from "./kitchen.tsx";

function legs(fx: Fixture, w: number, d: number, h: number, mat: string, inset = 0.05, r = 0.025) {
  for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) fx.root.box([sx * (w / 2 - inset), sy * (d / 2 - inset), h / 2], [r, r, h / 2], {material: mat});
}

/// Try a SimReady asset of `cls` fitting the footprint; true when one was used.
function skin(fx: Fixture, ctx: Ctx, cls: string[], height: number): boolean {
  if (!ctx.rand.fork("simready").bool(0.7)) return false;
  const asset = simreadyFor(cls, [fx.w, fx.d, height], ctx.rand.fork("pick"));
  if (!asset) return false;
  // Visual mesh only: convex decompositions of furniture bulge above the real top (plates
  // sink into it), so static furniture collides as a top slab and four legs.
  const scale = simreadyBody(fx.root, asset, [fx.w, fx.d, height], true, false);
  // Surfaces follow the skinned height (the mesh is scaled uniformly to fit).
  const extent = asset.turned ? [asset.extent[1], asset.extent[0], asset.extent[2]] : asset.extent;
  fx.size[2] = Math.round(extent[2] * scale * 1000) / 1000;
  fx.params.simready = asset.name;
  // The convex decomposition of a mesh top can leave gaps (a coaster near the edge falls
  // through): a collision-only slab makes the surface the regions promise. Regions are then
  // kept on it (clampTop).
  const hx = Math.min(fx.w, extent[0] * scale) / 2 - 0.02, hy = Math.min(fx.d, extent[1] * scale) / 2 - 0.02;
  const hidden = COLLISION;
  fx.root.box([0, 0, fx.h - 0.012], [hx, hy, 0.012], hidden);
  const leg = Math.min(0.03, hx / 4, hy / 4);
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
    fx.root.box([sx * (hx - leg), sy * (hy - leg), (fx.h - 0.024) / 2], [leg, leg, (fx.h - 0.024) / 2], hidden);
  }
  fx.params.top = [hx, hy];
  return true;
}

/// Keep a skinned table's surface regions on its top slab.
function clampTop(fx: Fixture) {
  const top = fx.params.top as number[] | undefined;
  if (!top) return;
  for (const region of Object.values(fx.regions)) {
    if (region.part !== fx.root) continue;
    for (const i of [0, 1]) {
      region.half[i] = Math.min(region.half[i], top[i] - 0.02);
      const room = top[i] - region.half[i];
      region.pos[i] = Math.max(-room, Math.min(room, region.pos[i]));
    }
    // The region's site carries the same box.
    const site = fx.root.sites.find(x => x.name === region.name);
    if (site) Object.assign(site, {pos: region.pos.map(v => Math.round(v * 1e4) / 1e4), size: region.half.map(v => Math.round(v * 1e4) / 1e4)});
  }
}

export const diningTable: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const seats = (o.seats as number) ?? r.choice([2, 4, 4, 6]);
  const round = seats <= 4 && r.bool(0.3);
  const w = round ? r.choice([0.9, 1.05]) : seats <= 2 ? 0.8 : seats <= 4 ? r.choice([1.2, 1.4]) : r.choice([1.8, 2.0]);
  const d = round ? w : r.choice([0.8, 0.9]);
  const h = 0.75;
  const mat = ctx.look.role("furniture", ctx.room);
  const fx = new Fixture(id, "dining_table", [w, d, h], {mount: "free", tags: ["table", "dining_table", "surface"], clearance: 0.7});
  if (!skin(fx, ctx, ["dining table", "table"], h)) {
    if (round) {
      fx.root.cylinder([0, 0, h - 0.02], w / 2, 0.02, {material: mat});
      fx.root.cylinder([0, 0, (h - 0.04) / 2], 0.05, (h - 0.04) / 2, {material: mat});
      fx.root.cylinder([0, 0, 0.02], 0.25, 0.02, {material: mat});
    } else {
      fx.root.box([0, 0, h - 0.02], [w / 2, d / 2, 0.02], {material: mat});
      legs(fx, w, d, h - 0.04, mat);
    }
  }
  const half = round ? w / 2 / Math.SQRT2 : w / 2 - 0.06;
  fx.region("top", "surface", fx.root, [0, 0, fx.h + 0.06], [half, round ? half : d / 2 - 0.06, 0.06], ["table", "dining_table", "top"]);
  // Place settings: one region per seat, along the long sides.
  const per = Math.max(1, Math.round(seats / 2));
  for (let i = 0; i < seats; i++) {
    const side = i < per ? -1 : 1;
    const k = i % per;
    const x = round ? Math.cos((i / seats) * 2 * Math.PI) * w * 0.3 : -w / 2 + (w / per) * (k + 0.5);
    const y = round ? Math.sin((i / seats) * 2 * Math.PI) * w * 0.3 : side * (d / 2 - 0.17);
    fx.region(`place${i}`, "surface", fx.root, [x, y, fx.h + 0.05], [0.12, 0.1, 0.05], ["place_setting", `place${i}`]);
  }
  Object.assign(fx.params, {seats, round});
  clampTop(fx);
  return fx;
};

export const coffeeTable: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.9, 1.1, 1.2]), d = r.choice([0.5, 0.6]), h = r.choice([0.4, 0.45]);
  const mat = ctx.look.role("furniture", ctx.room);
  const fx = new Fixture(id, "coffee_table", [w, d, h], {mount: "free", tags: ["table", "coffee_table", "surface"], clearance: 0.4});
  if (!skin(fx, ctx, ["coffee table"], h)) {
    fx.root.box([0, 0, h - 0.02], [w / 2, d / 2, 0.02], {material: mat});
    legs(fx, w, d, h - 0.04, mat, 0.06, 0.02);
    if (r.bool()) fx.root.box([0, 0, 0.1], [w / 2 - 0.06, d / 2 - 0.06, 0.01], {material: mat});
  }
  fx.region("top", "surface", fx.root, [0, 0, fx.h + 0.06], [w / 2 - 0.05, d / 2 - 0.05, 0.06], ["table", "coffee_table", "top"]);
  clampTop(fx);
  return fx;
};

export const sofa: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([1.6, 1.9, 2.2]), d = 0.9, h = 0.85;
  const fabric = ctx.look.role("upholstery", ctx.room);
  const fx = new Fixture(id, "sofa", [w, d, h], {tags: ["sofa", "seat"], clearance: 0.5});
  // Sofas and armchairs keep procedural bodies: SimReady assets do not record which
  // way they face, and their backs must be against the wall.
  {
    fx.root.box([0, 0.05, 0.12], [w / 2, d / 2 - 0.05, 0.12], {material: fabric});
    fx.root.box([0, d / 2 - 0.1, 0.5], [w / 2, 0.1, 0.35], {material: fabric});
    for (const sx of [-1, 1]) fx.root.box([sx * (w / 2 - 0.08), 0, 0.33], [0.08, d / 2, 0.21], {material: fabric});
    const n = w > 1.8 ? 3 : 2;
    for (let i = 0; i < n; i++) fx.root.box([-w / 2 + 0.16 + (i + 0.5) * ((w - 0.32) / n), -0.05, 0.3], [(w - 0.32) / n / 2 - 0.01, d / 2 - 0.15, 0.06], {material: fabric});
  }
  fx.region("seat", "surface", fx.root, [0, -0.08, 0.36 + 0.07], [w / 2 - 0.2, d / 2 - 0.25, 0.07], ["sofa", "seat"]);
  return fx;
};

export const armchair: Make = (id, ctx) => {
  const fabric = ctx.look.role("upholstery", ctx.room);
  const fx = new Fixture(id, "armchair", [0.85, 0.85, 0.85], {tags: ["armchair", "seat"], clearance: 0.5});
  {
    fx.root.box([0, 0.03, 0.2], [0.42, 0.4, 0.2], {material: fabric});
    fx.root.box([0, 0.36, 0.55], [0.42, 0.07, 0.3], {material: fabric});
    for (const sx of [-1, 1]) fx.root.box([sx * 0.36, 0, 0.5], [0.07, 0.42, 0.1], {material: fabric});
  }
  fx.region("seat", "surface", fx.root, [0, -0.05, 0.47], [0.2, 0.2, 0.06], ["armchair", "seat"]);
  return fx;
};

export const bench: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.9, 1.2]);
  const mat = ctx.look.role("furniture", ctx.room);
  const fx = new Fixture(id, "bench", [w, 0.38, 0.46], {tags: ["bench", "seat", "surface"], clearance: 0.4});
  if (!skin(fx, ctx, ["bench"], 0.46)) {
    fx.root.box([0, 0, 0.44], [w / 2, 0.19, 0.02], {material: mat});
    legs(fx, w, 0.38, 0.42, mat, 0.05, 0.02);
  }
  fx.region("top", "surface", fx.root, [0, 0, fx.h + 0.06], [w / 2 - 0.04, 0.15, 0.06], ["bench", "top"]);
  clampTop(fx);
  return fx;
};

export const endTable: Make = (id, ctx) => {
  const mat = ctx.look.role("furniture", ctx.room);
  const s = ctx.rand.float(0.4, 0.55);
  const fx = new Fixture(id, "end_table", [s, s, 0.55], {tags: ["table", "end_table", "surface"], clearance: 0.3});
  if (!skin(fx, ctx, ["end table"], 0.55)) {
    fx.root.box([0, 0, 0.53], [s / 2, s / 2, 0.02], {material: mat});
    legs(fx, s, s, 0.51, mat, 0.04, 0.015);
  }
  fx.region("top", "surface", fx.root, [0, 0, fx.h + 0.06], [s / 2 - 0.04, s / 2 - 0.04, 0.06], ["table", "end_table", "top"]);
  clampTop(fx);
  return fx;
};

export const plantStand: Make = (id, ctx) => {
  // A window sill shelf for plants.
  const mat = ctx.look.role("window_frame");
  const fx = new Fixture(id, "windowsill", [0.9, 0.25, 0.04], {mount: "wall", elevation: 0.85, tags: ["windowsill", "surface"], clearance: 0});
  fx.root.box([0, 0, 0.02], [0.45, 0.125, 0.02], {material: mat});
  fx.region("top", "surface", fx.root, [0, -0.01, 0.1], [0.41, 0.1, 0.06], ["windowsill", "top"]);
  return fx;
};

export const FURNITURE = {dining_table: diningTable, coffee_table: coffeeTable, sofa, armchair, bench, end_table: endTable, windowsill: plantStand};
