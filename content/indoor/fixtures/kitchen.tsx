// Kitchen fixtures: cabinets, drawer stacks, wall cabinets, pantries, sinks with
// faucets, dishwashers, ranges, fridges, microwaves, hoods and countertop appliances.
// All are parametric in size, style, handle type and hinge side.
import {Part} from "../lib/part.tsx";
import {Fixture} from "../lib/fixture.ts";
import {carcass, Cell, handleStyle, hingeSide, makeDoor, addHandle, HandleStyle} from "./carcass.tsx";
import {button, Ctx, knob, mats, openBox, toggle} from "./common.tsx";

export const COUNTER_H = 0.91;
export const BASE_D = 0.6;
const TOP_T = 0.03;

type Make = (id: string, ctx: Ctx, opts?: Record<string, unknown>) => Fixture;

function baseSpec(ctx: Ctx, id: string, w: number, rows: {h: number; cells: Cell[]}[], top = true, h = COUNTER_H) {
  const m = mats(ctx, id);
  return {
    w, d: BASE_D, h, rows, plinth: 0.1, body: m.body, front: m.front, handle: m.handle, glass: m.glass,
    top: top ? {thickness: TOP_T, overhang: 0.025, material: m.counter, tags: ["counter", "top"]} : undefined,
  };
}

/// Cabinet hardware style for a whole kitchen.
const handles = (ctx: Ctx): HandleStyle => handleStyle(ctx.rand.fork("handles@" + ctx.room));

export const baseCabinet: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const w = (o.w as number) ?? r.choice([0.4, 0.45, 0.5, 0.6, 0.8, 0.9]);
  const handle = handles(ctx);
  const topDrawer = r.bool(0.6);
  const doors: Cell = w > 0.62 ? {type: "door2", handle, shelves: 1} : {type: "door", handle, shelves: 1};
  const drawers: Cell[] = w > 0.62 && r.bool() ? [{type: "drawer", handle}, {type: "drawer", handle}] : [{type: "drawer", handle}];
  const rows = topDrawer ? [{h: 0.55, cells: [doors]}, {h: 0.15, cells: drawers}] : [{h: 0.7, cells: [doors]}];
  const fx = new Fixture(id, "base_cabinet", [w, BASE_D, COUNTER_H], {tags: ["cabinet", "storage", "counter"], clearance: 0.6});
  carcass(fx, baseSpec(ctx, id, w, rows), r);
  return fx;
};

export const drawerStack: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const w = (o.w as number) ?? r.choice([0.4, 0.45, 0.5, 0.6, 0.75, 0.9]);
  const handle = handles(ctx);
  const n = r.choice([3, 3, 4, 2]);
  const rows: {h: number; cells: Cell[]}[] = Array.from({length: n}, (_, i) => ({h: i === n - 1 ? 0.15 : 0.7 / n, cells: [{type: "drawer", handle}]}));
  // An organiser in the top drawer: compartments for utensils.
  rows[n - 1].cells[0].interior = (fx, part, c, half, name) => {
    const k = r.choice([3, 4]);
    for (let i = 1; i < k; i++) part.box([c[0] - half[0] + (2 * half[0] * i) / k, c[1], c[2] - half[2] + 0.025], [0.003, half[1], 0.025], {material: mats(ctx, id).body, density: 300});
    for (let i = 0; i < k; i++) {
      fx.region(`${name}_slot${i}`, "container", part, [c[0] - half[0] + (2 * half[0] * (i + 0.5)) / k, c[1], c[2]],
                [half[0] / k - 0.008, half[1] - 0.01, half[2] - 0.004], ["organiser", "drawer", `slot${i}`], name);
    }
  };
  rows.reverse();
  rows.forEach(row => row.cells.forEach(c => (c.tags = ["drawer_stack"])));
  const fx = new Fixture(id, "drawer_stack", [w, BASE_D, COUNTER_H], {tags: ["cabinet", "storage", "counter", "drawers"], clearance: 0.7});
  carcass(fx, baseSpec(ctx, id, w, rows.reverse()), r);
  return fx;
};

export const wallCabinet: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const w = (o.w as number) ?? r.choice([0.4, 0.5, 0.6, 0.8, 0.9]);
  const h = (o.h as number) ?? r.choice([0.6, 0.7, 0.75]);
  const m = mats(ctx, id);
  const handle = handles(ctx);
  const glass = r.bool(0.2);
  const cell: Cell = r.bool(0.15) ? {type: "flipup", handle, shelves: 1} : w > 0.62 ? {type: "door2", handle, shelves: 1, glass} : {type: "door", handle, shelves: 1, glass};
  const fx = new Fixture(id, "wall_cabinet", [w, 0.33, h], {mount: "wall", elevation: (o.elevation as number) ?? 1.45, tags: ["cabinet", "storage", "wall_cabinet"], clearance: 0});
  carcass(fx, {w, d: 0.33, h, rows: [{h: 1, cells: [cell]}], body: m.body, front: m.front, handle: m.handle, glass: m.glass, handleHeight: "bottom"}, r);
  return fx;
};

export const pantry: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const w = (o.w as number) ?? r.choice([0.45, 0.6, 0.8, 0.9]);
  const m = mats(ctx, id);
  const handle = handles(ctx);
  const doors: Cell = w > 0.62 ? {type: "door2", handle: "long", shelves: 4} : {type: "door", handle: "long", shelves: 4};
  const rows = r.bool(0.4) ? [{h: 0.35, cells: [{type: "drawer", handle} as Cell]}, {h: 1.65, cells: [doors]}] : [{h: 2, cells: [doors]}];
  rows.forEach(row => row.cells.forEach(c => (c.tags = ["pantry"])));
  const fx = new Fixture(id, "pantry", [w, BASE_D, 2.1], {tags: ["cabinet", "storage", "pantry", "tall"], clearance: 0.7});
  carcass(fx, {w, d: BASE_D, h: 2.1, rows, plinth: 0.1, body: m.body, front: m.front, handle: m.handle, handleHeight: "middle"}, r);
  return fx;
};

/// A corner filler: a blind panel cabinet that turns a run corner.
export const cornerUnit: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const w = (o.w as number) ?? 0.9;
  const handle = handles(ctx);
  const fx = new Fixture(id, "corner_unit", [w, BASE_D, COUNTER_H], {tags: ["cabinet", "storage", "counter", "corner"], clearance: 0.5});
  carcass(fx, baseSpec(ctx, id, w, [{h: 1, cells: [{type: "panel", span: 1}, {type: "door", handle, shelves: 1, hinge: "right", name: "door", tags: ["corner"]}]}]), r);
  return fx;
};

export const sinkBase: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const double = (o.double as boolean) ?? r.bool(0.35);
  const w = (o.w as number) ?? (double ? r.choice([0.9, 1.0]) : r.choice([0.6, 0.75, 0.8]));
  const m = mats(ctx, id);
  const handle = handles(ctx);
  const fx = new Fixture(id, "sink", [w, BASE_D, COUNTER_H], {tags: ["sink", "counter", "wet", "storage"], clearance: 0.6});
  const spec = baseSpec(ctx, id, w, [{h: 1, cells: [w > 0.62 ? {type: "door2", handle, shelves: 0, name: "under", tags: ["under_sink"]} : {type: "door", handle, shelves: 0, name: "under", tags: ["under_sink"]}]}], false);
  carcass(fx, {...spec, closedTop: false}, r);
  // Countertop in four pieces around the basin cut-out.
  const z = COUNTER_H - TOP_T / 2;
  const bw = double ? (w - 0.16) / 2 : w - 0.2, bd = 0.4, by = -0.02;
  const steel = r.bool(0.7) ? m.metal : m.porcelain;
  fx.root.box([0, BASE_D / 2 - 0.05, z], [w / 2 + 0.0025, 0.05, TOP_T / 2], {material: m.counter});
  fx.root.box([0, -BASE_D / 2 + 0.03 - 0.0125, z], [w / 2 + 0.0025, 0.0525, TOP_T / 2], {material: m.counter});
  const xs = double ? [-(bw / 2 + 0.03), bw / 2 + 0.03] : [0];
  const left = -w / 2, right = w / 2;
  fx.root.box([(left + xs[0] - bw / 2) / 2, by, z], [Math.abs(xs[0] - bw / 2 - left) / 2, bd / 2, TOP_T / 2], {material: m.counter});
  fx.root.box([(right + xs[xs.length - 1] + bw / 2) / 2, by, z], [Math.abs(right - xs[xs.length - 1] - bw / 2) / 2, bd / 2, TOP_T / 2], {material: m.counter});
  if (double) fx.root.box([0, by, z], [0.03, bd / 2, TOP_T / 2], {material: m.counter});
  xs.forEach((x, i) => {
    const depth = 0.2;
    openBox(fx, fx.root, i === 0 ? "basin" : "basin2", [x, by, COUNTER_H - depth / 2], [bw / 2, bd / 2, depth / 2], 0.01, steel, ["sink", "basin", "wet"]);
    fx.region(i === 0 ? "drain" : "drain2", "surface", fx.root, [x, by, COUNTER_H - depth + 0.025], [0.03, 0.03, 0.02], ["drain"]);
    fx.root.cylinder([x, by, COUNTER_H - depth + 0.0105], 0.025, 0.001, {material: m.dark, collide: false});
  });
  fx.region("counter_left", "surface", fx.root, [(left + xs[0] - bw / 2) / 2, by, COUNTER_H + 0.06], [Math.max(0.02, Math.abs(xs[0] - bw / 2 - left) / 2 - 0.02), bd / 2 - 0.02, 0.06], ["counter", "sink_side"]);
  // Faucet: a deck-mounted base, a swivelling spout and a single lever (or two handles).
  const fz = COUNTER_H, fy = BASE_D / 2 - 0.06;
  fx.root.cylinder([0, fy, fz + 0.04], 0.025, 0.04, {material: m.metal});
  const spout = fx.root.child("spout", [0, fy, fz + 0.08], {type: "hinge", axis: [0, 0, 1], range: [-1.2, 1.2], damping: 0.3, frictionloss: 0.2});
  const reach = 0.2 + (double ? 0.02 : 0);
  spout.cylinder([0, 0, 0.12], 0.014, 0.12, {material: m.metal, density: 1500});
  spout.bar([0, 0, 0.24], [0, -reach, 0.24], 0.013, {material: m.metal, density: 1500});
  spout.cylinder([0, -reach, 0.21], 0.016, 0.03, {material: m.metal, density: 1500});
  fx.art("spout", "swivel", spout, 0, double ? 0.9 : 0.6, ["faucet"], spout.site(`${id}_spout_handle`, [0, -reach / 2, 0.24]));
  // Water falls from the spout tip: a region under it marks "under the running faucet".
  fx.region("stream", "container", spout, [0, -reach, 0.0], [0.05, 0.05, 0.16], ["stream"]);
  if (r.bool(0.7)) {
    const lever = fx.root.child("lever", [0.06, fy, fz + 0.05], {type: "hinge", axis: [1, 0, 0], range: [0, 0.9], damping: 0.1, frictionloss: 0.05});
    lever.cylinder([0, 0, 0.015], 0.012, 0.015, {material: m.metal, density: 1500});
    lever.bar([0, 0, 0.03], [0, 0.1, 0.05], 0.007, {material: m.metal, density: 1500});
    fx.art("lever", "lever", lever, 0, 0.7, ["faucet"], lever.site(`${id}_lever_handle`, [0, 0.09, 0.05]));
    fx.control("water", "lever", "toggle", 0.3, "faucet");
  } else {
    for (const [name, sx] of [["hot", -1], ["cold", 1]] as const) {
      const range: [number, number] = sx < 0 ? [0, 1.6] : [-1.6, 0];
      const k = fx.root.child(name, [sx * 0.1, fy, fz + 0.03], {type: "hinge", axis: [0, 0, 1], range, damping: 0.05, frictionloss: 0.05});
      k.cylinder([0, 0, 0.015], 0.018, 0.015, {material: m.metal, density: 1500});
      k.box([0, -0.03, 0.03], [0.006, 0.035, 0.006], {material: m.metal, density: 1500});
      fx.art(name, "knob", k, 0, sx < 0 ? 1.2 : -1.2, ["faucet"], k.site(`${id}_${name}_handle`, [0, -0.055, 0.03]));
      fx.control(name === "hot" ? "water" : "water_cold", name, "toggle", 0.3, "faucet");
    }
  }
  fx.params = {double};
  return fx;
};

export const dishwasher: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = 0.6, h = COUNTER_H - TOP_T;
  const m = mats(ctx, id);
  const panel = r.bool(0.3) ? m.front : m.appliance;
  const fx = new Fixture(id, "dishwasher", [w, BASE_D, COUNTER_H], {tags: ["dishwasher", "appliance", "counter", "wet"], clearance: 0.8});
  const root = fx.root;
  const t = 0.015, inner = m.metal;
  // Tub.
  root.box([-w / 2 + t / 2, 0.01, h / 2 + 0.05], [t / 2, BASE_D / 2 - 0.01, h / 2 - 0.05], {material: inner});
  root.box([w / 2 - t / 2, 0.01, h / 2 + 0.05], [t / 2, BASE_D / 2 - 0.01, h / 2 - 0.05], {material: inner});
  root.box([0, BASE_D / 2 - t / 2, h / 2 + 0.05], [w / 2 - t, t / 2, h / 2 - 0.05], {material: inner});
  root.box([0, 0.01, 0.1 + t / 2], [w / 2 - t, BASE_D / 2 - 0.01, t / 2], {material: inner});
  root.box([0, 0.01, h - t / 2], [w / 2 - t, BASE_D / 2 - 0.01, t / 2], {material: inner});
  root.box([0, -BASE_D / 2 + 0.06, 0.05], [w / 2 - 0.005, 0.01, 0.05], {material: m.dark});
  // Countertop above.
  root.box([0, -0.0125, COUNTER_H - TOP_T / 2], [w / 2 + 0.0025, BASE_D / 2 + 0.0125, TOP_T / 2], {material: m.counter});
  fx.region("top", "surface", root, [0, -0.0125, COUNTER_H + 0.06], [w / 2 - 0.04, BASE_D / 2 - 0.03, 0.06], ["counter", "top"]);
  // Drop-down door with a detergent cup (flap) on its inner face and a start button on its top edge.
  const doorH = h - 0.1;
  const door = makeDoor(fx, {d: BASE_D, front: panel, handle: m.handle}, "dropdown", "left", "door", [0, 0.1 + doorH / 2], [w, doorH],
                        r.choice(["bar", "long", "edge"] as HandleStyle[]), "top", false, ["dishwasher"]);
  door.box([0, 0.012, doorH / 2], [w / 2 - 0.03, 0.003, doorH / 2 - 0.03], {material: inner, density: 300});
  const cupZ = doorH * 0.55;
  door.box([0, 0.02, cupZ], [0.06, 0.008, 0.04], {material: m.dark, density: 300});
  // The cup opens along the door's inner normal (+y), which points up when the door is down.
  fx.region("detergent_cup", "container", door, [0, 0.042, cupZ], [0.04, 0.03, 0.014], ["detergent_cup"], "door", [0.7071, -0.7071, 0, 0]);
  const flap = door.child("flap", [0, 0.032, cupZ + 0.04], {type: "hinge", axis: [1, 0, 0], range: [0, 1.4], damping: 0.05, frictionloss: 0.02});
  flap.box([0, 0.003, -0.04], [0.055, 0.003, 0.04], {material: m.dark, density: 300});
  fx.art("flap", "lid", flap, 0, 1.2, ["dishwasher"], flap.site(`${id}_flap_handle`, [0, 0.01, -0.07]));
  button(fx, door, "start", [w / 2 - 0.06, 0, doorH - 0.003], [0, 0, 1], m.dark, "dishwasher");
  // Racks: slatted trays on slides; the lower one has a utensil basket.
  const rackD = BASE_D - 0.12;
  const travel = rackD * 0.85;
  for (const [name, z, tall] of [["rack_lower", 0.16, 0.12], ["rack_upper", 0.16 + (h - 0.2) / 2, 0.09]] as const) {
    const rack = root.child(name, [0, 0.02, z], {type: "slide", axis: [0, -1, 0], range: [0, travel], damping: 4, frictionloss: 0.3});
    const hw = w / 2 - t - 0.02, hd = rackD / 2;
    for (let i = 0; i < 6; i++) rack.box([-hw + (i + 0.5) * (2 * hw / 6), 0, 0], [hw / 6 - 0.006, hd, 0.004], {material: m.metal, density: 1500});
    rack.box([-hw, 0, tall / 2], [0.004, hd, tall / 2], {material: m.metal, density: 1500});
    rack.box([hw, 0, tall / 2], [0.004, hd, tall / 2], {material: m.metal, density: 1500});
    rack.box([0, hd, tall / 2], [hw, 0.004, tall / 2], {material: m.metal, density: 1500});
    rack.box([0, -hd, tall / 2 - 0.02], [hw, 0.004, tall / 2 - 0.02], {material: m.metal, density: 1500});
    const handle = rack.site(`${id}_${name}_handle`, [0, -hd - 0.01, tall - 0.04]);
    fx.art(name, "rack", rack, 0, travel * 0.95, ["dishwasher"], handle);
    const top = name === "rack_lower" ? (h - 0.2) / 2 - 0.02 : (h - 0.2) / 2 - 0.05;
    if (name === "rack_lower") {
      openBox(fx, rack, "basket", [hw - 0.07, -hd + 0.07, 0.07], [0.06, 0.06, 0.065], 0.004, m.metal, ["utensil_basket", "dishwasher"]);
      fx.region(name, "container", rack, [-0.07, 0, top / 2 + 0.005], [hw - 0.08, hd - 0.01, top / 2], ["dishwasher", "rack", "lower"], "door");
    } else {
      fx.region(name, "container", rack, [0, 0, top / 2 + 0.005], [hw - 0.01, hd - 0.01, top / 2], ["dishwasher", "rack", "upper"], "door");
    }
  }
  fx.regions.basket.access = "door";
  return fx;
};

export const range: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.6, 0.76, 0.76, 0.9]);
  const m = mats(ctx, id);
  const body = m.appliance;
  const h = COUNTER_H;
  const fx = new Fixture(id, "range", [w, 0.65, h], {tags: ["range", "oven", "stove", "appliance", "heat"], clearance: 0.9});
  const root = fx.root;
  const t = 0.02, d = 0.65;
  root.box([-w / 2 + t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material: body});
  root.box([w / 2 - t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material: body});
  root.box([0, d / 2 - t / 2, h / 2], [w / 2 - t, t / 2, h / 2], {material: body});
  root.box([0, 0, 0.06], [w / 2 - t, d / 2, 0.06], {material: m.dark});
  const ovenTop = 0.72;
  root.box([0, 0, ovenTop + t / 2], [w / 2 - t, d / 2, t / 2], {material: m.dark});
  root.box([0, 0.0, 0.12 + t / 2], [w / 2 - t, d / 2 - 0.02, t / 2], {material: m.dark});
  // Cooktop and burners.
  root.box([0, 0, h - 0.01], [w / 2, d / 2, 0.01], {material: m.dark});
  const burners: number[][] = [[-w / 4, -0.12], [w / 4, -0.12], [-w / 4, 0.14], [w / 4, 0.14]];
  if (w > 0.8) burners.push([0, 0.01]);
  burners.forEach(([x, y], i) => {
    const rad = i % 2 ? 0.1 : 0.085;
    root.cylinder([x, y, h + 0.004], rad, 0.004, {material: m.metal});
    root.box([x, y, h + 0.012], [rad, 0.008, 0.004], {material: m.dark});
    root.box([x, y, h + 0.012], [0.008, rad, 0.004], {material: m.dark});
    fx.region(`burner${i}`, "surface", root, [x, y, h + 0.07], [rad * 0.9, rad * 0.9, 0.06], ["burner", "heat", `burner${i}`]);
  });
  // Front control strip with one knob per burner and an oven dial.
  const strip = h - 0.06;
  root.box([0, -d / 2 + 0.03, strip], [w / 2 - t, 0.03, 0.05], {material: body});
  const n = burners.length;
  for (let i = 0; i < n; i++) knob(fx, root, `knob${i}`, [-w / 2 + 0.08 + (i * (w - 0.24)) / Math.max(1, n - 1) * 0.8, -d / 2, strip], [0, -1, 0], m.dark, `burner${i}`);
  knob(fx, root, "oven_dial", [w / 2 - 0.08, -d / 2, strip], [0, -1, 0], m.dark, "oven", [0, 4.7], "dial", 0.024);
  // Oven: drop-down door, one sliding rack.
  const doorH = ovenTop - 0.14;
  const door = makeDoor(fx, {d, front: body, handle: m.handle}, "dropdown", "left", "door", [0, 0.14 + doorH / 2], [w - 0.04, doorH], "long", "top", false, ["oven"]);
  door.box([0, -0.0105, doorH / 2], [w / 2 - 0.12, 0.001, doorH / 2 - 0.12], {material: m.glass, collide: false});
  const rack = root.child("rack", [0, 0.02, 0.14 + doorH * 0.45], {type: "slide", axis: [0, -1, 0], range: [0, 0.35], damping: 4, frictionloss: 0.3});
  for (let i = 0; i < 7; i++) rack.box([-w / 2 + t + 0.03 + i * ((w - 2 * t - 0.06) / 6), 0, 0], [0.004, d / 2 - 0.08, 0.004], {material: m.metal, density: 1500});
  rack.box([0, 0, 0.003], [w / 2 - t - 0.02, 0.004, 0.003], {material: m.metal, density: 1500});
  fx.art("rack", "rack", rack, 0, 0.3, ["oven"], rack.site(`${id}_rack_handle`, [0, -d / 2 + 0.07, 0.01]));
  fx.region("oven", "container", rack, [0, 0, 0.11], [w / 2 - t - 0.04, d / 2 - 0.1, 0.1], ["oven", "heat"], "door");
  fx.params = {burners: n};
  return fx;
};

export const cooktop: Make = (id, ctx) => {
  // A cooktop over a base cabinet with drawers.
  const r = ctx.rand;
  const w = r.choice([0.6, 0.75, 0.9]);
  const handle = handles(ctx);
  const m = mats(ctx, id);
  const fx = new Fixture(id, "cooktop", [w, BASE_D, COUNTER_H], {tags: ["cooktop", "stove", "counter", "heat", "storage"], clearance: 0.7});
  carcass(fx, baseSpec(ctx, id, w, [{h: 0.35, cells: [{type: "drawer", handle}]}, {h: 0.35, cells: [{type: "drawer", handle}]}]), r);
  fx.removeRegion("top");
  fx.root.box([0, -0.02, COUNTER_H + 0.004], [w / 2 - 0.04, 0.24, 0.004], {material: m.dark});
  const burners = [[-w / 5, -0.12], [w / 5, -0.12], [-w / 5, 0.1], [w / 5, 0.1]];
  burners.forEach(([x, y], i) => {
    fx.root.cylinder([x, y, COUNTER_H + 0.0085], 0.085, 0.0005, {material: m.metal, collide: false});
    fx.region(`burner${i}`, "surface", fx.root, [x, y, COUNTER_H + 0.07], [0.08, 0.08, 0.06], ["burner", "heat", `burner${i}`]);
    knob(fx, fx.root, `knob${i}`, [-w / 2 + 0.06 + i * 0.05, -0.27, COUNTER_H + 0.008], [0, 0, 1], m.dark, `burner${i}`, [0, 4.7], "toggle", 0.017);
  });
  return fx;
};

export const fridge: Make = (id, ctx) => {
  const r = ctx.rand;
  const variant = r.weighted({top_freezer: 2, bottom_freezer: 2, french: 2, side_by_side: 1.5});
  const w = variant === "french" || variant === "side_by_side" ? r.choice([0.84, 0.91]) : r.choice([0.7, 0.76, 0.84]);
  const h = r.float(1.72, 1.85), d = 0.72;
  const m = mats(ctx, id);
  const body = m.appliance;
  const fx = new Fixture(id, "fridge", [w, d, h], {tags: ["fridge", "appliance", "cold", "tall"], clearance: 0.9});
  const root = fx.root;
  const t = 0.04;
  const inner = ctx.look.color("plastic", [0.93, 0.94, 0.95, 1], "fridge_liner");
  root.box([-w / 2 + t / 2, 0.01, h / 2], [t / 2, d / 2 - 0.01, h / 2], {material: body});
  root.box([w / 2 - t / 2, 0.01, h / 2], [t / 2, d / 2 - 0.01, h / 2], {material: body});
  root.box([0, d / 2 - t / 2, h / 2], [w / 2 - t, t / 2, h / 2], {material: inner});
  root.box([0, 0.01, 0.05 + t / 2], [w / 2 - t, d / 2 - 0.01, t / 2 + 0.05], {material: body});
  root.box([0, 0.01, h - t / 2], [w / 2 - t, d / 2 - 0.01, t / 2], {material: body});
  // The interior starts behind the door bins (they reach 0.1 m inside when closed).
  const iy0 = -d / 2 + 0.13, iy1 = d / 2 - t;
  const yc = (iy0 + iy1) / 2, yh = (iy1 - iy0) / 2 - 0.01;
  const handle: HandleStyle = "long";

  // A compartment: shelves, optional crisper drawers, door bins on its door(s).
  const compartment = (name: string, x0: number, x1: number, z0: number, z1: number, tags: string[], shelves: number, crispers: number) => {
    const cx = (x0 + x1) / 2, hx = (x1 - x0) / 2 - 0.01;
    let zb = z0;
    if (crispers > 0) {
      const ch = 0.2;
      for (let i = 0; i < crispers; i++) {
        const cw = (2 * hx) / crispers;
        const x = cx - hx + cw * (i + 0.5);
        const drawer = root.child(`${name}_crisper${i}`, [x, iy0 + 0.01, zb + ch / 2], {type: "slide", axis: [0, -1, 0], range: [0, 0.3], damping: 3, frictionloss: 0.2});
        const dd = 2 * yh - 0.04;
        drawer.box([0, 0, 0], [cw / 2 - 0.006, 0.006, ch / 2 - 0.006], {material: ctx.look.color("glass", [0.85, 0.92, 0.95, 0.5], "crisper"), density: 400});
        openBox(fx, drawer, `${name}_crisper${i}`, [0, dd / 2 + 0.006, -0.005], [cw / 2 - 0.008, dd / 2, ch / 2 - 0.012], 0.004, inner, ["crisper", "drawer", ...tags]);
        fx.art(`${name}_crisper${i}`, "drawer", drawer, 0, 0.27, ["crisper"], drawer.site(`${id}_${name}_crisper${i}_handle`, [0, -0.01, ch / 2 - 0.03]));
        fx.regions[`${name}_crisper${i}`].access = `${name}_door`;
      }
      zb += ch + 0.01;
      root.box([cx, yc, zb], [hx, yh, 0.005], {material: ctx.look.color("glass", [0.85, 0.92, 0.95, 0.6], "fridge_shelf")});
    }
    const levels = shelves + 1;
    const lh = (z1 - zb) / levels;
    for (let i = 0; i < levels; i++) {
      const z = zb + i * lh;
      if (i > 0) root.box([cx, yc, z], [hx, yh, 0.005], {material: ctx.look.color("glass", [0.85, 0.92, 0.95, 0.6], "fridge_shelf")});
      fx.region(`${name}_shelf${i}`, "container", root, [cx, yc, z + lh / 2], [hx - 0.01, yh - 0.01, lh / 2 - 0.012], [...tags, "shelf", `level${i}`], `${name}_door`);
    }
  };
  const doorWithBins = (name: string, hinge: "left" | "right", x0: number, x1: number, z0: number, z1: number, bins: number, tags: string[]) => {
    const door = makeDoor(fx, {d, front: body, handle: m.handle}, "door", hinge, name, [(x0 + x1) / 2, (z0 + z1) / 2], [x1 - x0, z1 - z0], handle, "middle", false, tags);
    const sx = hinge === "left" ? -1 : 1;
    const dw = x1 - x0;
    for (let i = 0; i < bins; i++) {
      const z = -(z1 - z0) / 2 + 0.12 + i * ((z1 - z0 - 0.24) / Math.max(1, bins - 1 || 1));
      openBox(fx, door, `${name}_bin${i}`, [-sx * dw / 2, 0.06, z], [dw / 2 - 0.07, 0.045, 0.05], 0.004, inner, ["door_bin", ...tags]);
      fx.regions[`${name}_bin${i}`].access = name;
    }
    return door;
  };
  const split = h * (variant === "top_freezer" ? 0.7 : 0.32);
  if (variant === "top_freezer") {
    root.box([0, yc, split], [w / 2 - t, yh + 0.01, 0.02], {material: inner});
    compartment("fridge", -w / 2 + t, w / 2 - t, 0.15, split - 0.02, ["fridge", "cold"], 2, 2);
    compartment("freezer", -w / 2 + t, w / 2 - t, split + 0.02, h - t, ["freezer", "cold", "frozen"], 1, 0);
    const hinge = r.bool() ? "left" : "right";
    doorWithBins("fridge_door", hinge, -w / 2, w / 2, 0.1, split, 3, ["fridge"]);
    doorWithBins("freezer_door", hinge, -w / 2, w / 2, split, h, 1, ["freezer"]);
  } else if (variant === "side_by_side") {
    const xs = -w / 2 + w * 0.42;
    root.box([xs, yc, h / 2], [0.02, yh + 0.01, h / 2 - t], {material: inner});
    compartment("freezer", -w / 2 + t, xs - 0.02, 0.15, h - t, ["freezer", "cold", "frozen"], 3, 0);
    compartment("fridge", xs + 0.02, w / 2 - t, 0.15, h - t, ["fridge", "cold"], 3, 1);
    doorWithBins("freezer_door", "left", -w / 2, xs, 0.1, h, 3, ["freezer"]);
    doorWithBins("fridge_door", "right", xs, w / 2, 0.1, h, 3, ["fridge"]);
  } else {
    // Bottom freezer drawer (plain or below french doors).
    root.box([0, yc, split], [w / 2 - t, yh + 0.01, 0.02], {material: inner});
    compartment("fridge", -w / 2 + t, w / 2 - t, split + 0.02, h - t, ["fridge", "cold"], 2, 2);
    const fd = root.child("freezer_drawer", [0, -d / 2 + 0.009, 0.1 + (split - 0.1) / 2], {type: "slide", axis: [0, -1, 0], range: [0, 0.5], damping: 8, frictionloss: 0.5});
    fd.box([0, 0, 0], [w / 2 - 0.004, 0.009, (split - 0.1) / 2 - 0.004], {material: body, density: 400});
    openBox(fx, fd, "freezer", [0, 0.3, -0.02], [w / 2 - t - 0.01, 0.28, (split - 0.1) / 2 - 0.04], 0.004, inner, ["freezer", "cold", "frozen", "drawer"]);
    const site = addHandle(fd, "long", [0, -0.009, (split - 0.1) / 2 - 0.05], w, split, m.handle, "horizontal", `${id}_freezer_drawer`);
    fx.art("freezer_drawer", "drawer", fd, 0, 0.45, ["freezer"], site);
    fx.regions.freezer.access = "freezer_drawer";
    if (variant === "french") {
      doorWithBins("fridge_door", "left", -w / 2, 0, split, h, 3, ["fridge"]);
      doorWithBins("fridge_door_r", "right", 0, w / 2, split, h, 3, ["fridge"]);
    } else {
      doorWithBins("fridge_door", r.bool() ? "left" : "right", -w / 2, w / 2, split, h, 3, ["fridge"]);
    }
  }
  fx.params = {variant};
  return fx;
};

export const microwave: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const w = r.float(0.46, 0.56), d = r.float(0.36, 0.42), h = r.float(0.27, 0.32);
  const m = mats(ctx, id);
  const body = r.bool(0.5) ? m.appliance : m.dark;
  const fx = new Fixture(id, "microwave", [w, d, h], {mount: (o.mount as "counter") ?? "counter", tags: ["microwave", "appliance", "heat"], clearance: 0.5, elevation: (o.elevation as number) ?? 0});
  const root = fx.root, t = 0.012;
  root.box([-w / 2 + t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material: body});
  root.box([w / 2 - t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material: body});
  root.box([0, d / 2 - t / 2, h / 2], [w / 2 - t, t / 2, h / 2], {material: body});
  root.box([0, 0, t / 2 + 0.01], [w / 2 - t, d / 2, t / 2 + 0.01], {material: body});
  root.box([0, 0, h - t / 2], [w / 2 - t, d / 2, t / 2], {material: body});
  for (const [x, y] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) root.box([x * (w / 2 - 0.03), y * (d / 2 - 0.03), 0.005], [0.015, 0.015, 0.005], {material: m.rubber});
  const panelW = w * 0.27, cavW = w - panelW - t;
  root.box([w / 2 - t - panelW / 2 + 0.006, 0, h / 2], [0.006, d / 2 - t, h / 2 - t], {material: body});
  root.box([w / 2 - panelW / 2 - t / 2, -d / 2 + 0.01, h / 2], [panelW / 2, 0.01, h / 2 - 0.002], {material: m.dark});
  const cx = -w / 2 + t + cavW / 2;
  root.cylinder([cx, 0, 0.03], Math.min(cavW, d) * 0.38, 0.003, {material: ctx.look.color("glass", [0.9, 0.95, 0.95, 0.6], "turntable")});
  fx.region("interior", "container", root, [cx, 0.005, h / 2 + 0.01], [cavW / 2 - 0.02, d / 2 - t - 0.03, h / 2 - t - 0.025], ["microwave", "heat"], "door");
  const door = makeDoor(fx, {d, front: body, handle: m.handle, glass: m.glass}, "door", "left", "door", [cx, h / 2], [cavW + 0.006, h - 0.006],
                        r.choice(["long", "edge", "recess"] as HandleStyle[]), "middle", false, ["microwave"]);
  door.box([cavW / 2 + 0.003, -0.0095, 0], [cavW / 2 - 0.05, 0.0005, h / 2 - 0.05], {material: m.glass, collide: false});
  button(fx, root, "start", [w / 2 - panelW / 2 - t / 2, -d / 2, 0.06], [0, -1, 0], m.metal, "microwave", 0.014);
  button(fx, root, "stop", [w / 2 - panelW / 2 - t / 2, -d / 2, 0.11], [0, -1, 0], m.metal, "stop", 0.01);
  root.box([w / 2 - panelW / 2 - t / 2, -d / 2 - 0.002, h - 0.06], [panelW / 2 - 0.02, 0.002, 0.025], {material: ctx.look.color("glass", [0.05, 0.1, 0.08, 1], "display"), collide: false});
  return fx;
};

export const hood: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const w = (o.w as number) ?? r.choice([0.6, 0.76, 0.9]);
  const m = mats(ctx, id);
  const fx = new Fixture(id, "hood", [w, 0.5, 0.5], {mount: "wall", elevation: 1.55, tags: ["hood", "appliance"], clearance: 0});
  const root = fx.root;
  root.box([0, 0, 0.06], [w / 2, 0.25, 0.06], {material: m.appliance});
  root.box([0, 0.12, 0.3], [w / 6, 0.12, 0.2], {material: m.appliance});
  root.box([0, -0.05, 0.003], [w / 2 - 0.05, 0.18, 0.003], {material: m.metal, collide: false});
  button(fx, root, "fan", [w / 2 - 0.12, -0.25, 0.06], [0, -1, 0], m.dark, "hood_fan", 0.01);
  button(fx, root, "light", [w / 2 - 0.07, -0.25, 0.06], [0, -1, 0], m.dark, "hood_light", 0.01);
  return fx;
};

// ---------------------------------------------------------------- countertop appliances

export const toaster: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.26, 0.32), d = r.float(0.16, 0.2), h = r.float(0.18, 0.21);
  const m = mats(ctx, id);
  const body = r.bool() ? m.appliance : ctx.look.random("plastic", r.fork("color"), [0, 1], [0.3, 0.8], [0.4, 0.9]);
  const fx = new Fixture(id, "toaster", [w, d, h], {mount: "counter", tags: ["toaster", "appliance", "heat"], clearance: 0.4});
  const root = fx.root, t = 0.01;
  const slotW = 0.03;
  root.box([0, 0, 0.03], [w / 2, d / 2, 0.03], {material: body});
  root.box([-w / 2 + t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material: body});
  root.box([w / 2 - t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material: body});
  root.box([0, -d / 2 + 0.015, h / 2], [w / 2 - t, 0.015, h / 2], {material: body});
  root.box([0, d / 2 - 0.015, h / 2], [w / 2 - t, 0.015, h / 2], {material: body});
  root.box([0, 0, h / 2 + 0.015], [0.012, d / 2 - 0.03, h / 2 - 0.015], {material: body});
  for (const [i, sx] of [[0, -1], [1, 1]] as const) {
    const x = sx * (0.012 + slotW / 2 + 0.01);
    root.box([sx * (w / 2 - t - (w / 2 - t - 0.012 - slotW - 0.01) / 2), 0, h / 2 + 0.015], [(w / 2 - t - 0.012 - slotW - 0.01) / 2, d / 2 - 0.03, h / 2 - 0.015], {material: body});
    fx.region(`slot${i}`, "container", root, [x, 0, h / 2 + 0.04], [slotW / 2 - 0.002, d / 2 - 0.035, h / 2 - 0.02], ["toaster", "slot"]);
  }
  const lever = root.child("lever", [w / 2 + 0.006, 0, h - 0.04], {type: "slide", axis: [0, 0, -1], range: [0, h - 0.09], damping: 0.5, frictionloss: 0.4});
  lever.box([0.008, 0, 0], [0.008, 0.012, 0.006], {material: m.dark, density: 800});
  fx.art("lever", "lever", lever, 0, h - 0.1, ["toaster"], lever.site(`${id}_lever_handle`, [0.016, 0, 0.008]));
  fx.control("power", "lever", "toggle", (h - 0.1) * 0.7, "toaster");
  return fx;
};

export const toasterOven: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.4, 0.48), d = r.float(0.32, 0.38), h = r.float(0.23, 0.28);
  const m = mats(ctx, id);
  const fx = new Fixture(id, "toaster_oven", [w, d, h], {mount: "counter", tags: ["toaster_oven", "appliance", "heat"], clearance: 0.5});
  const root = fx.root, t = 0.012;
  const body = r.bool() ? m.appliance : m.dark;
  const cav = w * 0.72;
  root.box([0, 0, t / 2 + 0.01], [w / 2, d / 2, t / 2 + 0.01], {material: body});
  root.box([0, 0, h - t / 2], [w / 2, d / 2, t / 2], {material: body});
  root.box([-w / 2 + t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material: body});
  root.box([w / 2 - t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material: body});
  root.box([0, d / 2 - t / 2, h / 2], [w / 2 - t, t / 2, h / 2], {material: body});
  const px = -w / 2 + cav + t;
  root.box([px, 0, h / 2], [0.006, d / 2 - t, h / 2 - t], {material: body});
  root.box([(px + w / 2) / 2, -d / 2 + 0.006, h / 2], [(w / 2 - px) / 2 - 0.003, 0.006, h / 2 - 0.003], {material: m.dark});
  const cx = -w / 2 + t + (cav - t) / 2;
  const rack = root.child("rack", [cx, 0.01, 0.07], {type: "slide", axis: [0, -1, 0], range: [0, 0.18], damping: 2, frictionloss: 0.2});
  for (let i = 0; i < 5; i++) rack.box([-(cav - t) / 2 + 0.02 + i * ((cav - t - 0.04) / 4), 0, 0], [0.003, d / 2 - 0.05, 0.003], {material: m.metal, density: 1500});
  fx.art("rack", "rack", rack, 0, 0.15, ["toaster_oven"], rack.site(`${id}_rack_handle`, [0, -d / 2 + 0.05, 0]));
  fx.region("interior", "container", rack, [0, 0, 0.06], [(cav - t) / 2 - 0.02, d / 2 - 0.06, 0.055], ["toaster_oven", "heat"], "door");
  makeDoor(fx, {d, front: m.glass, handle: m.handle}, "dropdown", "left", "door", [cx, h / 2 + 0.005], [cav - t, h - 0.03], "long", "top", false, ["toaster_oven"]);
  knob(fx, root, "dial", [(px + w / 2) / 2, -d / 2, h * 0.6], [0, -1, 0], m.metal, "toaster_oven", [0, 4.7], "dial", 0.016);
  return fx;
};

export const coffeeMachine: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.2, 0.26), d = r.float(0.3, 0.36), h = r.float(0.32, 0.38);
  const m = mats(ctx, id);
  const body = r.bool() ? m.dark : m.appliance;
  const fx = new Fixture(id, "coffee_machine", [w, d, h], {mount: "counter", tags: ["coffee_machine", "appliance"], clearance: 0.4});
  const root = fx.root;
  // The back tower, with a recessed pod chamber in its top under the lid.
  root.box([0, d / 4, (h - 0.06) / 2], [w / 2, d / 4, (h - 0.06) / 2], {material: body});
  root.box([0, -d / 4, 0.01], [w / 2, d / 4, 0.01], {material: m.metal});
  root.box([0, -d / 4 + 0.02, h - 0.05], [w / 2, d / 4 - 0.02, 0.05], {material: body});
  root.cylinder([0, -d / 4 + 0.02, h - 0.105], 0.012, 0.008, {material: m.metal});
  fx.region("spout", "surface", root, [0, -d / 4 + 0.02, 0.02 + 0.06], [0.035, 0.035, 0.06], ["coffee_spout", "drip_tray"]);
  // Pod holder under a lid on top.
  const lid = root.child("lid", [0, d / 2 - 0.01, h], {type: "hinge", axis: [1, 0, 0], range: [-1.7, 0], damping: 0.1, frictionloss: 0.05});
  lid.box([0, -d / 4 + 0.01, 0.006], [w / 2 - 0.01, d / 4 - 0.01, 0.006], {material: body, density: 600});
  fx.art("lid", "lid", lid, 0, -1.65, ["coffee_machine"], lid.site(`${id}_lid_handle`, [0, -d / 2 + 0.03, 0.014]));
  openBox(fx, root, "pod_slot", [0, d / 4, h - 0.03], [w / 2, d / 4, 0.03], 0.008, body, ["pod_slot"]);
  fx.regions.pod_slot.access = "lid";
  button(fx, root, "brew", [w / 2, 0.02, h - 0.06], [1, 0, 0], m.metal, "coffee", 0.01);
  return fx;
};

export const kettleBase: Make = (id, ctx) => {
  const m = mats(ctx, id);
  const fx = new Fixture(id, "kettle_base", [0.2, 0.2, 0.03], {mount: "counter", tags: ["kettle_base", "appliance"], clearance: 0.4});
  fx.root.cylinder([0, 0, 0.012], 0.09, 0.012, {material: m.dark});
  fx.region("base", "surface", fx.root, [0, 0, 0.024 + 0.06], [0.05, 0.05, 0.06], ["kettle_base"]);
  toggle(fx, fx.root, "switch", [0, -0.095, 0.015], [1, 0, 0], m.metal, "kettle", [0.01, 0.006, 0.008]);
  return fx;
};

export const blender: Make = (id, ctx) => {
  const r = ctx.rand;
  const m = mats(ctx, id);
  const body = r.bool() ? m.dark : m.appliance;
  const fx = new Fixture(id, "blender", [0.18, 0.2, 0.12], {mount: "counter", tags: ["blender", "appliance"], clearance: 0.4});
  fx.root.box([0, 0, 0.05], [0.08, 0.09, 0.05], {material: body});
  fx.root.box([0, 0, 0.105], [0.06, 0.06, 0.005], {material: m.rubber});
  fx.region("seat", "surface", fx.root, [0, 0, 0.11 + 0.08], [0.03, 0.03, 0.08], ["blender_seat"]);
  button(fx, fx.root, "power", [0, -0.09, 0.05], [0, -1, 0], m.metal, "blender", 0.012);
  return fx;
};

export const standMixer: Make = (id, ctx) => {
  const r = ctx.rand;
  const m = mats(ctx, id);
  const body = ctx.look.random("painted", r.fork("color"), [0, 1], [0.3, 0.8], [0.4, 0.9]);
  const fx = new Fixture(id, "stand_mixer", [0.24, 0.36, 0.36], {mount: "counter", tags: ["stand_mixer", "appliance"], clearance: 0.45});
  const root = fx.root;
  root.box([0, 0, 0.02], [0.11, 0.17, 0.02], {material: body});
  root.box([0, 0.12, 0.17], [0.06, 0.05, 0.15], {material: body});
  root.cylinder([0, -0.04, 0.042], 0.07, 0.002, {material: m.metal});
  fx.region("seat", "surface", root, [0, -0.04, 0.044 + 0.07], [0.02, 0.02, 0.07], ["mixer_seat"]);
  const head = root.child("head", [0, 0.12, 0.31], {type: "hinge", axis: [1, 0, 0], range: [-1.0, 0], damping: 1, frictionloss: 0.5});
  head.box([0, -0.12, 0.03], [0.065, 0.16, 0.045], {material: body, density: 900});
  head.cylinder([0, -0.16, -0.06], 0.012, 0.05, {material: m.metal, density: 2000});
  fx.art("head", "lever", head, -0.9, 0, ["stand_mixer"], head.site(`${id}_head_handle`, [0, -0.26, 0.04]));
  return fx;
};

export const dishRack: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.36, 0.46), d = r.float(0.26, 0.32);
  const m = mats(ctx, id);
  const mat = r.bool() ? m.metal : ctx.look.random("plastic", r.fork("c"), [0, 1], [0, 0.4], [0.6, 0.95]);
  const fx = new Fixture(id, "dish_rack", [w, d, 0.14], {mount: "counter", tags: ["dish_rack", "drying_rack"], clearance: 0.4});
  openBox(fx, fx.root, "rack", [-0.05, 0, 0.07], [w / 2 - 0.05, d / 2, 0.07], 0.006, mat, ["dish_rack", "drying_rack"]);
  for (let i = 1; i < 6; i++) fx.root.box([-w / 2 + i * ((w - 0.1) / 6), 0, 0.03], [0.002, d / 2 - 0.01, 0.025], {material: mat});
  openBox(fx, fx.root, "cup", [w / 2 - 0.05, 0, 0.07], [0.05, 0.06, 0.07], 0.004, mat, ["utensil_cup", "dish_rack"]);
  return fx;
};

export const knifeBlock: Make = (id, ctx) => {
  const m = mats(ctx, id);
  const wood = ctx.look.role("furniture", ctx.room);
  const fx = new Fixture(id, "knife_block", [0.12, 0.2, 0.24], {mount: "counter", tags: ["knife_block"], clearance: 0.4});
  const root = fx.root;
  root.box([-0.045, 0, 0.12], [0.015, 0.1, 0.12], {material: wood});
  root.box([0.045, 0, 0.12], [0.015, 0.1, 0.12], {material: wood});
  root.box([0, -0.085, 0.12], [0.03, 0.015, 0.12], {material: wood});
  root.box([0, 0.085, 0.12], [0.03, 0.015, 0.12], {material: wood});
  root.box([0, 0, 0.01], [0.03, 0.07, 0.01], {material: wood});
  fx.region("slot", "container", root, [0, 0, 0.17], [0.028, 0.068, 0.08], ["knife_block", "slot"]);
  void m;
  return fx;
};

export const breadBox: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.32, 0.4), d = r.float(0.22, 0.26), h = r.float(0.16, 0.2);
  const mat = r.bool() ? ctx.look.role("furniture", ctx.room) : ctx.look.role("appliance");
  const fx = new Fixture(id, "bread_box", [w, d, h], {mount: "counter", tags: ["bread_box", "storage"], clearance: 0.4});
  openBox(fx, fx.root, "interior", [0, 0, h / 2 - 0.005], [w / 2, d / 2, h / 2 - 0.005], 0.01, mat, ["bread_box"]);
  const lid = fx.root.child("lid", [0, d / 2, h - 0.004], {type: "hinge", axis: [1, 0, 0], range: [-1.8, 0], damping: 0.2, frictionloss: 0.1});
  lid.box([0, -d / 2, 0.006], [w / 2, d / 2, 0.006], {material: mat, density: 500});
  const site = addHandle(lid, "bar", [0, -d + 0.004, 0.01], w, d, ctx.look.role("hardware", ctx.room), "horizontal", `${id}_lid`);
  fx.art("lid", "lid", lid, 0, -1.65, ["bread_box"], site);
  fx.regions.interior.access = "lid";
  return fx;
};

export const paperTowelHolder: Make = (id, ctx) => {
  const m = mats(ctx, id);
  const fx = new Fixture(id, "paper_towel_holder", [0.16, 0.16, 0.34], {mount: "counter", tags: ["paper_towel_holder", "holder"], clearance: 0.35});
  fx.root.cylinder([0, 0, 0.008], 0.075, 0.008, {material: m.metal});
  fx.root.cylinder([0, 0, 0.17], 0.008, 0.16, {material: m.metal});
  fx.region("rod", "container", fx.root, [0, 0, 0.15], [0.03, 0.03, 0.12], ["rod", "paper_towel_holder"]);
  return fx;
};

export const mugTree: Make = (id, ctx) => {
  const wood = ctx.look.role("furniture", ctx.room);
  const fx = new Fixture(id, "mug_tree", [0.2, 0.2, 0.36], {mount: "counter", tags: ["mug_tree", "holder"], clearance: 0.35});
  fx.root.cylinder([0, 0, 0.01], 0.08, 0.01, {material: wood});
  fx.root.cylinder([0, 0, 0.18], 0.012, 0.17, {material: wood});
  for (let i = 0; i < 4; i++) {
    const a = (i * Math.PI) / 2, z = 0.2 + (i % 2) * 0.07;
    fx.root.bar([0, 0, z], [Math.cos(a) * 0.09, Math.sin(a) * 0.09, z + 0.04], 0.006, {material: wood});
    fx.region(`hook${i}`, "container", fx.root, [Math.cos(a) * 0.07, Math.sin(a) * 0.07, z - 0.02], [0.05, 0.05, 0.06], ["hook", "mug_tree"]);
  }
  return fx;
};

export const spiceRack: Make = (id, ctx) => {
  const wood = ctx.look.role("shelf", ctx.room);
  const fx = new Fixture(id, "spice_rack", [0.4, 0.09, 0.32], {mount: "wall", elevation: 1.15, tags: ["spice_rack", "shelf"], clearance: 0});
  wallShelvesInline(fx, wood, 2, ["spice_rack"]);
  return fx;
};

function wallShelvesInline(fx: Fixture, material: string, levels: number, tags: string[]) {
  const {w, d, h} = fx;
  const t = 0.012;
  fx.root.box([0, d / 2 - t / 2, h / 2], [w / 2, t / 2, h / 2], {material});
  fx.root.box([-w / 2 + t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material});
  fx.root.box([w / 2 - t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material});
  const lh = h / levels;
  for (let i = 0; i < levels; i++) {
    fx.root.box([0, 0, i * lh + t / 2], [w / 2 - t, d / 2, t / 2], {material});
    fx.root.box([0, -d / 2 + 0.003, i * lh + t + 0.012], [w / 2 - t, 0.003, 0.012], {material});
    fx.region(`shelf${i}`, "container", fx.root, [0, -0.002, i * lh + t + (lh - t) / 2], [w / 2 - t - 0.008, d / 2 - 0.01, (lh - t) / 2 - 0.01], [...tags, `level${i}`]);
  }
}

export const island: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const w = (o.w as number) ?? r.choice([1.2, 1.5, 1.8]);
  const d = 0.9;
  const m = mats(ctx, id);
  const handle = handles(ctx);
  const fx = new Fixture(id, "island", [w, d, COUNTER_H], {mount: "free", tags: ["island", "counter", "storage"], clearance: 0.9});
  const n = Math.round(w / 0.6);
  carcass(fx, {w, d: d - 0.3, h: COUNTER_H, plinth: 0.1, body: m.body, front: m.front, handle: m.handle,
               rows: [{h: 0.55, cells: Array.from({length: n}, (_, i) => ({type: "door", handle, shelves: 1, hinge: hingeSide(i, n)} as Cell))},
                      {h: 0.15, cells: Array.from({length: n}, () => ({type: "drawer", handle} as Cell))}]}, r);
  // Shift the cabinet forward and add a seating overhang at the back.
  for (const c of fx.root.children) c.pose = {pos: [c.pose.pos[0], c.pose.pos[1] - 0.15, c.pose.pos[2]], quat: c.pose.quat};
  fx.root.geoms.forEach(g => {
    const p = g.attrs.pos as number[];
    g.attrs.pos = [p[0], p[1] - 0.15, p[2]];
  });
  fx.root.sites.forEach(s => {
    const p = s.pos as number[];
    s.pos = [p[0], p[1] - 0.15, p[2]];
  });
  Object.values(fx.regions).forEach(reg => { if (reg.part === fx.root) reg.pos = [reg.pos[0], reg.pos[1] - 0.15, reg.pos[2]]; });
  fx.removeRegion("top");
  fx.root.box([0, 0, COUNTER_H - 0.02], [w / 2 + 0.02, d / 2, 0.02], {material: m.counter});
  fx.region("top", "surface", fx.root, [0, 0, COUNTER_H + 0.06], [w / 2 - 0.04, d / 2 - 0.04, 0.06], ["counter", "island", "top"]);
  return fx;
};

export const KITCHEN = {
  base_cabinet: baseCabinet, drawer_stack: drawerStack, wall_cabinet: wallCabinet, pantry, corner_unit: cornerUnit,
  sink: sinkBase, dishwasher, range, cooktop, fridge, microwave, hood, toaster, toaster_oven: toasterOven,
  coffee_machine: coffeeMachine, kettle_base: kettleBase, blender, stand_mixer: standMixer, dish_rack: dishRack,
  knife_block: knifeBlock, bread_box: breadBox, paper_towel_holder: paperTowelHolder, mug_tree: mugTree,
  spice_rack: spiceRack, island,
};

export {wallShelvesInline};
export type {Make};
