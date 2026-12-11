// Bathroom, laundry and entry fixtures.
import {Fixture} from "../lib/fixture.ts";
import {carcass, handleStyle, makeDoor, addHandle, HandleStyle} from "./carcass.tsx";
import {button, Ctx, knob, mats, openBox, toggle, wallShelves} from "./common.tsx";
import type {Make} from "./kitchen.tsx";

const handles = (ctx: Ctx): HandleStyle => handleStyle(ctx.rand.fork("handles@" + ctx.room));

// ---------------------------------------------------------------- bathroom

export const vanity: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.6, 0.75, 0.9, 1.2]), d = 0.5, h = 0.85;
  const m = mats(ctx, id, "cabinet");
  const handle = handles(ctx);
  const fx = new Fixture(id, "vanity", [w, d, h], {tags: ["vanity", "sink", "storage", "wet", "counter"], clearance: 0.6});
  carcass(fx, {w, d, h, plinth: 0.08, body: m.body, front: m.front, handle: m.handle, closedTop: false,
               // The drawer goes at the bottom: the basin hangs into the top of the carcass.
               rows: [{h: 0.25, cells: [{type: "drawer", handle, name: "drawer", tags: ["vanity_drawer"]}]},
                      {h: 0.75, cells: [w > 0.7 ? {type: "door2", handle, shelves: 0, name: "under", tags: ["under_sink", "vanity"]} : {type: "door", handle, shelves: 0, name: "under", tags: ["under_sink", "vanity"]}]}]}, r);
  // Countertop with an integrated basin and a two-handle (or lever) faucet.
  const top = 0.03, bw = Math.min(0.42, w - 0.2), bd = 0.3, by = -0.03;
  const counter = m.counter;
  const back0 = by + bd / 2, front1 = by - bd / 2;
  fx.root.box([0, (back0 + d / 2) / 2, h + top / 2], [w / 2, (d / 2 - back0) / 2, top / 2], {material: counter});
  fx.root.box([0, (front1 - d / 2) / 2, h + top / 2], [w / 2, (front1 + d / 2) / 2, top / 2], {material: counter});
  for (const sx of [-1, 1]) fx.root.box([sx * (w / 2 + bw / 2) / 2, by, h + top / 2], [(w / 2 - bw / 2) / 2, bd / 2, top / 2], {material: counter});
  openBox(fx, fx.root, "basin", [0, by, h + top - 0.075], [bw / 2, bd / 2, 0.075], 0.01, m.porcelain, ["sink", "basin", "wet", "vanity"]);
  fx.region("top", "surface", fx.root, [sideOf(w, bw), by, h + top + 0.06], [(w / 2 - bw / 2) / 2 - 0.03, bd / 2, 0.06], ["counter", "vanity_top", "top"]);
  fx.region("back", "surface", fx.root, [0, d / 2 - 0.05, h + top + 0.06], [w / 2 - 0.05, 0.035, 0.06], ["counter", "vanity_back"]);
  const fy = d / 2 - 0.05;
  fx.root.cylinder([0, fy, h + top + 0.05], 0.018, 0.05, {material: m.metal});
  fx.root.bar([0, fy, h + top + 0.1], [0, fy - 0.12, h + top + 0.1], 0.01, {material: m.metal});
  for (const [name, sx] of [["hot", -1], ["cold", 1]] as const) {
    const range: [number, number] = sx < 0 ? [0, 1.6] : [-1.6, 0];
    const k = fx.root.child(name, [sx * 0.09, fy, h + top], {type: "hinge", axis: [0, 0, 1], range, damping: 0.05, frictionloss: 0.05});
    k.cylinder([0, 0, 0.02], 0.016, 0.02, {material: m.metal, density: 1500});
    k.box([0, -0.025, 0.04], [0.005, 0.03, 0.005], {material: m.metal, density: 1500});
    fx.art(name, "knob", k, 0, sx < 0 ? 1.2 : -1.2, ["faucet"], k.site(`${id}_${name}_handle`, [0, -0.05, 0.04]));
    fx.control(name === "hot" ? "water" : "water_cold", name, "toggle", 0.3, "faucet");
  }
  fx.region("stream", "container", fx.root, [0, fy - 0.12, h + top - 0.02], [0.05, 0.05, 0.1], ["stream"]);
  return fx;
};

const sideOf = (w: number, bw: number) => (w / 2 + bw / 2) / 2;

export const medicineCabinet: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.5, 0.6, 0.75]), h = r.choice([0.6, 0.7]);
  const m = mats(ctx, id, "cabinet");
  const mirror = ctx.look.color("metal", [0.85, 0.88, 0.9, 1], "mirror");
  const fx = new Fixture(id, "medicine_cabinet", [w, 0.15, h], {mount: "wall", elevation: 1.2, tags: ["medicine_cabinet", "cabinet", "storage"], clearance: 0});
  carcass(fx, {w, d: 0.15, h, body: m.body, front: mirror, handle: m.handle, handleHeight: "middle", t: 0.012,
               rows: [{h: 1, cells: [{type: "door", handle: "edge", shelves: 2, name: "door", tags: ["medicine_cabinet"], hinge: r.bool() ? "left" : "right"}]}]}, r);
  fx.region("mirror", "surface", fx.arts.door.part, [fx.arts.door.part.pose.pos[0] < 0 ? w / 2 : -w / 2, -0.03, 0], [w / 2 - 0.04, 0.03, h / 2 - 0.05], ["mirror", "wipe"]);
  return fx;
};

export const toilet: Make = (id, ctx) => {
  const m = mats(ctx, id);
  const p = m.porcelain;
  const fx = new Fixture(id, "toilet", [0.4, 0.7, 0.8], {tags: ["toilet"], clearance: 0.6});
  const root = fx.root;
  root.box([0, -0.05, 0.2], [0.13, 0.2, 0.2], {material: p});
  root.box([0, 0.27, 0.6], [0.19, 0.08, 0.2], {material: p});
  root.box([0, -0.07, 0.4], [0.18, 0.24, 0.01], {material: p});
  // Seat and lid hinge at the back of the bowl.
  const seat = root.child("seat", [0, 0.16, 0.415], {type: "hinge", axis: [1, 0, 0], range: [-1.75, 0], damping: 0.5, frictionloss: 0.2});
  seat.box([0, -0.23, 0.008], [0.17, 0.22, 0.008], {material: p, density: 400});
  fx.art("seat", "lid", seat, 0, -1.6, ["toilet"], seat.site(`${id}_seat_handle`, [0, -0.44, 0.02]));
  const lid = root.child("lid", [0, 0.17, 0.432], {type: "hinge", axis: [1, 0, 0], range: [-1.75, 0], damping: 0.5, frictionloss: 0.2});
  lid.box([0, -0.23, 0.008], [0.175, 0.225, 0.008], {material: p, density: 400});
  fx.art("lid", "lid", lid, 0, -1.6, ["toilet"], lid.site(`${id}_lid_handle`, [0, -0.45, 0.02]));
  const lever = root.child("flush", [-0.15, 0.2, 0.74], {type: "hinge", axis: [0, 1, 0], range: [-0.6, 0], damping: 0.05, frictionloss: 0.01, stiffness: 0.5, springref: 0});
  lever.box([0.04, -0.012, 0], [0.04, 0.008, 0.008], {material: m.metal, density: 1500});
  fx.art("flush", "lever", lever, 0, -0.5, ["toilet"], lever.site(`${id}_flush_handle`, [0.07, -0.02, 0]));
  fx.control("flush", "flush", "press", -0.3, "flush");
  fx.region("tank_top", "surface", root, [0, 0.27, 0.86], [0.17, 0.06, 0.06], ["top", "toilet_tank"]);
  return fx;
};

export const showerCaddy: Make = (id, ctx) => {
  const mat = ctx.look.role("metal");
  const fx = new Fixture(id, "shower_caddy", [0.36, 0.14, 0.5], {mount: "wall", elevation: 1.0, tags: ["shower_caddy", "shelf"], clearance: 0});
  wallShelves(fx, mat, 2, ["shower_caddy"], 0.04);
  return fx;
};

export const towelShelf: Make = (id, ctx) => {
  const mat = ctx.look.role("shelf", ctx.room);
  const fx = new Fixture(id, "towel_shelf", [0.6, 0.28, 0.6], {mount: "wall", elevation: 1.1, tags: ["towel_shelf", "shelf"], clearance: 0});
  wallShelves(fx, mat, 2, ["towel_shelf"], 0.02);
  return fx;
};

export const pedalBin: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.24, 0.3), d = r.float(0.22, 0.28), h = r.float(0.3, 0.4);
  const mat = r.bool() ? ctx.look.role("metal") : ctx.look.random("plastic", r.fork("c"), [0, 1], [0, 0.5], [0.2, 0.9]);
  const fx = new Fixture(id, "pedal_bin", [w, d, h], {tags: ["bin", "trash", "pedal_bin"], clearance: 0.4});
  openBox(fx, fx.root, "interior", [0, 0, h / 2], [w / 2, d / 2, h / 2], 0.008, mat, ["bin", "trash"]);
  const lid = fx.root.child("lid", [0, d / 2, h], {type: "hinge", axis: [1, 0, 0], range: [-1.5, 0], damping: 0.2, frictionloss: 0.02});
  lid.box([0, -d / 2, 0.006], [w / 2, d / 2, 0.006], {material: mat, density: 300});
  fx.art("lid", "lid", lid, 0, -1.45, ["pedal_bin"], lid.site(`${id}_lid_handle`, [0, -d + 0.02, 0.012]));
  // The pedal lifts the lid through an equality constraint; it springs back up.
  const pedal = fx.root.child("pedal", [0, -d / 2, 0.04], {type: "hinge", axis: [1, 0, 0], range: [0, 0.4], damping: 0.1, frictionloss: 0.02, stiffness: 2, springref: 0});
  pedal.box([0, -0.04, 0], [0.05, 0.04, 0.006], {material: ctx.look.role("rubber"), density: 800});
  fx.art("pedal", "pedal", pedal, 0, 0.35, ["pedal_bin"], pedal.site(`${id}_pedal_handle`, [0, -0.06, 0.01]));
  fx.regions.interior.access = "lid";
  fx.params = {couple: [lid.joint!.name, pedal.joint!.name, -3.5]};
  return fx;
};

export const toiletPaperHolder: Make = (id, ctx) => {
  const mat = ctx.look.role("metal");
  const fx = new Fixture(id, "toilet_paper_holder", [0.18, 0.1, 0.06], {mount: "wall", elevation: 0.7, tags: ["toilet_paper_holder", "holder"], clearance: 0});
  fx.root.box([-0.08, 0.04, 0.03], [0.01, 0.01, 0.03], {material: mat});
  fx.root.capsule([0, -0.0, 0.03], 0.008, 0.08, {material: mat, quat: [0.7071, 0, 0.7071, 0]});
  fx.region("rod", "container", fx.root, [0.01, 0.0, 0.03], [0.06, 0.05, 0.05], ["rod", "toilet_paper_holder"]);
  return fx;
};

export const soapDispenser: Make = (id, ctx) => {
  const r = ctx.rand;
  const mat = ctx.look.random("ceramic", r.fork("c"), [0, 1], [0, 0.4], [0.6, 0.95]);
  const fx = new Fixture(id, "soap_dispenser", [0.08, 0.08, 0.2], {mount: "counter", tags: ["soap_dispenser"], clearance: 0.3});
  fx.root.cylinder([0, 0, 0.07], 0.035, 0.07, {material: mat});
  const pump = fx.root.child("pump", [0, 0, 0.16], {type: "slide", axis: [0, 0, -1], range: [0, 0.02], stiffness: 40, springref: 0, damping: 0.5, frictionloss: 0.05});
  pump.cylinder([0, 0, 0.01], 0.008, 0.012, {material: ctx.look.role("metal"), density: 800});
  pump.box([0, -0.02, 0.024], [0.008, 0.025, 0.005], {material: ctx.look.role("metal"), density: 800});
  fx.art("pump", "button", pump, 0, 0.018, ["soap_dispenser"], pump.site(`${id}_pump_handle`, [0, -0.01, 0.032]));
  fx.control("pump", "pump", "press", 0.012, "soap");
  return fx;
};

// ---------------------------------------------------------------- laundry

function washerBox(id: string, ctx: Ctx, kind: string, tags: string[]) {
  const m = mats(ctx, id);
  const body = m.appliance;
  const w = 0.6, d = 0.62, h = 0.86;
  const fx = new Fixture(id, kind, [w, d, h], {tags: [...tags, "appliance", "laundry"], clearance: 0.8});
  const t = 0.02;
  const root = fx.root;
  root.box([-w / 2 + t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material: body});
  root.box([w / 2 - t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material: body});
  root.box([0, d / 2 - t / 2, h / 2], [w / 2 - t, t / 2, h / 2], {material: body});
  root.box([0, 0, 0.05], [w / 2 - t, d / 2, 0.05], {material: body});
  return {fx, m, body, w, d, h, t, root};
}

export const frontWasher: Make = (id, ctx, o = {}) => {
  const dryer = (o.dryer as boolean) ?? false;
  const {fx, m, body, w, d, h, t, root} = washerBox(id, ctx, dryer ? "dryer" : "washer", dryer ? ["dryer"] : ["washer", "front_load"]);
  const panelH = 0.14;
  const drumTop = h - panelH;
  root.box([0, 0, drumTop + t / 2], [w / 2 - t, d / 2, t / 2], {material: body});
  root.box([0, 0, h - t / 2], [w / 2 - t, d / 2, t / 2], {material: body});
  root.box([0, -d / 2 + 0.01, drumTop + panelH / 2], [w / 2 - t, 0.01, panelH / 2 - t], {material: body});
  // Drum: an open box behind a round-looking door.
  openBoxSide(fx, root, "drum", [0, 0.04, 0.1 + (drumTop - 0.1) / 2], [w / 2 - 0.05, d / 2 - 0.1, (drumTop - 0.1) / 2 - 0.02], m.metal, dryer ? ["dryer", "drum"] : ["washer", "drum"]);
  const door = makeDoor(fx, {d, front: body, handle: m.handle, glass: m.glass}, "door", "left", "door", [0, 0.1 + (drumTop - 0.1) / 2], [w - 0.06, drumTop - 0.12], "edge", "middle", false, [dryer ? "dryer" : "washer"]);
  door.cylinder([(w - 0.06) / 2, -0.015, 0], 0.2, 0.012, {material: m.glass, quat: [0.7071, 0.7071, 0, 0], collide: false});
  fx.regions.drum.access = "door";
  knob(fx, root, "dial", [-w / 2 + 0.12, -d / 2, drumTop + panelH / 2], [0, -1, 0], m.metal, dryer ? "dryer_cycle" : "washer_cycle", [0, 5.5], "dial", 0.03);
  button(fx, root, "start", [w / 2 - 0.08, -d / 2, drumTop + panelH / 2], [0, -1, 0], m.dark, dryer ? "dryer" : "washer", 0.014);
  if (!dryer) {
    // Detergent drawer at the top left.
    const dd = root.child("detergent", [w / 2 - 0.22, -d / 2 + 0.008, drumTop + panelH / 2 + 0.01], {type: "slide", axis: [0, -1, 0], range: [0, 0.2], damping: 0.5, frictionloss: 0.1});
    dd.box([0, 0, 0], [0.09, 0.008, 0.035], {material: body, density: 500});
    openBox(fx, dd, "detergent", [0, 0.1, -0.005], [0.085, 0.09, 0.028], 0.004, m.porcelain, ["detergent_drawer"]);
    fx.art("detergent", "drawer", dd, 0, 0.17, ["washer"], dd.site(`${id}_detergent_handle`, [0, -0.01, 0]));
    fx.regions.detergent.access = "detergent";
  } else {
    // Lint tray in a slot at the top of the door opening.
    const lt = root.child("lint", [0.12, -d / 2 + 0.05, drumTop - 0.015], {type: "slide", axis: [0, 0, 1], range: [0, 0.16], damping: 2, frictionloss: 3});
    lt.box([0, 0, 0], [0.08, 0.008, 0.008], {material: m.dark, density: 500});
    lt.box([0, 0, -0.07], [0.07, 0.004, 0.06], {material: m.dark, density: 300});
    fx.art("lint", "drawer", lt, 0, 0.14, ["dryer", "lint_tray"], lt.site(`${id}_lint_handle`, [0, -0.01, 0.012]));
  }
  fx.region("top", "surface", root, [0, 0, h + 0.06], [w / 2 - 0.04, d / 2 - 0.04, 0.06], ["top", "laundry_top"]);
  return fx;
};

function openBoxSide(fx: Fixture, part: Fixture["root"], name: string, c: number[], half: number[], mat: string, tags: string[]) {
  const [x, y, z] = c, [hx, hy, hz] = half, t = 0.006;
  part.box([x, y, z - hz], [hx, hy, t], {material: mat});
  part.box([x, y, z + hz], [hx, hy, t], {material: mat});
  part.box([x - hx, y, z], [t, hy, hz], {material: mat});
  part.box([x + hx, y, z], [t, hy, hz], {material: mat});
  part.box([x, y + hy, z], [hx, t, hz], {material: mat});
  return fx.region(name, "container", part, [x, y, z], [hx - 0.02, hy - 0.02, hz - 0.02], tags);
}

export const topWasher: Make = (id, ctx) => {
  const {fx, m, body, w, d, h, t, root} = washerBox(id, ctx, "top_washer", ["washer", "top_load"]);
  root.box([0, -d / 2 + 0.01, h / 2], [w / 2 - t, 0.01, h / 2], {material: body});
  root.box([0, d / 2 - 0.08, h + 0.07], [w / 2, 0.06, 0.07], {material: body});
  // Top deck with an opening, tub below, lid hinged at the back.
  root.box([0, -d / 2 + 0.06, h - t / 2], [w / 2 - t, 0.04, t / 2], {material: body});
  root.box([0, d / 2 - 0.15, h - t / 2], [w / 2 - t, 0.01, t / 2], {material: body});
  openBox(fx, root, "drum", [0, -0.02, h / 2 + 0.06], [w / 2 - 0.06, d / 2 - 0.12, h / 2 - 0.08], 0.006, m.metal, ["washer", "drum", "top_load"]);
  const lid = root.child("lid", [0, d / 2 - 0.15, h], {type: "hinge", axis: [1, 0, 0], range: [-1.75, 0], damping: 1, frictionloss: 0.2});
  lid.box([0, -(d - 0.2) / 2, 0.008], [w / 2 - t - 0.005, (d - 0.2) / 2, 0.008], {material: body, density: 400});
  fx.art("lid", "lid", lid, 0, -1.68, ["washer"], lid.site(`${id}_lid_handle`, [0, -(d - 0.2) + 0.03, 0.02]));
  fx.regions.drum.access = "lid";
  knob(fx, root, "dial", [-w / 2 + 0.1, d / 2 - 0.14, h + 0.08], [0, -1, 0], m.metal, "washer_cycle", [0, 5.5], "dial", 0.03);
  button(fx, root, "start", [w / 2 - 0.1, d / 2 - 0.14, h + 0.08], [0, -1, 0], m.dark, "washer", 0.014);
  return fx;
};

export const dryer: Make = (id, ctx) => frontWasher(id, ctx, {dryer: true});

export const utilityShelf: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.6, 0.9, 1.2]), d = 0.4, h = r.choice([1.2, 1.8]);
  const mat = ctx.look.role("furniture_alt", ctx.room);
  const fx = new Fixture(id, "utility_shelf", [w, d, h], {tags: ["utility_shelf", "shelf", "storage"], clearance: 0.6});
  const levels = Math.round(h / 0.4);
  for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) fx.root.box([sx * (w / 2 - 0.015), sy * (d / 2 - 0.015), h / 2], [0.015, 0.015, h / 2], {material: mat});
  for (let i = 0; i < levels; i++) {
    const z = 0.08 + (i * (h - 0.1)) / levels;
    fx.root.box([0, 0, z], [w / 2, d / 2, 0.008], {material: mat});
    fx.region(`shelf${i}`, "surface", fx.root, [0, 0, z + 0.008 + 0.1], [w / 2 - 0.04, d / 2 - 0.03, 0.1], ["utility_shelf", "shelf", `level${i}`]);
  }
  return fx;
};

export const ironingBoard: Make = (id, ctx) => {
  const mat = ctx.look.role("metal");
  const cover = ctx.look.random("fabric", ctx.rand.fork("c"), [0, 1], [0.1, 0.5], [0.5, 0.9]);
  const fx = new Fixture(id, "ironing_board", [1.2, 0.38, 0.9], {tags: ["ironing_board", "surface"], clearance: 0.6});
  for (const sx of [-1, 1]) fx.root.bar([sx * 0.35, -0.15, 0.0], [-sx * 0.25, 0.15, 0.87], 0.012, {material: mat});
  fx.root.box([0, 0, 0.88], [0.6, 0.18, 0.012], {material: cover});
  fx.root.box([0.5, 0, 0.9], [0.08, 0.12, 0.004], {material: mat});
  fx.region("top", "surface", fx.root, [-0.1, 0, 0.95], [0.4, 0.14, 0.06], ["ironing_board", "top"]);
  fx.region("rest", "surface", fx.root, [0.5, 0, 0.96], [0.06, 0.1, 0.06], ["iron_rest"]);
  return fx;
};

export const toolHolder: Make = (id, ctx) => {
  const mat = ctx.look.role("furniture_alt", ctx.room);
  const fx = new Fixture(id, "tool_holder", [0.7, 0.1, 0.12], {mount: "wall", elevation: 1.2, tags: ["tool_holder", "hooks"], clearance: 0});
  fx.root.box([0, 0.04, 0.06], [0.35, 0.01, 0.06], {material: mat});
  for (let i = 0; i < 3; i++) {
    const x = -0.22 + i * 0.22;
    fx.root.box([x - 0.03, -0.0, 0.06], [0.008, 0.04, 0.012], {material: mat});
    fx.root.box([x + 0.03, -0.0, 0.06], [0.008, 0.04, 0.012], {material: mat});
    fx.region(`hook${i}`, "container", fx.root, [x, -0.01, 0.0], [0.05, 0.05, 0.15], ["hook", "tool_holder"]);
  }
  return fx;
};

export const vacuumDock: Make = (id, ctx) => {
  const m = mats(ctx, id);
  const fx = new Fixture(id, "vacuum_dock", [0.3, 0.12, 0.1], {tags: ["vacuum_dock", "dock"], clearance: 0.5});
  fx.root.box([0, 0.03, 0.05], [0.15, 0.06, 0.05], {material: m.dark});
  fx.region("dock", "surface", fx.root, [0, -0.22, 0.05], [0.12, 0.12, 0.05], ["vacuum_dock", "dock_pad"]);
  fx.clearance = 0.45;
  return fx;
};

// ---------------------------------------------------------------- entry

export const consoleTable: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.8, 1.0, 1.2]), d = 0.35, h = 0.8;
  const m = mats(ctx, id, "furniture");
  const handle = handles(ctx);
  const fx = new Fixture(id, "console_table", [w, d, h], {tags: ["console_table", "surface", "storage"], clearance: 0.5});
  carcass(fx, {w, d, h, legs: {height: 0.6, material: m.body}, body: ctx.look.role("furniture", ctx.room), front: ctx.look.role("furniture", ctx.room), handle: m.handle,
               rows: [{h: 1, cells: [{type: "drawer", handle, name: "drawer", tags: ["console"]}, {type: "drawer", handle, name: "drawer1", tags: ["console"]}]}]}, r);
  return fx;
};

export const umbrellaStand: Make = (id, ctx) => {
  const mat = ctx.look.random("metal", ctx.rand.fork("c"), [0, 1], [0, 0.5], [0.1, 0.7]);
  const fx = new Fixture(id, "umbrella_stand", [0.26, 0.26, 0.5], {tags: ["umbrella_stand", "holder"], clearance: 0.35});
  openBox(fx, fx.root, "interior", [0, 0, 0.25], [0.13, 0.13, 0.25], 0.008, mat, ["umbrella_stand"]);
  return fx;
};

export const coatHooks: Make = (id, ctx) => {
  const mat = ctx.look.role("furniture", ctx.room);
  const n = ctx.rand.choice([3, 4, 5]);
  const w = 0.18 * n;
  const fx = new Fixture(id, "coat_hooks", [w, 0.1, 0.12], {mount: "wall", elevation: 1.55, tags: ["coat_hooks", "hooks"], clearance: 0});
  fx.root.box([0, 0.04, 0.06], [w / 2, 0.01, 0.06], {material: mat});
  for (let i = 0; i < n; i++) {
    const x = -w / 2 + 0.09 + i * 0.18;
    fx.root.bar([x, 0.03, 0.05], [x, -0.04, 0.09], 0.007, {material: ctx.look.role("hardware", ctx.room)});
    fx.region(`hook${i}`, "container", fx.root, [x, -0.02, -0.05], [0.06, 0.06, 0.12], ["hook", "coat_hooks"]);
  }
  return fx;
};

export const UTILITY = {
  vanity, medicine_cabinet: medicineCabinet, toilet, shower_caddy: showerCaddy, towel_shelf: towelShelf,
  pedal_bin: pedalBin, toilet_paper_holder: toiletPaperHolder, soap_dispenser: soapDispenser,
  washer: frontWasher, top_washer: topWasher, dryer, utility_shelf: utilityShelf, ironing_board: ironingBoard,
  tool_holder: toolHolder, vacuum_dock: vacuumDock, console_table: consoleTable, umbrella_stand: umbrellaStand,
  coat_hooks: coatHooks,
};

export {addHandle, toggle};
