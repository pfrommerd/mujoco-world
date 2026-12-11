// Office, dining, living-room and bedroom fixtures.
import {Fixture} from "../lib/fixture.ts";
import {carcass, Cell, handleStyle, hingeSide, makeDoor, addHandle, HandleStyle} from "./carcass.tsx";
import {button, Ctx, knob, mats, openBox, toggle, block, wallShelves} from "./common.tsx";
import type {Make} from "./kitchen.tsx";

const handles = (ctx: Ctx): HandleStyle => handleStyle(ctx.rand.fork("handles@" + ctx.room));

function furniture(ctx: Ctx, id: string, role: "furniture" | "office" | "shelf" = "furniture") {
  const m = mats(ctx, id, role);
  return {...m, body: ctx.look.role(role, ctx.room), front: ctx.look.role(role, ctx.room)};
}

// ---------------------------------------------------------------- office

export const filingCabinet: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const lateral = (o.lateral as boolean) ?? r.bool(0.35);
  const n = (o.drawers as number) ?? (lateral ? r.choice([2, 3]) : r.choice([2, 3, 4]));
  const w = lateral ? r.choice([0.76, 0.9]) : r.choice([0.38, 0.46]);
  const d = lateral ? 0.46 : r.choice([0.62, 0.7]);
  const h = 0.36 * n + 0.05;
  const m = mats(ctx, id);
  const metal = r.bool(0.7) ? ctx.look.role("furniture_alt", ctx.room) : ctx.look.role("office", ctx.room);
  const handle: HandleStyle = r.choice(["bar", "edge", "long"]);
  const fx = new Fixture(id, "filing_cabinet", [w, d, h], {tags: ["filing_cabinet", "storage", "office", "drawers"], clearance: lateral ? 0.6 : 0.8});
  const rows: {h: number; cells: Cell[]}[] = Array.from({length: n}, (_, i) => ({h: 1, cells: [{
    type: "drawer", handle, name: `drawer${n - 1 - i}`, tags: ["filing", "files"],
    // Hanging-file rails along the drawer sides, and divider slots.
    interior: (f, part, c, half, name) => {
      const ax = lateral ? 1 : 0;
      const rail = lateral ? [half[0], 0.004, 0.004] : [0.004, half[1], 0.004];
      for (const s of [-1, 1]) {
        const p = lateral ? [c[0], c[1] + s * (half[1] - 0.006), c[2] + half[2] - 0.01] : [c[0] + s * (half[0] - 0.006), c[1], c[2] + half[2] - 0.01];
        part.box(p, rail, {material: m.metal, density: 1500});
      }
      // Two fixed dividers make three file sections.
      const k = 3;
      for (let i = 1; i < k; i++) {
        const p = lateral ? [c[0] - half[0] + (2 * half[0] * i) / k, c[1], c[2] - half[2] + 0.06] : [c[0], c[1] - half[1] + (2 * half[1] * i) / k, c[2] - half[2] + 0.06];
        part.box(p, lateral ? [0.002, half[1] - 0.01, 0.06] : [half[0] - 0.01, 0.002, 0.06], {material: m.metal, density: 1500});
      }
      for (let i = 0; i < k; i++) {
        const p = lateral ? [c[0] - half[0] + (2 * half[0] * (i + 0.5)) / k, c[1], c[2]] : [c[0], c[1] - half[1] + (2 * half[1] * (i + 0.5)) / k, c[2]];
        const hh = lateral ? [half[0] / k - 0.006, half[1] - 0.01, half[2] - 0.01] : [half[0] - 0.01, half[1] / k - 0.006, half[2] - 0.01];
        f.region(`${name}_section${i}`, "container", part, p, hh, ["filing", "section", `section${i}`], name);
      }
      void ax;
    },
  }]}));
  carcass(fx, {w, d, h, rows, plinth: 0.04, body: metal, front: metal, handle: m.handle, t: 0.012}, r);
  button(fx, fx.root, "lock", [w / 2 - 0.05, -d / 2, h - 0.03], [0, -1, 0], m.metal, "lock", 0.009);
  fx.params = {lateral, drawers: n};
  return fx;
};

export const desk: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([1.2, 1.4, 1.6]), d = r.choice([0.65, 0.75]), h = 0.75;
  const m = furniture(ctx, id, "office");
  const handle = handles(ctx);
  const fx = new Fixture(id, "desk", [w, d, h], {tags: ["desk", "office", "surface"], clearance: 0.9});
  const root = fx.root;
  root.box([0, 0, h - 0.015], [w / 2, d / 2, 0.015], {material: m.body});
  fx.region("top", "surface", root, [0, 0, h + 0.06], [w / 2 - 0.04, d / 2 - 0.04, 0.06], ["desk", "top", "work_surface"]);
  // A drawer pedestal on one side, a panel leg on the other, a modesty panel at the back.
  const side = r.bool() ? 1 : -1;
  const pw = 0.42;
  root.box([-side * (w / 2 - 0.02), 0, (h - 0.03) / 2], [0.02, d / 2 - 0.02, (h - 0.03) / 2], {material: m.body});
  root.box([0, d / 2 - 0.04, h * 0.55], [w / 2 - 0.04, 0.01, h * 0.25], {material: m.body});
  const ped = new Fixture(id + "_ped", "pedestal", [pw, d - 0.04, h - 0.03]);
  carcass(ped, {w: pw, d: d - 0.04, h: h - 0.03, rows: [{h: 0.4, cells: [{type: "drawer", handle, name: "drawer2", tags: ["desk_drawer"]}]}, {h: 0.2, cells: [{type: "drawer", handle, name: "drawer1", tags: ["desk_drawer"]}]}, {h: 0.15, cells: [{type: "drawer", handle, name: "drawer0", tags: ["desk_drawer"]}]}],
               plinth: 0.02, body: m.body, front: m.front, handle: m.handle, closedTop: true}, r);
  mergeInto(fx, ped, [side * (w / 2 - pw / 2 - 0.005), 0, 0]);
  fx.region("kneehole", "container", root, [-side * (pw / 2 - 0.02), -0.05, 0.33], [(w - pw) / 2 - 0.08, d / 2 - 0.1, 0.32], ["kneehole"]);
  fx.params = {pedestal: side};
  return fx;
};

/// Move every part, geom, site, region and articulation of `src` into `dst` at offset.
export function mergeInto(dst: Fixture, src: Fixture, offset: number[]) {
  const shift = (p: number[]) => [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]];
  const prefix = (name: string) => name.replace(src.id, dst.id);
  // Regions the destination already has (its top) are dropped with their sites.
  const dropped = Object.entries(src.regions).filter(([k]) => dst.regions[k]).map(([, r]) => r.name);
  src.root.geoms.forEach(g => { g.attrs.pos = shift(g.attrs.pos as number[]); dst.root.geoms.push(g); });
  src.root.sites.filter(s => !dropped.includes(s.name as string)).forEach(s => { s.pos = shift(s.pos as number[]); s.name = prefix(s.name as string); dst.root.sites.push(s); });
  const rename = (part: typeof src.root) => {
    (part as {name: string}).name = prefix(part.name);
    if (part.joint) part.joint.name = prefix(part.joint.name);
    part.sites.forEach(s => (s.name = prefix(s.name as string)));
    part.children.forEach(rename);
  };
  src.root.children.forEach(c => {
    c.pose = {pos: shift(c.pose.pos) as [number, number, number], quat: c.pose.quat};
    c.parent = dst.root;
    rename(c);
    dst.root.children.push(c);
  });
  for (const [k, reg] of Object.entries(src.regions)) {
    reg.name = prefix(reg.name);
    if (reg.part === src.root) { reg.part = dst.root; reg.pos = shift(reg.pos) as [number, number, number]; }
    if (!dst.regions[k]) dst.regions[k] = reg;
  }
  for (const [k, a] of Object.entries(src.arts)) {
    a.name = prefix(a.name);
    if (a.handle) a.handle = prefix(a.handle);
    dst.arts[k] = a;
  }
  for (const [k, c] of Object.entries(src.controls)) dst.controls[k] = {...c, name: prefix(c.name)};
}

export const bookshelf: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const w = r.choice([0.6, 0.8, 0.9, 1.0]), d = r.choice([0.3, 0.35]), h = (o.h as number) ?? r.choice([1.2, 1.8, 2.0]);
  const m = furniture(ctx, id, "shelf");
  const levels = Math.round(h / 0.36);
  const fx = new Fixture(id, "bookshelf", [w, d, h], {tags: ["bookshelf", "shelf", "storage"], clearance: 0.6});
  carcass(fx, {w, d, h, rows: [{h: 1, cells: [{type: "open", shelves: levels - 1, name: "shelf", tags: ["bookshelf"]}]}], plinth: 0.05, body: m.body, front: m.front, handle: m.handle}, r);
  return fx;
};

export const supplyCabinet: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.8, 0.9]), d = 0.45, h = r.choice([1.8, 1.95]);
  const m = furniture(ctx, id, "office");
  const fx = new Fixture(id, "supply_cabinet", [w, d, h], {tags: ["supply_cabinet", "cabinet", "storage", "office", "tall"], clearance: 0.6});
  carcass(fx, {w, d, h, rows: [{h: 1, cells: [{type: "door2", handle: r.choice(["long", "bar"] as HandleStyle[]), shelves: 4, name: "doors", tags: ["supplies"]}]}], plinth: 0.05,
               body: m.body, front: m.front, handle: m.handle, handleHeight: "middle"}, r);
  return fx;
};

export const printer: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.4, 0.48), d = r.float(0.36, 0.42), h = r.float(0.22, 0.28);
  const m = mats(ctx, id);
  const body = r.bool() ? ctx.look.color("plastic", [0.92, 0.92, 0.9, 1], "printer") : m.dark;
  const fx = new Fixture(id, "printer", [w, d, h], {mount: "counter", tags: ["printer", "office", "appliance"], clearance: 0.4});
  const root = fx.root;
  root.box([0, 0.02, h * 0.62], [w / 2, d / 2 - 0.02, h * 0.38], {material: body});
  root.box([-w / 2 + 0.01, 0, 0.065], [0.01, d / 2, 0.065], {material: body});
  root.box([w / 2 - 0.01, 0, 0.065], [0.01, d / 2, 0.065], {material: body});
  root.box([0, d / 2 - 0.01, 0.065], [w / 2 - 0.02, 0.01, 0.065], {material: body});
  root.box([0, 0, 0.003], [w / 2 - 0.02, d / 2 - 0.02, 0.003], {material: body});
  // Paper tray: a drawer at the bottom.
  const tray = root.child("tray", [0, -d / 2 + 0.008, 0.065], {type: "slide", axis: [0, -1, 0], range: [0, d * 0.7], damping: 1, frictionloss: 0.2});
  tray.box([0, 0, 0], [w / 2 - 0.022, 0.008, 0.055], {material: body, density: 500});
  openBox(fx, tray, "tray", [0, d / 2 - 0.02, -0.02], [w / 2 - 0.04, d / 2 - 0.04, 0.03], 0.004, body, ["paper_tray", "printer"]);
  fx.art("tray", "drawer", tray, 0, d * 0.6, ["printer"], tray.site(`${id}_tray_handle`, [0, -0.01, 0.03]));
  fx.regions.tray.access = "tray";
  // Output tray on top front.
  root.box([0, -d / 2 + 0.06, h * 0.62], [w / 2 - 0.06, 0.06, 0.004], {material: body});
  fx.region("output", "surface", root, [0, -d / 4 + 0.03, h + 0.04], [w / 2 - 0.06, d / 4, 0.04], ["printer_output", "top"]);
  button(fx, root, "power", [w / 2 - 0.04, -d / 2 + 0.04, h], [0, 0, 1], m.dark, "printer", 0.008);
  return fx;
};

export const deskLamp: Make = (id, ctx) => {
  const r = ctx.rand;
  const m = mats(ctx, id);
  const mat = ctx.look.random("metal", r.fork("c"), [0, 1], [0, 0.6], [0.1, 0.9]);
  const fx = new Fixture(id, "desk_lamp", [0.18, 0.18, 0.45], {mount: "counter", tags: ["lamp", "desk_lamp", "light"], clearance: 0.3});
  const root = fx.root;
  root.cylinder([0, 0, 0.012], 0.08, 0.012, {material: mat});
  toggle(fx, root, "switch", [0.05, -0.04, 0.03], [1, 0, 0], m.dark, "lamp", [0.008, 0.006, 0.006]);
  root.cylinder([0, 0, 0.18], 0.01, 0.16, {material: mat});
  // Friction holds the lamp head wherever it is aimed.
  const head = root.child("head", [0, 0, 0.34], {type: "hinge", axis: [1, 0, 0], range: [-0.8, 0.8], damping: 0.5, frictionloss: 1.5});
  head.bar([0, 0, 0], [0, -0.14, 0.04], 0.008, {material: mat, density: 800});
  head.cylinder([0, -0.16, 0.02], 0.05, 0.035, {material: mat, density: 400});
  fx.art("head", "lever", head, 0, 0.6, ["lamp"], head.site(`${id}_head_handle`, [0, -0.16, 0.06]));
  return fx;
};

export const mailSorter: Make = (id, ctx) => {
  const r = ctx.rand;
  const n = r.choice([3, 4, 5]);
  const mat = ctx.look.role("furniture", ctx.room);
  const w = 0.07 * n + 0.02;
  const fx = new Fixture(id, "mail_sorter", [w, 0.24, 0.26], {mount: "counter", tags: ["mail_sorter", "office"], clearance: 0.3});
  fx.root.box([0, 0, 0.006], [w / 2, 0.12, 0.006], {material: mat});
  fx.root.box([0, 0.115, 0.13], [w / 2, 0.005, 0.13], {material: mat});
  for (let i = 0; i <= n; i++) fx.root.box([-w / 2 + 0.01 + i * 0.07, 0, 0.11], [0.004, 0.12, 0.11], {material: mat});
  for (let i = 0; i < n; i++) fx.region(`slot${i}`, "container", fx.root, [-w / 2 + 0.045 + i * 0.07, -0.005, 0.1], [0.025, 0.1, 0.09], ["mail_slot", `slot${i}`]);
  return fx;
};

export const whiteboard: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.9, 1.2, 1.5]), h = r.choice([0.6, 0.9]);
  const frame = ctx.look.role("furniture_alt", ctx.room);
  const fx = new Fixture(id, "whiteboard", [w, 0.06, h], {mount: "wall", elevation: 0.95, tags: ["whiteboard", "office"], clearance: 0});
  const root = fx.root;
  root.box([0, 0.02, h / 2], [w / 2, 0.01, h / 2], {material: frame});
  root.box([0, 0.009, h / 2], [w / 2 - 0.02, 0.002, h / 2 - 0.02], {material: ctx.look.color("ceramic", [0.97, 0.97, 0.97, 1], "board")});
  root.box([0, -0.01, 0.012], [w / 2 - 0.05, 0.03, 0.006], {material: frame});
  root.box([0, -0.038, 0.025], [w / 2 - 0.05, 0.003, 0.01], {material: frame});
  fx.region("tray", "container", root, [0, -0.012, 0.04], [w / 2 - 0.06, 0.022, 0.025], ["whiteboard_tray"]);
  fx.region("board", "surface", root, [0, -0.02, h / 2], [w / 2 - 0.05, 0.03, h / 2 - 0.06], ["board", "wipe"]);
  return fx;
};

export const powerStrip: Make = (id, ctx) => {
  const m = mats(ctx, id);
  const fx = new Fixture(id, "power_strip", [0.3, 0.06, 0.04], {mount: "counter", tags: ["power_strip", "office"], clearance: 0.2});
  fx.root.box([0, 0, 0.02], [0.15, 0.03, 0.02], {material: ctx.look.color("plastic", [0.95, 0.95, 0.95, 1], "strip")});
  toggle(fx, fx.root, "switch", [0.12, 0, 0.042], [0, 1, 0], ctx.look.color("plastic", [0.8, 0.1, 0.1, 1], "switch_red"), "power", [0.008, 0.01, 0.006]);
  void m;
  return fx;
};

export const wasteBin: Make = (id, ctx, o = {}) => {
  const r = ctx.rand;
  const kind = (o.kind as string) ?? "trash";
  const w = r.float(0.24, 0.32), h = r.float(0.3, 0.42);
  const mat = kind === "recycling" ? ctx.look.color("plastic", [0.1, 0.35, 0.75, 1], "recycle") : ctx.look.random("plastic", r.fork("c"), [0, 1], [0, 0.5], [0.15, 0.85]);
  const fx = new Fixture(id, kind === "recycling" ? "recycling_bin" : "trash_bin", [w, w, h], {tags: ["bin", kind === "recycling" ? "recycling" : "trash"], clearance: 0.35});
  openBox(fx, fx.root, "interior", [0, 0, h / 2], [w / 2, w / 2, h / 2], 0.008, mat, ["bin", kind === "recycling" ? "recycling" : "trash"]);
  return fx;
};

// ---------------------------------------------------------------- dining / living

export const sideboard: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([1.2, 1.5, 1.8]), d = 0.45, h = r.choice([0.8, 0.9]);
  const m = furniture(ctx, id);
  const handle = handles(ctx);
  const n = Math.round(w / 0.6);
  const fx = new Fixture(id, "sideboard", [w, d, h], {tags: ["sideboard", "cabinet", "storage", "surface"], clearance: 0.6});
  carcass(fx, {w, d, h, plinth: 0.08, body: m.body, front: m.front, handle: m.handle,
               rows: [{h: 0.6, cells: Array.from({length: n}, (_, i) => ({type: "door", handle, shelves: 1, hinge: hingeSide(i, n), tags: ["sideboard"]} as Cell))},
                      {h: 0.15, cells: Array.from({length: n}, () => ({type: "drawer", handle, tags: ["sideboard"]} as Cell))}]}, r);
  return fx;
};

export const tvStand: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([1.2, 1.5, 1.8]), d = 0.42, h = r.choice([0.5, 0.6]);
  const m = furniture(ctx, id);
  const handle = handles(ctx);
  const fx = new Fixture(id, "tv_stand", [w, d, h], {tags: ["tv_stand", "cabinet", "storage", "surface"], clearance: 0.6});
  carcass(fx, {w, d, h, legs: r.bool() ? {height: 0.12, material: m.handle} : undefined, plinth: 0, body: m.body, front: m.front, handle: m.handle,
               rows: [{h: 1, cells: [{type: "door", handle, shelves: 0, hinge: "left", name: "door_l", tags: ["tv_stand"]}, {type: "drawer", handle, name: "drawer", tags: ["tv_stand", "console"]}, {type: "door", handle, shelves: 0, hinge: "right", name: "door_r", tags: ["tv_stand"]}]}]}, r);
  // A TV on top (static, visual and collision).
  const tw = Math.min(w - 0.2, r.choice([0.9, 1.1, 1.25]));
  fx.root.box([0, 0.06, h + 0.01], [0.15, 0.08, 0.01], {material: m.dark});
  fx.root.box([0, 0.08, h + 0.07], [0.02, 0.02, 0.06], {material: m.dark});
  fx.root.box([0, 0.08, h + 0.12 + tw * 0.28], [tw / 2, 0.025, tw * 0.28], {material: m.dark});
  fx.removeRegion("top");
  fx.region("top", "surface", fx.root, [0, -d / 4 + 0.01, h + 0.05], [w / 2 - 0.04, d / 4 - 0.03, 0.05], ["top", "tv_stand"]);
  return fx;
};

export const floorLamp: Make = (id, ctx) => {
  const r = ctx.rand;
  const m = mats(ctx, id);
  const mat = ctx.look.random("metal", r.fork("c"), [0, 1], [0, 0.4], [0.1, 0.8]);
  const shade = ctx.look.random("fabric", r.fork("s"), [0.05, 0.15], [0.05, 0.3], [0.75, 0.95]);
  const h = r.float(1.4, 1.7);
  const fx = new Fixture(id, "floor_lamp", [0.36, 0.36, h], {tags: ["lamp", "floor_lamp", "light"], clearance: 0.4});
  fx.root.cylinder([0, 0, 0.015], 0.15, 0.015, {material: mat});
  fx.root.cylinder([0, 0, h / 2], 0.012, h / 2, {material: mat});
  fx.root.cylinder([0, 0, h - 0.1], 0.17, 0.12, {material: shade, collide: false});
  // A knob switch on the pole at hand height.
  knob(fx, fx.root, "switch", [0, -0.012, 1.0], [0, -1, 0], m.dark, "lamp", [0, 1.2], "toggle", 0.015);
  return fx;
};

export const ottoman: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.45, 0.7), d = r.float(0.4, 0.5), h = r.float(0.38, 0.45);
  const fabric = ctx.look.role("upholstery", ctx.room);
  const fx = new Fixture(id, "ottoman", [w, d, h], {tags: ["ottoman", "storage"], clearance: 0.5});
  openBox(fx, fx.root, "interior", [0, 0, (h - 0.06) / 2 + 0.02], [w / 2, d / 2, (h - 0.06) / 2], 0.02, fabric, ["ottoman", "storage"]);
  const lid = fx.root.child("lid", [0, d / 2, h - 0.04], {type: "hinge", axis: [1, 0, 0], range: [-1.8, 0], damping: 1, frictionloss: 0.3});
  lid.box([0, -d / 2, 0.02], [w / 2, d / 2, 0.02], {material: fabric, density: 300});
  fx.art("lid", "lid", lid, 0, -1.68, ["ottoman"], lid.site(`${id}_lid_handle`, [0, -d + 0.02, 0.04]));
  fx.regions.interior.access = "lid";
  fx.region("top", "surface", lid, [0, -d / 2, 0.04 + 0.05], [w / 2 - 0.04, d / 2 - 0.04, 0.05], ["top"]);
  return fx;
};

export const toyBin: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.4, 0.6), d = r.float(0.3, 0.4), h = r.float(0.25, 0.35);
  const mat = ctx.look.random("plastic", r.fork("c"), [0, 1], [0.4, 0.9], [0.5, 0.95]);
  const fx = new Fixture(id, "toy_bin", [w, d, h], {tags: ["toy_bin", "bin", "basket"], clearance: 0.4});
  openBox(fx, fx.root, "interior", [0, 0, h / 2], [w / 2, d / 2, h / 2], 0.01, mat, ["toy_bin", "bin", "basket"]);
  return fx;
};

export const magazineRack: Make = (id, ctx) => {
  const wood = ctx.look.role("furniture", ctx.room);
  const fx = new Fixture(id, "magazine_rack", [0.4, 0.22, 0.4], {tags: ["magazine_rack"], clearance: 0.35});
  openBox(fx, fx.root, "interior", [0, 0, 0.2], [0.2, 0.11, 0.2], 0.012, wood, ["magazine_rack"]);
  return fx;
};

export const shelving: Make = (id, ctx) => bookshelf(id, ctx, {h: ctx.rand.choice([1.2, 1.6])});

// ---------------------------------------------------------------- bedroom

export const bed: Make = (id, ctx) => {
  const r = ctx.rand;
  const size = r.weighted({single: 1, double: 2, queen: 2});
  const w = {single: 1.0, double: 1.4, queen: 1.6}[size], l = 2.05;
  const frame = ctx.look.role("furniture", ctx.room);
  const linen = ctx.look.role("fabric", ctx.room);
  const fx = new Fixture(id, "bed", [w, l, 0.55], {tags: ["bed", "surface"], clearance: 0.6});
  const root = fx.root;
  const legs = 0.18;
  for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) root.box([sx * (w / 2 - 0.03), sy * (l / 2 - 0.03), legs / 2], [0.03, 0.03, legs / 2], {material: frame});
  root.box([0, 0, legs + 0.05], [w / 2, l / 2, 0.05], {material: frame});
  root.box([0, -0.02, legs + 0.1 + 0.11], [w / 2 - 0.02, l / 2 - 0.04, 0.11], {material: linen});
  root.box([0, l / 2 - 0.03, 0.5], [w / 2, 0.03, 0.5], {material: frame});
  fx.region("top", "surface", root, [0, -0.1, legs + 0.32 + 0.08], [w / 2 - 0.08, l / 2 - 0.3, 0.08], ["bed", "top"]);
  fx.region("head", "surface", root, [0, l / 2 - 0.3, legs + 0.32 + 0.08], [w / 2 - 0.1, 0.2, 0.08], ["bed_head", "pillow_area"]);
  fx.region("under", "container", root, [0, -0.2, legs / 2 + 0.005], [w / 2 - 0.1, l / 2 - 0.4, legs / 2 - 0.01], ["under_bed"]);
  fx.params = {size};
  return fx;
};

export const nightstand: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.4, 0.55), d = 0.4, h = r.float(0.5, 0.62);
  const m = furniture(ctx, id);
  const handle = handles(ctx);
  const fx = new Fixture(id, "nightstand", [w, d, h], {tags: ["nightstand", "storage", "surface"], clearance: 0.5});
  carcass(fx, {w, d, h, plinth: 0.05, body: m.body, front: m.front, handle: m.handle,
               rows: r.bool() ? [{h: 0.6, cells: [{type: "open", tags: ["nightstand"], name: "shelf"}]}, {h: 0.4, cells: [{type: "drawer", handle, name: "drawer", tags: ["nightstand"]}]}]
                             : [{h: 0.5, cells: [{type: "drawer", handle, name: "drawer1", tags: ["nightstand"]}]}, {h: 0.5, cells: [{type: "drawer", handle, name: "drawer", tags: ["nightstand"]}]}]}, r);
  return fx;
};

export const dresser: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.8, 1.0, 1.2, 1.5]), d = 0.48, h = r.choice([0.8, 0.95, 1.1]);
  const m = furniture(ctx, id);
  const handle = handles(ctx);
  const cols = w > 1.1 ? 2 : 1;
  const n = Math.round(h / 0.25);
  const fx = new Fixture(id, "dresser", [w, d, h], {tags: ["dresser", "storage", "drawers", "surface"], clearance: 0.7});
  carcass(fx, {w, d, h, plinth: 0.06, body: m.body, front: m.front, handle: m.handle,
               rows: Array.from({length: n}, (_, i) => ({h: 1, cells: Array.from({length: cols}, (_, j) => ({type: "drawer", handle, name: `drawer${n - 1 - i}_${j}`, tags: ["dresser", "clothes"]} as Cell))}))}, r);
  return fx;
};

export const wardrobe: Make = (id, ctx) => {
  const r = ctx.rand;
  const sliding = r.bool(0.4);
  const w = r.choice([1.0, 1.2, 1.5]), d = 0.6, h = r.choice([2.0, 2.1]);
  const m = furniture(ctx, id);
  const handle: HandleStyle = r.choice(["long", "bar", "knob"]);
  const fx = new Fixture(id, "wardrobe", [w, d, h], {tags: ["wardrobe", "storage", "closet", "tall"], clearance: sliding ? 0.5 : 0.8});
  const hang = (f: Fixture, part: typeof fx.root, c: number[], half: number[], name: string) => {
    // A hanging rod near the top and a shelf above it.
    part.box([c[0], c[1], c[2] + half[2] - 0.25], [half[0], half[1], 0.009], {material: m.body});
    part.capsule([c[0], c[1], c[2] + half[2] - 0.32], 0.013, half[0], {material: m.handle, quat: [0.7071, 0, 0.7071, 0]});
    f.region(`${name}_rod`, "container", part, [c[0], c[1], c[2] + half[2] - 0.42], [half[0] - 0.05, 0.08, 0.16], ["rod", "wardrobe"], f.arts[`${name}_l`] ? `${name}_l` : f.arts[`${name}_0`] ? `${name}_0` : name);
    f.region(`${name}_top`, "container", part, [c[0], c[1], c[2] + half[2] - 0.12], [half[0] - 0.02, half[1] - 0.02, 0.1], ["shelf", "wardrobe", "wardrobe_shelf"], f.arts[`${name}_l`] ? `${name}_l` : f.arts[`${name}_0`] ? `${name}_0` : name);
    f.region(`${name}_floor`, "container", part, [c[0], c[1], c[2] - half[2] + 0.12], [half[0] - 0.02, half[1] - 0.02, 0.11], ["wardrobe_floor", "wardrobe"], f.arts[`${name}_l`] ? `${name}_l` : f.arts[`${name}_0`] ? `${name}_0` : name);
  };
  carcass(fx, {w, d, h, plinth: 0.06, body: m.body, front: m.front, handle: m.handle, handleHeight: "middle",
               rows: [{h: 1, cells: [{type: sliding ? "sliding2" : "door2", handle, shelves: 0, name: "doors", tags: ["wardrobe"], interior: hang}]}]}, r);
  fx.removeRegion("doors");
  fx.params = {sliding};
  return fx;
};

export const hamper: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.38, 0.5), d = r.float(0.32, 0.4), h = r.float(0.5, 0.65);
  const mat = ctx.look.random("fabric", r.fork("c"), [0, 1], [0.1, 0.5], [0.4, 0.9]);
  const fx = new Fixture(id, "hamper", [w, d, h], {tags: ["hamper", "laundry", "bin"], clearance: 0.4});
  openBox(fx, fx.root, "interior", [0, 0, h / 2], [w / 2, d / 2, h / 2], 0.012, mat, ["hamper", "laundry"]);
  if (r.bool(0.5)) {
    const lid = fx.root.child("lid", [0, d / 2, h], {type: "hinge", axis: [1, 0, 0], range: [-1.9, 0], damping: 0.3, frictionloss: 0.1});
    lid.box([0, -d / 2, 0.008], [w / 2, d / 2, 0.008], {material: mat, density: 300});
    fx.art("lid", "lid", lid, 0, -1.68, ["hamper"], lid.site(`${id}_lid_handle`, [0, -d + 0.02, 0.02]));
    fx.regions.interior.access = "lid";
  }
  return fx;
};

export const shoeRack: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.6, 0.8, 1.0]), d = 0.32, levels = r.choice([2, 3]);
  const mat = ctx.look.role("shelf", ctx.room);
  const fx = new Fixture(id, "shoe_rack", [w, d, 0.2 * levels + 0.05], {tags: ["shoe_rack", "shelf"], clearance: 0.5});
  const h = 0.2 * levels + 0.05;
  for (const sx of [-1, 1]) fx.root.box([sx * (w / 2 - 0.01), 0, h / 2], [0.01, d / 2, h / 2], {material: mat});
  for (let i = 0; i < levels; i++) {
    const z = 0.05 + i * 0.2;
    fx.root.box([0, 0, z], [w / 2 - 0.02, d / 2, 0.008], {material: mat});
    fx.region(`shelf${i}`, "surface", fx.root, [0, 0, z + 0.008 + 0.08], [w / 2 - 0.04, d / 2 - 0.02, 0.08], ["shoe_rack", "shelf", `level${i}`]);
  }
  return fx;
};

export const HOME = {
  filing_cabinet: filingCabinet, desk, bookshelf, supply_cabinet: supplyCabinet, printer, desk_lamp: deskLamp,
  mail_sorter: mailSorter, whiteboard, power_strip: powerStrip, trash_bin: wasteBin,
  recycling_bin: ((id, ctx) => wasteBin(id, ctx, {kind: "recycling"})) as Make,
  sideboard, tv_stand: tvStand, floor_lamp: floorLamp, ottoman, toy_bin: toyBin, magazine_rack: magazineRack,
  shelving, bed, nightstand, dresser, wardrobe, hamper, shoe_rack: shoeRack,
};

export {block, wallShelves, makeDoor, addHandle};
