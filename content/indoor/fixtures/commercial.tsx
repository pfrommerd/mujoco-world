// Commercial and industrial fixtures: workshop, stockroom, retail and clinic rooms.
// Kitchens reuse the kitchen module grammar (commercial kitchens are packed by the same
// run machinery); these are the fixtures the other commercial spaces are built from.
import {Fixture} from "../lib/fixture.ts";
import {carcass, handleStyle} from "./carcass.tsx";
import {openBox} from "./common.tsx";
import type {Make} from "./kitchen.tsx";

// ---------------------------------------------------------------- workshop

/// A heavy workbench: thick wood top on a steel frame with a lower shelf.
export const workbench: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([1.2, 1.5, 1.8]), d = 0.7, h = 0.92;
  const wood = ctx.look.random("wood", r.fork("butcher block"), [0.07, 0.1], [0.28, 0.48], [0.55, 0.75]);
  const steel = ctx.look.role("metal");
  const fx = new Fixture(id, "workbench", [w, d, h], {tags: ["workbench", "table", "counter", "work_surface"], clearance: 0.5});
  fx.root.box([0, 0, h - 0.025], [w / 2, d / 2, 0.025], {material: wood, density: 600});
  const lx = w / 2 - 0.05, ly = d / 2 - 0.05;
  for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
    fx.root.box([sx * lx, sy * ly, (h - 0.05) / 2], [0.025, 0.025, (h - 0.05) / 2], {material: steel});
  }
  for (const y of [-ly, ly]) {
    fx.root.box([0, y, h - 0.075], [lx, 0.022, 0.025], {material: steel});
  }
  // Lower shelf and the volume above it.
  fx.root.box([0, 0, 0.18], [w / 2 - 0.06, d / 2 - 0.06, 0.012], {material: wood, density: 500});
  fx.region("shelf", "container", fx.root, [0, 0, 0.4], [w / 2 - 0.08, d / 2 - 0.08, 0.2], ["workbench", "shelf", "level0"]);
  fx.region("top", "surface", fx.root, [0, 0, h + 0.06], [w / 2 - 0.04, d / 2 - 0.04, 0.06], ["counter", "top", "workbench_top"]);
  return fx;
};

/// A roller tool chest: a stack of drawers on casters.
export const toolChest: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.6, 0.75]), d = 0.5, h = 0.9;
  const paint = ctx.look.random("painted", r.fork("enamel"), [0.98, 1], [0.58, 0.82], [0.45, 0.68]);
  const steel = ctx.look.role("metal");
  const handle = handleStyle(r.fork("handles"));
  const fx = new Fixture(id, "tool_chest", [w, d, h], {tags: ["tool_chest", "cabinet", "storage", "drawer"], clearance: 0.5});
  const casterHeight = 0.08;
  carcass(fx, {
    w, d, h, body: paint, front: paint, handle: steel, plinth: casterHeight,
    rows: [1.6, 1.2, 0.8, 0.8, 0.8].map((h, i) => ({
      h, cells: [{type: "drawer", handle, name: `drawer${i}`, tags: ["tool_chest"]}],
    })),
  }, r);
  const rubber = ctx.look.role("rubber");
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
    const x = sx * (w / 2 - 0.05), y = sy * (d / 2 - 0.05);
    fx.root.cylinder([x, y, 0.035], 0.035, 0.012, {material: rubber, quat: [0.7071, 0, 0.7071, 0]});
    fx.root.box([x, y, 0.069], [0.017, 0.019, 0.011], {material: steel});
  }
  return fx;
};

/// A wall-mounted pegboard with rows of hooks and a small parts tray at the bottom.
export const pegboard: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.9, 1.2, 1.5]), h = 0.9;
  const board = ctx.look.role("shelf", ctx.room);
  const steel = ctx.look.role("metal");
  const fx = new Fixture(id, "pegboard", [w, 0.12, h], {mount: "wall", elevation: 1.3, tags: ["pegboard", "tool_holder", "storage"], clearance: 0});
  fx.root.box([0, 0.045, h / 2], [w / 2, 0.008, h / 2], {material: board});
  // Hook pegs pointing into the room, in a grid.
  const rows = 4, cols = Math.max(3, Math.round(w / 0.22));
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const x = -w / 2 + w * (j + 0.5) / cols;
      const z = h * (0.22 + 0.56 * i / (rows - 1));
      fx.root.cylinder([x, 0.02, z], 0.004, 0.02, {material: steel, quat: [0.7071, 0.7071, 0, 0]});
    }
  }
  // Parts tray at the bottom.
  fx.root.box([0, -0.025, 0.05], [w / 2 - 0.02, 0.04, 0.008], {material: board});
  fx.root.box([0, -0.062, 0.075], [w / 2 - 0.02, 0.003, 0.017], {material: board});
  fx.region("tray", "container", fx.root, [0, -0.025, 0.125], [w / 2 - 0.04, 0.03, 0.055], ["pegboard", "shelf", "level0"]);
  return fx;
};

// ---------------------------------------------------------------- stockroom

/// A steel pallet rack: uprights, beams and decks at three levels.
export const palletRack: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([1.8, 2.2, 2.4]), d = 0.6, h = 2.0;
  const steel = ctx.look.role("metal");
  const beam = ctx.look.random("painted", r.fork("beam"), [0.05, 0.12], [0.6, 0.9], [0.5, 0.75]);
  const fx = new Fixture(id, "pallet_rack", [w, d, h], {tags: ["pallet_rack", "rack", "shelf", "storage"], clearance: 0.4});
  // Keep the bay clear across its width: its region spans the entire shelf.
  const posts = [-w / 2 + 0.03, w / 2 - 0.03];
  for (const x of posts) {
    for (const sy of [-1, 1]) fx.root.box([x, sy * (d / 2 - 0.03), h / 2], [0.03, 0.03, h / 2], {material: steel});
  }
  [0.15, 0.95, 1.75].forEach((z, i) => {
    for (const sy of [-1, 1]) fx.root.box([0, sy * (d / 2 - 0.02), z], [w / 2 - 0.03, 0.02, 0.025], {material: beam});
    fx.root.box([0, 0, z + 0.033], [w / 2 - 0.04, d / 2 - 0.02, 0.008], {material: steel, density: 600});
    const deck = z + 0.041;
    const hh = Math.min(0.3, (h - deck) / 2);
    fx.region(`level${i}`, "container", fx.root, [0, 0, deck + hh], [w / 2 - 0.08, d / 2 - 0.08, hh], ["pallet_rack", "shelf", `level${i}`]);
  });
  return fx;
};

/// An open wooden crate.
export const crate: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.float(0.35, 0.5), d = r.float(0.3, 0.4), h = r.float(0.25, 0.35);
  const wood = ctx.look.random("wood", r.fork("c"), [0.05, 0.11], [0.3, 0.6], [0.35, 0.7]);
  const fx = new Fixture(id, "crate", [w, d, h], {tags: ["crate", "bin", "container", "box"], clearance: 0.3});
  openBox(fx, fx.root, "interior", [0, 0, h / 2], [w / 2, d / 2, h / 2], 0.014, wood, ["crate", "bin"]);
  return fx;
};

/// A slatted wooden pallet.
export const pallet: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([1.0, 1.2]), d = r.choice([0.8, 1.0]);
  const wood = ctx.look.random("wood", r.fork("c"), [0.06, 0.11], [0.3, 0.55], [0.4, 0.7]);
  const fx = new Fixture(id, "pallet", [w, d, 0.144], {tags: ["pallet", "platform"], clearance: 0.3});
  // Three bottom skids and stringers. Make the deck slots narrower than the
  // packages placed on this fixture so its full top region stays usable.
  for (const y of [-d / 2 + 0.05, 0, d / 2 - 0.05]) {
    fx.root.box([0, y, 0.011], [w / 2, 0.05, 0.011], {material: wood, density: 500});
  }
  for (const x of [-w / 2 + 0.025, 0, w / 2 - 0.025]) {
    fx.root.box([x, 0, 0.072], [0.025, d / 2, 0.05], {material: wood, density: 500});
  }
  const boards = 8, gap = 0.012, board = (d - (boards - 1) * gap) / boards;
  for (let i = 0; i < boards; i++) {
    const y = -d / 2 + board / 2 + i * (board + gap);
    fx.root.box([0, y, 0.133], [w / 2, board / 2, 0.011], {material: wood, density: 500});
  }
  fx.region("top", "surface", fx.root, [0, 0, 0.194], [w / 2 - 0.02, d / 2 - 0.02, 0.05], ["pallet_top", "top", "platform"]);
  return fx;
};

// ---------------------------------------------------------------- retail

/// A retail gondola shelf: base plinth, back panel, side frames and four lipped shelves.
export const gondolaShelf: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.9, 1.2, 1.5]), d = 0.55, h = 1.7;
  const panel = ctx.look.color("painted", [0.84, 0.85, 0.82, 1]);
  const steel = ctx.look.role("metal");
  const fx = new Fixture(id, "gondola_shelf", [w, d, h], {tags: ["gondola_shelf", "shelf", "storage", "retail"], clearance: 0.5});
  fx.root.box([0, 0, 0.06], [w / 2, d / 2, 0.06], {material: steel});
  fx.root.box([0, d / 2 - 0.01, (h + 0.12) / 2], [w / 2, 0.01, (h - 0.12) / 2], {material: panel});
  for (const sx of [-1, 1]) fx.root.box([sx * (w / 2 - 0.01), 0, (h + 0.12) / 2], [0.01, d / 2, (h - 0.12) / 2], {material: panel});
  const levels = 4, z0 = 0.25, z1 = h - 0.15;
  for (let i = 0; i < levels; i++) {
    const z = z0 + i * (z1 - z0) / (levels - 1);
    fx.root.box([0, -0.01, z], [w / 2 - 0.02, d / 2 - 0.03, 0.009], {material: panel, density: 400});
    // Price rail along the front edge.
    fx.root.box([0, -d / 2 + 0.025, z + 0.03], [w / 2 - 0.02, 0.004, 0.021], {material: steel});
    fx.region(`level${i}`, "container", fx.root, [0, -0.02, z + 0.15], [w / 2 - 0.05, d / 2 - 0.06, 0.14], ["gondola_shelf", "shelf", `level${i}`]);
  }
  return fx;
};

/// A checkout counter: drawers and a door under a countertop.
export const checkoutCounter: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([1.2, 1.4, 1.6]), d = 0.6, h = 0.95;
  const body = ctx.look.color("laminate", [0.3, 0.33, 0.35, 1]);
  const topMat = ctx.look.color("laminate", [0.18, 0.2, 0.22, 1]);
  const steel = ctx.look.role("metal");
  const handle = handleStyle(r.fork("handles"));
  const fx = new Fixture(id, "checkout_counter", [w, d, h], {tags: ["checkout_counter", "counter", "register"], clearance: 0.6});
  const top = 0.03, bodyH = h - top;
  carcass(fx, {w, d, h: bodyH, plinth: 0.08, body, front: body, handle: steel, closedTop: false,
               rows: [{h: 0.65, cells: [{type: "door", handle, shelves: 1, name: "under", tags: ["checkout"]}]},
                      {h: 0.35, cells: [{type: "drawer", handle, name: "drawer", tags: ["register_drawer"]}]}]}, r);
  fx.root.box([0, -0.015, bodyH + top / 2], [w / 2 + 0.0025, d / 2 + 0.015, top / 2], {material: topMat});
  fx.region("top", "surface", fx.root, [0, -0.015, h + 0.06], [w / 2 - 0.04, d / 2 - 0.02, 0.06], ["counter", "top", "checkout_top"]);
  return fx;
};

// ---------------------------------------------------------------- clinic

/// An examination table: padded top on a steel frame with a lower shelf and a paper roll.
export const examTable: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = 0.7, d = r.choice([1.8, 1.9, 2.0]), h = 0.82;
  const pad = ctx.look.random("plastic", r.fork("vinyl"), [0.47, 0.61], [0.32, 0.58], [0.32, 0.52]);
  const steel = ctx.look.role("metal");
  const paper = ctx.look.random("paper", r.fork("p"), [0, 1], [0, 0.05], [0.85, 0.98]);
  const fx = new Fixture(id, "exam_table", [w, d, h], {tags: ["exam_table", "table", "medical", "counter"], clearance: 0.6});
  fx.root.box([0, 0, h - 0.04], [w / 2, d / 2, 0.04], {material: pad, density: 300});
  const lx = w / 2 - 0.06, ly = d / 2 - 0.08;
  for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
    fx.root.box([sx * lx, sy * ly, (h - 0.08) / 2], [0.02, 0.02, (h - 0.08) / 2], {material: steel});
  }
  for (const sy of [-1, 1]) fx.root.bar([-lx, sy * ly, 0.25], [lx, sy * ly, 0.25], 0.012, {material: steel});
  fx.root.box([0, 0, 0.28], [w / 2 - 0.08, d / 2 - 0.1, 0.01], {material: steel, density: 500});
  fx.region("shelf", "container", fx.root, [0, 0, 0.44], [w / 2 - 0.1, d / 2 - 0.12, 0.15], ["exam_table", "shelf", "level0"]);
  const usableDepth = d - 0.22;
  fx.region("top", "surface", fx.root, [0, -0.07, h + 0.06], [w / 2 - 0.04, usableDepth / 2, 0.06], ["counter", "top", "exam_top"]);
  // Paper roll across the head end.
  fx.root.cylinder([0, d / 2 - 0.06, h + 0.045], 0.045, w / 2 - 0.06, {material: paper, quat: [0.7071, 0, 0.7071, 0], density: 200});
  return fx;
};

/// A medical cabinet: glass-fronted upper storage over drawers.
export const medicalCabinet: Make = (id, ctx) => {
  const r = ctx.rand;
  const w = r.choice([0.8, 0.9, 1.0]), d = 0.45, h = 1.8;
  const body = ctx.look.color("painted", [0.91, 0.93, 0.92, 1]);
  const steel = ctx.look.role("metal");
  const glass = ctx.look.role("glass");
  const handle = handleStyle(r.fork("handles"));
  const fx = new Fixture(id, "medical_cabinet", [w, d, h], {tags: ["medical_cabinet", "cabinet", "storage", "medical"], clearance: 0.5});
  carcass(fx, {w, d, h, plinth: 0.08, body, front: body, handle: steel, glass, closedTop: true,
               rows: [{h: 0.5, cells: [{type: "drawer", handle, name: "drawer", tags: ["medical_drawer"]}]},
                      {h: 1.3, cells: [{type: "door2", handle, shelves: 3, name: "upper", tags: ["medical_cabinet"], glass: true}]}]}, r);
  return fx;
};

export const COMMERCIAL = {
  workbench, tool_chest: toolChest, pegboard, pallet_rack: palletRack, crate, pallet,
  gondola_shelf: gondolaShelf, checkout_counter: checkoutCounter, exam_table: examTable, medical_cabinet: medicalCabinet,
};
