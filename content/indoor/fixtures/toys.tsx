// Toys that are fixtures (they have openings tasks target).
import {Fixture} from "../lib/fixture.ts";
import {Ctx} from "./common.tsx";
import type {Make} from "./kitchen.tsx";

/// A shape sorter: a box whose lid has three openings; shapes dropped through land inside.
export const shapeSorter: Make = (id, ctx) => {
  const mat = ctx.look.random("plastic", ctx.rand.fork("c"), [0, 1], [0.6, 0.9], [0.6, 0.9]);
  const w = 0.22, d = 0.16, h = 0.12, t = 0.008;
  const fx = new Fixture(id, "shape_sorter", [w, d, h], {mount: "counter", tags: ["shape_sorter", "toy"], clearance: 0.3});
  const r = fx.root;
  r.box([0, 0, t / 2], [w / 2, d / 2, t / 2], {material: mat});
  for (const s of [-1, 1]) {
    r.box([s * (w / 2 - t / 2), 0, h / 2], [t / 2, d / 2, h / 2], {material: mat});
    r.box([0, s * (d / 2 - t / 2), h / 2], [w / 2 - t, t / 2, h / 2], {material: mat});
  }
  // Lid with three 5 cm openings, built as bars around them.
  const holes = [-0.065, 0, 0.065];
  r.box([0, 0.055, h - t / 2], [w / 2 - t, 0.025, t / 2], {material: mat});
  r.box([0, -0.055, h - t / 2], [w / 2 - t, 0.025, t / 2], {material: mat});
  for (const x of [-0.1, -0.0325, 0.0325, 0.1]) r.box([x, 0, h - t / 2], [x === -0.1 || x === 0.1 ? 0.002 : 0.0075, 0.03, t / 2], {material: mat});
  holes.forEach((x, i) => fx.region(`hole${i}`, "container", r, [x, 0, h / 2], [0.025, 0.025, h / 2 - t], ["shape_sorter", `hole${i}`]));
  fx.region("interior", "container", r, [0, 0, h / 2], [w / 2 - t - 0.005, d / 2 - t - 0.005, h / 2 - t - 0.002], ["shape_sorter"]);
  return fx;
};
