// Shared fixture parts: buttons, knobs, toggles, simple boxes, open bins and wall shelves.
import {Part} from "../lib/part.tsx";
import {Fixture} from "../lib/fixture.ts";
import {Look} from "../look/materials.tsx";
import {Rand} from "../lib/rand.ts";
import type {RoomType} from "../plan/program.ts";

export type Ctx = {rand: Rand; look: Look; room: string; roomType?: RoomType};

/// Material roles resolved for one fixture: body, front, handle, accent.
export function mats(ctx: Ctx, id: string, body: Parameters<Look["role"]>[0] = "cabinet") {
  const commercialKitchen = ctx.roomType === "commercial_kitchen";
  const metal = ctx.look.role("metal");
  const panels = commercialKitchen && body === "cabinet" ? metal : ctx.look.role(body, ctx.room);
  return {
    body: panels,
    front: panels,
    handle: ctx.look.role("hardware", ctx.room),
    metal,
    glass: ctx.look.role("glass"),
    dark: ctx.look.role("appliance_trim"),
    appliance: commercialKitchen ? metal : ctx.look.role("appliance"),
    porcelain: ctx.look.role("porcelain"),
    counter: commercialKitchen ? metal : ctx.look.role("counter", ctx.room),
    rubber: ctx.look.role("rubber"),
    id,
  };
}

/// A spring-return push button on a face whose outward normal is `normal` (local axis).
/// Pressed when its joint exceeds 5 mm. Returns the articulation key.
export function button(fx: Fixture, parent: Part, name: string, pos: number[], normal: number[], material: string,
                       drives: string, radius = 0.012) {
  const axis = normal.map(x => -x) as [number, number, number];
  const b = parent.child(name, pos, {type: "slide", axis, range: [0, 0.008], stiffness: 60, damping: 0.5, frictionloss: 0.02, springref: 0});
  const quat = Math.abs(normal[1]) > 0.5 ? [0.7071, 0.7071, 0, 0] : Math.abs(normal[0]) > 0.5 ? [0.7071, 0, 0.7071, 0] : undefined;
  b.cylinder(normal.map(x => x * 0.006), radius, 0.006, {material, quat, density: 800});
  fx.art(name, "button", b, 0, 0.007, ["button"], b.site(`${fx.id}_${name}_handle`, normal.map(x => x * 0.014)));
  fx.control(name, name, "press", 0.005, drives);
  return name;
}

/// A rotary knob turning about the face normal `normal`. On beyond `threshold` rad.
export function knob(fx: Fixture, parent: Part, name: string, pos: number[], normal: number[], material: string,
                     drives: string, range: [number, number] = [0, 4.7], kind: "toggle" | "dial" = "toggle", radius = 0.02) {
  const b = parent.child(name, pos, {type: "hinge", axis: normal as [number, number, number], range, damping: 0.05, frictionloss: 0.03});
  const quat = Math.abs(normal[1]) > 0.5 ? [0.7071, 0.7071, 0, 0] : Math.abs(normal[0]) > 0.5 ? [0.7071, 0, 0.7071, 0] : undefined;
  b.cylinder(normal.map(x => x * 0.012), radius, 0.012, {material, quat, density: 600});
  // A grip fin across the knob face, so the knob can be turned.
  const fin = Math.abs(normal[2]) > 0.5 ? [radius * 0.9, 0.004, 0.008] : Math.abs(normal[1]) > 0.5 ? [radius * 0.9, 0.008, 0.004] : [0.008, radius * 0.9, 0.004];
  b.box(normal.map(x => x * 0.026), fin, {material, density: 600});
  fx.art(name, kind === "dial" ? "dial" : "knob", b, 0, range[1] > 0 ? Math.min(1.6, range[1]) : Math.max(-1.6, range[0]), ["knob"],
         b.site(`${fx.id}_${name}_handle`, normal.map(x => x * 0.03)));
  fx.control(name, name, kind, 0.4, drives);
  return name;
}

/// A rocker/toggle switch (light switches, kettle base, power strip): a lever that flips
/// between two detents about `axis`. On when its angle exceeds 0.15 rad.
export function toggle(fx: Fixture, parent: Part, name: string, pos: number[], axis: number[], material: string, drives: string,
                       size = [0.012, 0.008, 0.02]) {
  const b = parent.child(name, pos, {type: "hinge", axis: axis as [number, number, number], range: [-0.35, 0.35], damping: 0.02, frictionloss: 0.01});
  b.box([0, 0, 0], size, {material, density: 600});
  fx.art(name, "switch", b, -0.3, 0.3, ["switch"], b.site(`${fx.id}_${name}_handle`, [0, -0.015, 0]));
  fx.control(name, name, "toggle", 0.15, drives);
  return name;
}

/// An open-topped box (bins, baskets, sinks, trays): floor plus four walls, interior as a
/// container region.
export function openBox(fx: Fixture, part: Part, name: string, center: number[], half: number[], wall: number, material: string, tags: string[]) {
  const [cx, cy, cz] = center, [hx, hy, hz] = half;
  part.box([cx, cy, cz - hz + wall / 2], [hx, hy, wall / 2], {material});
  part.box([cx - hx + wall / 2, cy, cz], [wall / 2, hy, hz], {material});
  part.box([cx + hx - wall / 2, cy, cz], [wall / 2, hy, hz], {material});
  part.box([cx, cy - hy + wall / 2, cz], [hx - wall, wall / 2, hz], {material});
  part.box([cx, cy + hy - wall / 2, cz], [hx - wall, wall / 2, hz], {material});
  return fx.region(name, "container", part, [cx, cy, cz + wall / 2], [hx - wall - 0.005, hy - wall - 0.005, hz - wall / 2 - 0.002], tags);
}

/// A solid box fixture with a top surface region.
export function block(fx: Fixture, material: string, top = true, tags = ["top"]) {
  fx.root.box([0, 0, fx.h / 2], [fx.w / 2, fx.d / 2, fx.h / 2], {material});
  if (top) fx.region("top", "surface", fx.root, [0, 0, fx.h + 0.05], [fx.w / 2 - 0.02, fx.d / 2 - 0.02, 0.05], tags);
}

/// Wall-mounted open shelves (spice racks, towel shelves, shower caddies).
export function wallShelves(fx: Fixture, material: string, levels: number, tags: string[], lip = 0.02) {
  const {w, d, h} = fx;
  const t = 0.015;
  fx.root.box([0, d / 2 - t / 2, h / 2], [w / 2, t / 2, h / 2], {material});
  fx.root.box([-w / 2 + t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material});
  fx.root.box([w / 2 - t / 2, 0, h / 2], [t / 2, d / 2, h / 2], {material});
  const lh = h / levels;
  for (let i = 0; i < levels; i++) {
    const z = i * lh;
    fx.root.box([0, 0, z + t / 2], [w / 2 - t, d / 2, t / 2], {material});
    if (lip > 0) fx.root.box([0, -d / 2 + 0.004, z + t + lip / 2], [w / 2 - t, 0.004, lip / 2], {material});
    fx.region(`shelf${i}`, levels === 1 ? "container" : "container", fx.root, [0, -0.005, z + t + (lh - t) / 2 - 0.005],
              [w / 2 - t - 0.01, d / 2 - 0.015, (lh - t) / 2 - 0.012], [...tags, `level${i}`]);
  }
}
