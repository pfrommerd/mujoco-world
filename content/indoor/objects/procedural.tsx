// Procedural object families. Each samples its dimensions, profile and material, and
// builds collision from primitives so concave shapes (bowls, mugs, bins, baskets)
// really contain things. Body origins are at the bounding-box centre.
import {Obj} from "./object.ts";
import {Rand} from "../lib/rand.ts";
import {Look} from "../look/materials.tsx";
import {Part} from "../lib/part.tsx";
import {r4} from "../lib/math.ts";

export type Builder = (o: Obj, r: Rand, look: Look) => void;

const COLORS: [string, number][] = [["red", 0], ["orange", 0.07], ["yellow", 0.15], ["green", 0.33], ["teal", 0.47], ["blue", 0.6], ["purple", 0.76], ["pink", 0.9]];

/// A named saturated colour (for colour-sorting tasks and instructions).
function named(o: Obj, r: Rand, look: Look, family: Parameters<Look["random"]>[0] = "plastic") {
  const [name, h] = r.choice(COLORS);
  o.color = name;
  return look.random(family, r, [h - 0.02, h + 0.02], [0.6, 0.9], [0.55, 0.9]);
}

/// A ring wall of `n` boxes between radii, centred at `c` (cups, bowls, pots, rolls).
export function ring(p: Part, c: number[], rIn: number, rOut: number, halfH: number, material: string, n = 12, density = 800) {
  const rm = (rIn + rOut) / 2, t = (rOut - rIn) / 2;
  const seg = Math.tan(Math.PI / n) * rOut * 1.02;
  for (let i = 0; i < n; i++) {
    const a = (2 * Math.PI * i) / n;
    p.box([c[0] + rm * Math.cos(a), c[1] + rm * Math.sin(a), c[2]], [t, seg, halfH],
          {material, quat: [r4(Math.cos(a / 2)), 0, 0, r4(Math.sin(a / 2))], density});
  }
}

/// A flared ring (bowls): `layers` rings stepping outward with height.
function flared(p: Part, z0: number, z1: number, r0: number, r1: number, t: number, material: string, layers = 3, n = 12, density = 800) {
  const dz = (z1 - z0) / layers;
  for (let i = 0; i < layers; i++) {
    const r = r0 + ((r1 - r0) * (i + 0.5)) / layers;
    ring(p, [0, 0, z0 + dz * (i + 0.5)], r - t, r, dz / 2, material, n, density);
  }
}

const set = (o: Obj, half: number[]) => { o.half = [r4(half[0]), r4(half[1]), r4(half[2])]; };

// ---------------------------------------------------------------- dishes and cookware

export const plate: Builder = (o, r, look) => {
  const rad = r.float(0.1, 0.14), h = 0.022;
  const m = look.random("ceramic", r, [0, 1], [0, 0.4], [0.7, 0.98]);
  o.part.cylinder([0, 0, -h / 2 + 0.004], rad * 0.75, 0.004, {material: m, density: 2000});
  ring(o.part, [0, 0, 0.002], rad * 0.72, rad, h / 2 - 0.002, m, 14, 1500);
  set(o, [rad, rad, h / 2]);
};

export const bowl: Builder = (o, r, look) => {
  // `fitRadius`: small enough to nest in another bowl.
  const fit = o.params.fitRadius as number | undefined;
  const rad = fit ? r4(fit) : r.float(0.06, 0.09), h = fit ? r4(Math.max(0.03, fit * 0.8)) : r.float(0.05, 0.075);
  const m = look.random("ceramic", r, [0, 1], [0, 0.6], [0.4, 0.95]);
  o.part.cylinder([0, 0, -h / 2 + 0.004], rad * 0.6, 0.004, {material: m, density: 1500});
  flared(o.part, -h / 2 + 0.008, h / 2, rad * 0.65, rad, 0.006, m, 3, 12, 1200);
  set(o, [rad, rad, h / 2]);
  o.region("interior", "container", [0, 0, 0.004], [rad * 0.55, rad * 0.55, h / 2 - 0.004], ["bowl", "container"]);
};

export const cup: Builder = (o, r, look) => {
  // `fitRadius`: small enough to nest in another cup.
  const fit = o.params.fitRadius as number | undefined;
  const rad = fit ? r4(Math.max(0.018, fit)) : r.float(0.032, 0.042), h = fit ? r.float(0.06, 0.08) : r.float(0.08, 0.11);
  const m = o.category === "glass" ? look.color("glass", [0.85, 0.92, 0.95, 0.45], "drinking_glass") : look.random("plastic", r, [0, 1], [0.2, 0.8], [0.4, 0.95]);
  o.part.cylinder([0, 0, -h / 2 + 0.004], rad, 0.004, {material: m, density: 1200});
  ring(o.part, [0, 0, 0.004], rad - 0.004, rad, h / 2 - 0.004, m, 10, 1000);
  set(o, [rad, rad, h / 2]);
  o.region("interior", "container", [0, 0, 0.006], [rad * 0.65, rad * 0.65, h / 2 - 0.006], ["cup", "container"]);
};

export const mug: Builder = (o, r, look) => {
  const rad = r.float(0.038, 0.045), h = r.float(0.085, 0.1);
  const m = named(o, r, look, "ceramic");
  o.part.cylinder([0, 0, -h / 2 + 0.005], rad, 0.005, {material: m, density: 1500});
  ring(o.part, [0, 0, 0.005], rad - 0.005, rad, h / 2 - 0.005, m, 10, 1500);
  o.part.box([rad + 0.016, 0, h * 0.28], [0.012, 0.005, 0.004], {material: m, density: 1500});
  o.part.box([rad + 0.016, 0, -h * 0.22], [0.012, 0.005, 0.004], {material: m, density: 1500});
  o.part.box([rad + 0.026, 0, 0.0], [0.004, 0.005, h * 0.26], {material: m, density: 1500});
  set(o, [rad + 0.03, rad, h / 2]);
  o.offset = [0.015, 0, 0];
  o.region("interior", "container", [0, 0, 0.006], [rad * 0.65, rad * 0.65, h / 2 - 0.006], ["mug", "container"]);
};

export const pot: Builder = (o, r, look) => {
  const rad = r.float(0.09, 0.12), h = r.float(0.1, 0.14);
  const m = look.role("metal");
  o.part.cylinder([0, 0, -h / 2 + 0.004], rad, 0.004, {material: m, density: 3000});
  ring(o.part, [0, 0, 0.004], rad - 0.004, rad, h / 2 - 0.004, m, 16, 3000);
  for (const s of [-1, 1]) o.part.box([s * (rad + 0.025), 0, h / 2 - 0.02], [0.025, 0.012, 0.006], {material: look.role("appliance_trim"), density: 1000});
  set(o, [rad + 0.05, rad, h / 2]);
  o.region("interior", "container", [0, 0, 0.006], [rad * 0.65, rad * 0.65, h / 2 - 0.006], ["pot", "container"]);
};

export const pan: Builder = (o, r, look) => {
  const rad = r.float(0.1, 0.13), h = 0.045, hl = r.float(0.16, 0.2);
  const m = look.role("appliance_trim");
  o.part.cylinder([0, 0, -h / 2 + 0.004], rad, 0.004, {material: m, density: 3000});
  ring(o.part, [0, 0, 0.003], rad - 0.004, rad, h / 2 - 0.004, m, 16, 2500);
  o.part.box([rad + hl / 2, 0, h / 2 - 0.006], [hl / 2, 0.012, 0.008], {material: m, density: 1000});
  set(o, [rad + hl / 2, rad, h / 2]);
  o.offset = [hl / 2, 0, 0];
  o.region("interior", "container", [0, 0, 0.004], [rad * 0.65, rad * 0.65, h / 2 - 0.002], ["pan", "container"]);
};

export const lid: Builder = (o, r, look) => {
  // Sized to cover its pot when the task says which (`fitRadius`).
  const fit = o.params.fitRadius as number | undefined;
  const rad = fit ? r4(fit) : r.float(0.09, 0.125);
  const m = r.bool() ? look.role("metal") : look.color("glass", [0.85, 0.9, 0.92, 0.5], "lid_glass");
  o.part.cylinder([0, 0, -0.008], rad, 0.004, {material: m, density: 2000});
  o.part.cylinder([0, 0, 0.004], 0.015, 0.008, {material: look.role("appliance_trim"), density: 800});
  set(o, [rad, rad, 0.012]);
};

export const tray: Builder = (o, r, look) => {
  const w = r.float(0.3, 0.45), d = r.float(0.22, 0.32), h = 0.03;
  const m = r.bool() ? look.role("furniture") : look.random("plastic", r);
  o.part.box([0, 0, -h / 2 + 0.003], [w / 2, d / 2, 0.003], {material: m, density: 700});
  for (const s of [-1, 1]) {
    o.part.box([s * (w / 2 - 0.004), 0, 0.002], [0.004, d / 2, h / 2 - 0.002], {material: m, density: 700});
    o.part.box([0, s * (d / 2 - 0.004), 0.002], [w / 2, 0.004, h / 2 - 0.002], {material: m, density: 700});
  }
  set(o, [w / 2, d / 2, h / 2]);
  o.region("interior", "container", [0, 0, 0.03], [w / 2 - 0.02, d / 2 - 0.02, 0.04], ["tray", "container"]);
};

export const utensil: Builder = (o, r, look) => {
  const len = o.category === "knife" ? r.float(0.19, 0.23) : o.category === "spatula" || o.category === "ladle" ? r.float(0.26, 0.32) : r.float(0.16, 0.19);
  const m = o.category === "spatula" || o.category === "ladle" ? look.random("plastic", r, [0, 1], [0, 0.5], [0.1, 0.7]) : look.role("metal");
  const head = o.category === "fork" ? [0.012, 0.022, 0.003] : o.category === "spoon" ? [0.02, 0.022, 0.005] : o.category === "knife" ? [0.04, 0.009, 0.002] :
    o.category === "spatula" ? [0.04, 0.035, 0.003] : [0.035, 0.035, 0.02];
  o.part.box([-head[0] / 2, 0, 0], [(len - head[0] * 2) / 2, 0.006, 0.003], {material: m, density: 4000});
  o.part.box([len / 2 - head[0], 0, 0], head, {material: m, density: 3000});
  set(o, [len / 2, Math.max(head[1], 0.006), Math.max(head[2], 0.004)]);
};

export const cuttingBoard: Builder = (o, r, look) => {
  const w = r.float(0.3, 0.4), d = r.float(0.2, 0.26);
  o.part.box([0, 0, 0], [w / 2, d / 2, 0.009], {material: look.role("furniture"), density: 700});
  set(o, [w / 2, d / 2, 0.009]);
};

// ---------------------------------------------------------------- food and containers

export const fruit: Builder = (o, r, look) => {
  const spec: Record<string, [number, number, number, number[]]> = {
    // radius, hue, sat-ish, elongation [x, y, z scale]
    apple: [0.037, 0.0, 0.8, [1, 1, 0.92]], orange: [0.038, 0.07, 0.85, [1, 1, 1]], lemon: [0.032, 0.15, 0.8, [1.25, 1, 1]],
    lime: [0.028, 0.3, 0.75, [1.15, 1, 1]], peach: [0.035, 0.05, 0.6, [1, 1, 1]], tomato: [0.033, 0.0, 0.85, [1, 1, 0.85]],
    potato: [0.04, 0.08, 0.45, [1.4, 1, 0.85]], onion: [0.036, 0.08, 0.35, [1, 1, 1]], avocado: [0.035, 0.28, 0.6, [1.35, 1, 1]],
    egg: [0.024, 0.1, 0.15, [1.3, 1, 1]], pear: [0.034, 0.2, 0.6, [1, 1, 1.25]], kiwi: [0.026, 0.1, 0.6, [1.3, 1, 1]],
  };
  const [rad, hue, sat, el] = spec[o.category] ?? spec.apple;
  const k = r.float(0.9, 1.1);
  const m = look.random("plastic", r, [hue - 0.02, hue + 0.02], [sat - 0.1, sat], [0.5, 0.85]);
  const half = el.map(e => rad * k * e);
  o.part.ellipsoid([0, 0, 0], half, {material: m, density: 900});
  set(o, half);
};

export const elongated: Builder = (o, r, look) => {
  const spec: Record<string, [number, number, number]> = {banana: [0.09, 0.018, 0.14], carrot: [0.08, 0.014, 0.07], cucumber: [0.1, 0.02, 0.32], corn: [0.09, 0.024, 0.15], eggplant: [0.08, 0.035, 0.78], bread: [0.13, 0.05, 0.08], baguette: [0.2, 0.03, 0.09]};
  const [len, rad, hue] = spec[o.category] ?? spec.carrot;
  const m = look.random("plastic", r, [hue - 0.02, hue + 0.02], [0.5, 0.85], [0.45, 0.9]);
  if (o.category === "bread") {
    o.part.box([0, 0, 0], [len / 2, rad, rad * 0.9], {material: m, density: 300});
    set(o, [len / 2, rad, rad * 0.9]);
  } else {
    o.part.capsule([0, 0, 0], rad, len / 2 - rad, {material: m, quat: [0.7071, 0, 0.7071, 0], density: 900});
    set(o, [len / 2, rad, rad]);
  }
};

export const bottle: Builder = (o, r, look) => {
  const rad = r.float(0.028, 0.038), h = r.float(0.18, 0.26);
  const m = o.category === "wine" ? look.color("glass", [0.15, 0.3, 0.15, 0.9], "wine_glass") : look.random("plastic", r, [0, 1], [0.3, 0.9], [0.3, 0.9]);
  o.part.cylinder([0, 0, -h / 2 + h * 0.33], rad, h * 0.33, {material: m, density: 700});
  o.part.cylinder([0, 0, h * 0.16], rad * 0.45, h * 0.17, {material: m, density: 700});
  o.part.cylinder([0, 0, h / 2 - 0.01], rad * 0.5, 0.01, {material: look.random("plastic", r), density: 700});
  set(o, [rad, rad, h / 2]);
};

export const can: Builder = (o, r, look) => {
  const rad = r.float(0.032, 0.04), h = r.float(0.1, 0.13);
  const m = named(o, r, look, "metal");
  o.part.cylinder([0, 0, 0], rad, h / 2, {material: m, density: 800});
  set(o, [rad, rad, h / 2]);
};

export const jar: Builder = (o, r, look) => {
  const rad = r.float(0.025, 0.045), h = r.float(0.07, 0.13);
  const m = look.color("glass", [0.85, 0.9, 0.85, 0.7], "jar_glass");
  o.part.cylinder([0, 0, -0.008], rad, h / 2 - 0.008, {material: m, density: 900});
  o.part.cylinder([0, 0, h / 2 - 0.008], rad * 1.02, 0.008, {material: named(o, r, look, "metal"), density: 900});
  set(o, [rad * 1.02, rad * 1.02, h / 2]);
};

export const box: Builder = (o, r, look) => {
  const dims: Record<string, number[][]> = {
    cereal: [[0.09, 0.14], [0.03, 0.04], [0.13, 0.16]], cracker_box: [[0.07, 0.1], [0.025, 0.035], [0.1, 0.13]],
    tea_box: [[0.06, 0.08], [0.035, 0.045], [0.04, 0.05]], package: [[0.12, 0.2], [0.1, 0.15], [0.06, 0.12]],
    tissue_box: [[0.11, 0.12], [0.055, 0.06], [0.05, 0.065]], game_box: [[0.13, 0.2], [0.1, 0.14], [0.03, 0.05]],
    shoe_box: [[0.16, 0.18], [0.09, 0.1], [0.06, 0.07]], bulb_box: [[0.03, 0.04], [0.03, 0.04], [0.06, 0.07]],
    butter: [[0.06, 0.07], [0.03, 0.035], [0.02, 0.025]], ream: [[0.14, 0.15], [0.105, 0.11], [0.025, 0.03]],
    supply_box: [[0.08, 0.12], [0.06, 0.09], [0.05, 0.08]],
  };
  const d = dims[o.category] ?? dims.package;
  const half = d.map(([a, b]) => r.float(a, b) / (o.category === "package" || o.category === "game_box" || o.category === "shoe_box" ? 1 : 2));
  const m = o.category === "package" || o.category === "shoe_box" ? look.color("paper", [0.62, 0.48, 0.32, 1], "cardboard") : o.category === "ream" ? look.color("paper", [0.97, 0.97, 0.97, 1], "paper") : named(o, r, look, "paper");
  o.part.box([0, 0, 0], half, {material: m, density: o.category === "ream" ? 800 : 250});
  set(o, half);
};

export const book: Builder = (o, r, look) => {
  const flat = o.category === "magazine" || o.category === "folder" || o.category === "envelope" || o.category === "paper_stack" || o.category === "printout";
  const dims: Record<string, number[]> = {
    book: [r.float(0.07, 0.1), r.float(0.012, 0.025), r.float(0.1, 0.14)], binder: [r.float(0.13, 0.15), r.float(0.025, 0.04), r.float(0.15, 0.16)],
    magazine: [r.float(0.1, 0.11), r.float(0.14, 0.15), 0.003], folder: [r.float(0.115, 0.12), r.float(0.15, 0.16), 0.004],
    envelope: [r.float(0.1, 0.12), r.float(0.05, 0.06), 0.002], paper_stack: [0.105, 0.148, r.float(0.004, 0.01)], printout: [0.105, 0.148, 0.002],
    notebook: [0.075, 0.105, 0.006],
  };
  const half = dims[o.category] ?? dims.book;
  const m = o.category === "paper_stack" || o.category === "printout" || o.category === "envelope" ? look.color("paper", [0.96, 0.95, 0.92, 1], "paper") : named(o, r, look, "paper");
  o.part.box([0, 0, 0], half, {material: m, density: flat ? 900 : 600});
  set(o, half);
  void flat;
};

export const container: Builder = (o, r, look) => {
  // Open containers: baskets, bins, pen cups, utensil crocks, laundry baskets.
  const dims: Record<string, number[]> = {
    basket: [r.float(0.12, 0.18), r.float(0.09, 0.13), r.float(0.05, 0.08)], pen_cup: [0.04, 0.04, r.float(0.05, 0.06)],
    utensil_crock: [0.06, 0.06, r.float(0.08, 0.1)], laundry_basket: [r.float(0.25, 0.3), r.float(0.18, 0.22), r.float(0.13, 0.16)],
    storage_bin: [r.float(0.15, 0.2), r.float(0.12, 0.15), r.float(0.07, 0.1)], key_bowl: [0.08, 0.08, 0.025], fruit_bowl: [0.12, 0.12, 0.045],
    under_bed_bin: [r.float(0.3, 0.35), r.float(0.2, 0.25), 0.07], dustpan: [0.12, 0.1, 0.025], coaster: [0.045, 0.045, 0.004],
    toothbrush_cup: [0.035, 0.035, 0.05], soap_dish: [0.06, 0.045, 0.022], napkin_holder: [0.08, 0.03, 0.05],
  };
  const [hx, hy, hz] = dims[o.category] ?? dims.basket;
  const m = o.category === "basket" || o.category === "laundry_basket" ? look.random("fabric", r, [0.06, 0.12], [0.3, 0.6], [0.4, 0.75]) : o.color ? look.random("plastic", r) : named(o, r, look);
  const t = Math.max(0.004, Math.min(0.01, hx * 0.05));
  const p = o.part;
  if (o.category === "coaster") {
    p.cylinder([0, 0, 0], hx, hz, {material: m, density: 800});
    set(o, [hx, hy, hz]);
    o.region("top", "surface", [0, 0, hz + 0.03], [hx - 0.01, hy - 0.01, 0.03], ["coaster"]);
    return;
  }
  p.box([0, 0, -hz + t / 2], [hx, hy, t / 2], {material: m, density: 600});
  const wall = o.category === "dustpan" ? [hx, 1] : null;
  p.box([-hx + t / 2, 0, 0], [t / 2, hy, hz], {material: m, density: 600});
  p.box([hx - t / 2, 0, 0], [t / 2, hy, hz], {material: m, density: 600});
  p.box([0, hy - t / 2, 0], [hx - t, t / 2, hz], {material: m, density: 600});
  if (!wall && o.category !== "napkin_holder") p.box([0, -hy + t / 2, 0], [hx - t, t / 2, hz], {material: m, density: 600});
  if (o.category === "dustpan") p.box([0, hy + 0.06, -hz + 0.01], [0.012, 0.06, 0.01], {material: m, density: 600});
  if (o.category === "basket" || o.category === "laundry_basket") p.bar([-hx * 0.9, 0, hz], [hx * 0.9, 0, hz], 0.005, {material: m, density: 300});
  set(o, [hx, hy + (o.category === "dustpan" ? 0.06 : 0), hz]);
  o.region("interior", "container", [0, 0, t / 2 + 0.002], [hx - t - 0.006, hy - t - 0.006, hz - t / 2 - 0.002], [o.category, "container"]);
};

export const lidded: Builder = (o, r, look) => {
  // Containers with a hinged lid: lunchbox, jewellery box, glasses case, food container,
  // suitcase, toolbox. The lid is an internal articulation.
  const dims: Record<string, number[]> = {
    lunchbox: [r.float(0.1, 0.12), r.float(0.07, 0.08), r.float(0.035, 0.045)], jewelry_box: [r.float(0.07, 0.09), r.float(0.05, 0.06), 0.035],
    glasses_case: [0.08, 0.03, 0.022], food_container: [r.float(0.08, 0.1), r.float(0.06, 0.08), r.float(0.03, 0.045)],
    suitcase: [r.float(0.3, 0.35), r.float(0.2, 0.24), r.float(0.1, 0.12)], storage_box: [0.15, 0.1, 0.07],
  };
  const [hx, hy, hz] = dims[o.category] ?? dims.lunchbox;
  const m = named(o, r, look, o.category === "suitcase" ? "fabric" : "plastic");
  const t = o.category === "suitcase" ? 0.01 : 0.004;
  const p = o.part;
  const lh = hz * (o.category === "suitcase" ? 0.5 : 0.3);
  const bz = -hz + (2 * hz - lh) / 2;
  const bh = (2 * hz - lh) / 2;
  p.box([0, 0, bz - bh + t / 2], [hx, hy, t / 2], {material: m, density: 500});
  p.box([-hx + t / 2, 0, bz], [t / 2, hy, bh], {material: m, density: 500});
  p.box([hx - t / 2, 0, bz], [t / 2, hy, bh], {material: m, density: 500});
  p.box([0, hy - t / 2, bz], [hx - t, t / 2, bh], {material: m, density: 500});
  p.box([0, -hy + t / 2, bz], [hx - t, t / 2, bh], {material: m, density: 500});
  const top = bz + bh;
  const l = p.child("lid", [0, hy, top], {type: "hinge", axis: [1, 0, 0], range: [-2.2, 0], damping: 0.05, frictionloss: 0.01, armature: 0.0005});
  l.box([0, -hy, lh - t / 2], [hx, hy, t / 2], {material: m, density: 500});
  l.box([0, -2 * hy + t / 2, lh / 2], [hx, t / 2, lh / 2], {material: m, density: 500});
  l.box([-hx + t / 2, -hy, lh / 2], [t / 2, hy, lh / 2], {material: m, density: 500});
  l.box([hx - t / 2, -hy, lh / 2], [t / 2, hy, lh / 2], {material: m, density: 500});
  const handle = l.site(`${o.id}_lid_handle`, [0, -2 * hy - 0.01, lh / 2]);
  l.box([0, -2 * hy - 0.006, lh * 0.4], [Math.min(0.02, hx / 3), 0.006, 0.003], {material: m, density: 500});
  if (o.category === "suitcase") p.bar([-0.06, -hy - 0.02, bz], [0.06, -hy - 0.02, bz], 0.008, {material: look.role("rubber"), density: 500});
  o.art("lid", "lid", l, 0, -1.6, [o.category], handle);
  set(o, [hx, hy + (o.category === "suitcase" ? 0.03 : 0.006), hz]);
  o.region("interior", "container", [0, 0, bz + t / 2], [hx - t - 0.006, hy - t - 0.006, bh - t / 2 - 0.002], [o.category, "container"]);
};

export const laptop: Builder = (o, r, look) => {
  const w = r.float(0.3, 0.36), d = r.float(0.21, 0.24), t = 0.009;
  const m = r.bool() ? look.color("metal", [0.75, 0.76, 0.78, 1], "aluminium") : look.color("plastic", [0.15, 0.15, 0.17, 1], "laptop");
  o.part.box([0, 0, -t], [w / 2, d / 2, t], {material: m, density: 1200});
  // Opening lifts the lid about its back edge (negative angles); closed, it rests on the base.
  const lidp = o.part.child("lid", [0, d / 2, 0], {type: "hinge", axis: [1, 0, 0], range: [-2.2, 0], damping: 0.1, frictionloss: 0.08, armature: 0.0005});
  lidp.box([0, -d / 2, 0.004], [w / 2, d / 2, 0.004], {material: m, density: 1200});
  o.art("lid", "lid", lidp, 0, -1.75, ["laptop"], lidp.site(`${o.id}_lid_handle`, [0, -d + 0.01, 0.01]));
  set(o, [w / 2, d / 2, t + 0.004]);
  o.offset = [0, 0, -t / 2 + 0.002];
};

export const flapBox: Builder = (o, r, look) => {
  // A cardboard box with two top flaps.
  const hx = r.float(0.12, 0.16), hy = r.float(0.1, 0.12), hz = r.float(0.08, 0.1), t = 0.004;
  const m = look.color("paper", [0.62, 0.48, 0.32, 1], "cardboard");
  const p = o.part;
  p.box([0, 0, -hz + t / 2], [hx, hy, t / 2], {material: m, density: 300});
  for (const s of [-1, 1]) {
    p.box([s * (hx - t / 2), 0, 0], [t / 2, hy, hz], {material: m, density: 300});
    p.box([0, s * (hy - t / 2), 0], [hx - t, t / 2, hz], {material: m, density: 300});
  }
  for (const [name, s] of [["flap_l", -1], ["flap_r", 1]] as const) {
    // Opening lifts the flap up and out over its rim; closed, it lies flat and gravity
    // holds it against the joint limit (a flap cannot fold down into the box).
    const f = p.child(name, [s * hx, 0, hz], {type: "hinge", axis: [0, 1, 0], range: s < 0 ? [-3.0, 0.02] : [-0.02, 3.0], damping: 0.01, frictionloss: 0.005, armature: 0.0002});
    f.box([-s * hx / 2, 0, t / 2], [hx / 2 - 0.002, hy - 0.002, t / 2], {material: m, density: 300});
    o.art(name, "flap", f, 0, s < 0 ? -2.6 : 2.6, ["box"], f.site(`${o.id}_${name}_handle`, [-s * hx * 0.8, 0, t]));
  }
  set(o, [hx, hy, hz]);
  o.region("interior", "container", [0, 0, t / 2], [hx - 0.012, hy - 0.012, hz - t / 2 - 0.002], ["box", "container"]);
};

// ---------------------------------------------------------------- small household items

export const small: Builder = (o, r, look) => {
  const spec: Record<string, {half: number[]; shape?: string; family?: Parameters<Look["random"]>[0]; hue?: number[]; density?: number}> = {
    sponge: {half: [0.045, 0.03, 0.015], family: "rubber", hue: [0.1, 0.35], density: 100},
    soap_bar: {half: [0.035, 0.022, 0.012], family: "plastic", density: 900}, block: {half: [0.025, 0.025, 0.025], density: 500},
    remote: {half: [0.08, 0.022, 0.01], family: "plastic", hue: [0, 0.01], density: 800}, phone: {half: [0.075, 0.036, 0.004], density: 1500},
    stapler: {half: [0.075, 0.02, 0.025], density: 1500}, tape_dispenser: {half: [0.06, 0.025, 0.035], density: 1500},
    keys: {half: [0.04, 0.015, 0.006], family: "metal", density: 2500}, glasses: {half: [0.07, 0.025, 0.012], density: 600},
    detergent_pod: {half: [0.02, 0.018, 0.012], shape: "ellipsoid", density: 900}, coffee_pod: {half: [0.02, 0.02, 0.016], shape: "cylinder", density: 600},
    pill_bottle: {half: [0.02, 0.02, 0.04], shape: "cylinder", density: 600}, toothbrush: {half: [0.095, 0.008, 0.008], density: 800},
    toothpaste: {half: [0.09, 0.022, 0.014], density: 900}, pen: {half: [0.07, 0.005, 0.005], shape: "capsule", density: 1000},
    marker: {half: [0.065, 0.009, 0.009], shape: "capsule", density: 800}, pencil: {half: [0.085, 0.004, 0.004], shape: "capsule", density: 800},
    eraser: {half: [0.06, 0.025, 0.018], density: 400}, mouse: {half: [0.055, 0.032, 0.018], shape: "ellipsoid", density: 600},
    keyboard: {half: [0.21, 0.065, 0.012], density: 700}, game_controller: {half: [0.075, 0.05, 0.025], density: 600},
    game_case: {half: [0.068, 0.006, 0.085], density: 700}, jewelry: {half: [0.012, 0.012, 0.008], family: "metal", hue: [0.1, 0.14], density: 3000},
    paper_ball: {half: [0.03, 0.03, 0.03], shape: "sphere", family: "paper", density: 100}, trash_item: {half: [0.04, 0.03, 0.02], family: "paper", density: 200},
    oven_mitt: {half: [0.12, 0.07, 0.015], family: "fabric", density: 200}, napkin: {half: [0.08, 0.08, 0.006], family: "fabric", density: 300},
    placemat: {half: [0.2, 0.14, 0.002], family: "fabric", density: 400}, scraps: {half: [0.02, 0.02, 0.01], family: "plastic", hue: [0.25, 0.35], density: 600},
    toast: {half: [0.008, 0.05, 0.05], family: "paper", hue: [0.07, 0.1], density: 300}, clothes: {half: [0.13, 0.11, 0.025], family: "fabric", density: 250},
    folded_towel: {half: [0.15, 0.1, 0.03], family: "fabric", density: 200}, sock_pair: {half: [0.06, 0.03, 0.02], family: "fabric", density: 200},
    cushion: {half: [0.2, 0.2, 0.06], family: "fabric", density: 60}, pillow: {half: [0.3, 0.18, 0.06], family: "fabric", density: 60},
    shoe: {half: [0.13, 0.045, 0.045], density: 400}, picture_frame: {half: [0.08, 0.012, 0.1], density: 600},
    candle: {half: [0.03, 0.03, 0.05], shape: "cylinder", density: 900}, vase: {half: [0.05, 0.05, 0.1], shape: "cylinder", family: "ceramic", density: 700},
    iron: {half: [0.12, 0.05, 0.06], density: 900}, spray_bottle: {half: [0.04, 0.03, 0.1], density: 600}, detergent_bottle: {half: [0.07, 0.05, 0.12], density: 500},
    shampoo: {half: [0.03, 0.03, 0.09], shape: "cylinder", density: 700}, toilet_roll_spare: {half: [0.05, 0.05, 0.05], shape: "cylinder", family: "paper", density: 200},
    rubber_duck: {half: [0.04, 0.035, 0.04], shape: "ellipsoid", family: "plastic", hue: [0.14, 0.16], density: 200},
    ball: {half: [0.04, 0.04, 0.04], shape: "sphere", density: 200}, stuffed_toy: {half: [0.06, 0.05, 0.08], shape: "ellipsoid", family: "fabric", density: 100},
    shape_block: {half: [0.02, 0.02, 0.02], density: 500}, chalk: {half: [0.03, 0.006, 0.006], shape: "capsule", density: 900},
    wallet: {half: [0.055, 0.045, 0.01], family: "fabric", density: 700}, mail: {half: [0.11, 0.055, 0.002], family: "paper", density: 700},
    granule: {half: [0.009, 0.009, 0.007], density: 800}, robot_vacuum: {half: [0.17, 0.17, 0.045], shape: "cylinder", density: 300},
    plug: {half: [0.025, 0.025, 0.006], shape: "cylinder", family: "rubber", density: 1200},
  };
  const s = spec[o.category] ?? spec.block;
  const k = r.float(0.92, 1.08);
  const half = s.half.map(x => x * k);
  const m = s.family === "metal" || s.family === "ceramic" || s.family === "paper" || s.family === "fabric" || s.family === "rubber"
    ? look.random(s.family, r, (s.hue ?? [0, 1]) as [number, number])
    : o.tags.includes("color") || ["block", "ball", "marker", "shape_block", "game_case"].includes(o.category) ? named(o, r, look) : look.random("plastic", r, (s.hue ?? [0, 1]) as [number, number]);
  const density = s.density ?? 600;
  switch (s.shape) {
    case "ellipsoid": o.part.ellipsoid([0, 0, 0], half, {material: m, density}); break;
    case "sphere": o.part.sphere([0, 0, 0], half[0], {material: m, density}); break;
    case "cylinder": o.part.cylinder([0, 0, 0], half[0], half[2], {material: m, density}); break;
    case "capsule": o.part.capsule([0, 0, 0], half[1], half[0] - half[1], {material: m, quat: [0.7071, 0, 0.7071, 0], density}); break;
    default: o.part.box([0, 0, 0], half, {material: m, density});
  }
  if (o.category === "spray_bottle") o.part.box([0.03, 0, half[2] - 0.01], [0.02, 0.012, 0.012], {material: m, density});
  if (o.category === "robot_vacuum") o.heavy = true;
  set(o, half);
};

export const roll: Builder = (o, r, look) => {
  // Rolls with a core hole: toilet paper and paper towel rolls slide over holder rods.
  const towel = o.category === "paper_towel_roll";
  const rOut = towel ? 0.055 : 0.05, rIn = 0.022, h = towel ? 0.11 : 0.05;
  const m = look.color("paper", [0.97, 0.97, 0.95, 1], "tissue");
  // Lay toilet rolls on their side so their hole runs along x (wall holders are horizontal).
  ring(o.part, [0, 0, 0], rIn, rOut, h, m, 10, 150);
  set(o, [rOut, rOut, h]);
};

export const hanger: Builder = (o, r, look) => {
  const w = r.float(0.18, 0.21);
  const m = r.bool() ? look.role("furniture") : look.random("plastic", r);
  // Built lying flat (a hanger cannot stand on its triangle): the frame in the xy plane.
  const z = -0.001;
  o.part.bar([-w, -0.06, z], [w, -0.06, z], 0.004, {material: m, density: 700});
  o.part.bar([-w, -0.06, z], [0, 0, z], 0.005, {material: m, density: 700});
  o.part.bar([w, -0.06, z], [0, 0, z], 0.005, {material: m, density: 700});
  // Hook: out from the apex, then curling back.
  o.part.bar([0, 0, z], [0, 0.04, z], 0.003, {material: look.role("metal"), density: 3000});
  o.part.bar([0, 0.04, z], [-0.03, 0.04, z], 0.003, {material: look.role("metal"), density: 3000});
  o.part.bar([-0.03, 0.04, z], [-0.03, 0.025, z], 0.003, {material: look.role("metal"), density: 3000});
  set(o, [w + 0.005, 0.055, 0.006]);
  o.offset = [0, -0.01, 0];
  o.offset = [0, -0.0, -0.01];
};

export const kettle: Builder = (o, r, look) => {
  const rad = r.float(0.07, 0.085), h = r.float(0.16, 0.2);
  const m = r.bool() ? look.role("metal") : look.random("plastic", r);
  o.part.cylinder([0, 0, 0], rad, h / 2, {material: m, density: 300});
  o.part.box([-rad - 0.025, 0, 0.02], [0.012, 0.012, h * 0.35], {material: look.role("appliance_trim"), density: 600});
  o.part.box([-rad - 0.012, 0, h / 2 - 0.02], [0.02, 0.012, 0.01], {material: look.role("appliance_trim"), density: 600});
  o.part.bar([rad - 0.01, 0, 0], [rad + 0.04, 0, h * 0.3], 0.01, {material: m, density: 300});
  set(o, [rad + 0.04, rad, h / 2]);
};

export const blenderJar: Builder = (o, r, look) => {
  const rad = 0.06, h = 0.2;
  const m = look.color("glass", [0.85, 0.92, 0.95, 0.5], "jar_glass");
  o.part.cylinder([0, 0, -h / 2 + 0.015], 0.045, 0.015, {material: look.role("appliance_trim"), density: 1200});
  ring(o.part, [0, 0, 0.015], rad - 0.005, rad, h / 2 - 0.015, m, 10, 900);
  o.part.box([rad + 0.02, 0, 0.02], [0.01, 0.012, 0.06], {material: look.role("appliance_trim"), density: 900});
  set(o, [rad + 0.03, rad, h / 2]);
  o.offset = [0.015, 0, 0];
  o.region("interior", "container", [0, 0, 0.02], [rad * 0.65, rad * 0.65, h / 2 - 0.02], ["blender_jar", "container"]);
};

export const pitcher: Builder = (o, r, look) => {
  const rad = r.float(0.05, 0.06), h = r.float(0.18, 0.22);
  const m = look.color("glass", [0.85, 0.92, 0.95, 0.5], "pitcher_glass");
  o.part.cylinder([0, 0, -h / 2 + 0.005], rad, 0.005, {material: m, density: 1500});
  ring(o.part, [0, 0, 0.005], rad - 0.005, rad, h / 2 - 0.005, m, 12, 1200);
  o.part.box([rad + 0.022, 0, 0.0], [0.006, 0.008, h * 0.3], {material: m, density: 1200});
  set(o, [rad + 0.03, rad, h / 2]);
  o.offset = [0.015, 0, 0];
  o.region("interior", "container", [0, 0, 0.006], [rad * 0.65, rad * 0.65, h / 2 - 0.006], ["pitcher", "container"]);
};

export const plant: Builder = (o, r, look) => {
  const rad = r.float(0.05, 0.07), h = r.float(0.08, 0.11);
  o.part.cylinder([0, 0, -0.04], rad, h / 2, {material: look.random("ceramic", r, [0.05, 0.1], [0.3, 0.6], [0.4, 0.7]), density: 1200});
  o.part.sphere([0, 0, h / 2 + 0.02], rad * 1.2, {material: look.random("plastic", r, [0.28, 0.36], [0.5, 0.8], [0.25, 0.5]), collide: false, group: 1});
  set(o, [rad, rad, h / 2 + 0.04]);
  o.offset = [0, 0, 0];
};

export const wateringCan: Builder = (o, r, look) => {
  const m = look.random("plastic", r);
  o.part.cylinder([0, 0, 0], 0.06, 0.07, {material: m, density: 300});
  o.part.bar([0.05, 0, -0.02], [0.17, 0, 0.07], 0.008, {material: m, density: 300});
  o.part.box([-0.07, 0, 0.03], [0.008, 0.01, 0.05], {material: m, density: 300});
  set(o, [0.12, 0.06, 0.08]);
  o.offset = [0.05, 0, 0];
};

// Long objects are built lying along x, the way they rest on a surface.
export const umbrella: Builder = (o, r, look) => {
  const m = named(o, r, look, "fabric");
  o.part.capsule([0, 0, 0], 0.025, 0.36, {material: m, density: 150, quat: [0.7071, 0, 0.7071, 0]});
  o.part.bar([-0.38, 0, 0], [-0.43, 0, 0], 0.008, {material: look.role("furniture"), density: 700});
  o.part.bar([-0.43, 0, 0], [-0.45, 0, 0.02], 0.008, {material: look.role("furniture"), density: 700});
  set(o, [0.45, 0.03, 0.03]);
};

export const bag: Builder = (o, r, look) => {
  const m = named(o, r, look, "fabric");
  o.part.box([0, 0, -0.04], [0.15, 0.06, 0.1], {material: m, density: 150});
  o.part.bar([-0.08, 0, 0.06], [0, 0, 0.14], 0.005, {material: m, density: 300});
  o.part.bar([0.08, 0, 0.06], [0, 0, 0.14], 0.005, {material: m, density: 300});
  set(o, [0.15, 0.06, 0.15]);
  o.offset = [0, 0, 0.01];
};

export const broom: Builder = (o, r, look) => {
  // Built lying down: the handle's underside level with the head's, so it rests flat.
  o.part.capsule([0.15, 0, -0.018], 0.012, 0.55, {material: look.role("furniture"), density: 500, quat: [0.7071, 0, 0.7071, 0]});
  o.part.box([-0.43, 0, 0], [0.04, 0.15, 0.03], {material: look.random("plastic", r), density: 300});
  o.part.bar([0.72, 0, -0.018], [0.72, 0, 0.012], 0.006, {material: look.role("metal"), density: 2000});
  set(o, [0.73, 0.15, 0.03]);
};

export const chair: Builder = (o, r, look) => {
  // Movable seats: dining chairs, office chairs, bar stools, side tables.
  const m = look.role("furniture");
  const p = o.part;
  o.heavy = true;
  if (o.category === "side_table") {
    const s = r.float(0.18, 0.24), h = r.float(0.24, 0.28);
    p.box([0, 0, h - 0.015], [s, s, 0.015], {material: m, density: 600});
    for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) p.box([sx * (s - 0.02), sy * (s - 0.02), -0.015], [0.015, 0.015, h - 0.015], {material: m, density: 600});
    set(o, [s, s, h]);
    o.region("top", "surface", [0, 0, h + 0.05], [s - 0.03, s - 0.03, 0.05], ["side_table", "top"]);
    return;
  }
  if (o.category === "bar_stool") {
    p.cylinder([0, 0, 0.32], 0.17, 0.02, {material: look.role("upholstery"), density: 400});
    p.cylinder([0, 0, 0], 0.025, 0.32, {material: look.role("metal"), density: 1200});
    p.cylinder([0, 0, -0.32], 0.2, 0.01, {material: look.role("metal"), density: 3000});
    set(o, [0.2, 0.2, 0.34]);
    return;
  }
  const office = o.category === "office_chair";
  const seat = office ? look.role("upholstery") : m;
  const sh = 0.45, half = 0.22;
  p.box([0, 0, sh - 0.43], [half, half, 0.025], {material: seat, density: 400});
  p.box([0, half - 0.02, sh - 0.43 + 0.25], [half, 0.02, 0.22], {material: seat, density: 400});
  if (office) {
    p.cylinder([0, 0, -0.2], 0.025, 0.18, {material: look.role("metal"), density: 1500});
    for (let i = 0; i < 5; i++) {
      const a = (2 * Math.PI * i) / 5;
      p.bar([0, 0, -0.38], [Math.cos(a) * 0.3, Math.sin(a) * 0.3, -0.39], 0.015, {material: look.role("metal"), density: 1500});
    }
  } else {
    for (const [sx, sy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) p.box([sx * (half - 0.02), sy * (half - 0.02), -0.21], [0.018, 0.018, 0.22], {material: m, density: 700});
  }
  set(o, [office ? 0.3 : half, office ? 0.3 : half, 0.43 + 0.04]);
  o.offset = [0, 0, 0.04];
};

/// Builders by category, with tags. Categories listed here can always be built,
/// whatever assets are installed.
export const PROCEDURAL: Record<string, {build: Builder; tags: string[]; label?: string}> = {};
const add = (build: Builder, tags: string[], ...cats: string[]) => cats.forEach(c => (PROCEDURAL[c] = {build, tags}));
add(plate, ["dish", "dishware", "dishwashable", "graspable", "flat", "stackable", "kitchenware"], "plate");
add(bowl, ["dish", "dishware", "dishwashable", "graspable", "container", "stackable", "kitchenware", "microwavable"], "bowl");
add(cup, ["dish", "dishware", "dishwashable", "graspable", "drinkware", "stackable", "container", "kitchenware"], "cup", "glass");
add(mug, ["dish", "dishware", "dishwashable", "graspable", "drinkware", "container", "kitchenware", "microwavable", "color"], "mug");
add(pot, ["cookware", "dishwashable", "graspable", "container", "kitchenware"], "pot");
add(pan, ["cookware", "dishwashable", "graspable", "kitchenware"], "pan");
add(lid, ["cookware", "graspable", "kitchenware"], "lid");
add(tray, ["tray", "graspable", "kitchenware", "container", "oven_safe"], "tray", "baking_tray");
add(utensil, ["utensil", "dishwashable", "graspable", "kitchenware", "silverware"], "fork", "knife", "spoon");
add(utensil, ["utensil", "graspable", "kitchenware", "cooking_tool"], "spatula", "ladle");
add(cuttingBoard, ["kitchenware", "graspable", "flat"], "cutting_board");
add(fruit, ["food", "fruit", "graspable", "produce", "fridgable", "washable"], "apple", "orange", "lemon", "lime", "peach", "pear", "kiwi");
add(fruit, ["food", "vegetable", "graspable", "produce", "fridgable", "washable"], "tomato", "potato", "onion", "avocado");
add(fruit, ["food", "dairy", "graspable", "fridgable"], "egg");
add(elongated, ["food", "fruit", "graspable", "produce"], "banana");
add(elongated, ["food", "vegetable", "graspable", "produce", "fridgable", "washable"], "carrot", "cucumber", "corn", "eggplant");
add(elongated, ["food", "bread", "graspable"], "bread", "baguette");
add(bottle, ["food", "drink", "bottle", "graspable", "fridgable"], "bottle", "water_bottle", "juice", "milk", "wine");
add(bottle, ["condiment", "bottle", "graspable", "fridgable", "food"], "ketchup", "dish_soap", "condiment_bottle", "olive_oil");
add(can, ["food", "drink", "can", "graspable", "fridgable", "recyclable", "color"], "can", "soda_can");
add(can, ["food", "can", "graspable", "pantry_item"], "canned_food");
add(jar, ["food", "jar", "graspable", "pantry_item"], "jar", "spice_jar", "jam");
add(box, ["food", "box", "graspable", "pantry_item"], "cereal", "cracker_box", "tea_box");
add(box, ["box", "graspable"], "package", "tissue_box", "game_box", "shoe_box", "bulb_box", "supply_box");
add(box, ["food", "dairy", "graspable", "fridgable"], "butter");
add(box, ["paper", "office", "graspable"], "ream");
add(book, ["book", "graspable", "office", "readable"], "book", "notebook");
add(book, ["office", "graspable", "file"], "binder", "folder", "paper_stack", "printout", "envelope", "magazine");
add(container, ["container", "graspable"], "basket", "pen_cup", "utensil_crock", "storage_bin", "key_bowl", "fruit_bowl", "toothbrush_cup", "soap_dish", "napkin_holder", "coaster");
add(container, ["container", "laundry", "graspable"], "laundry_basket");
add(container, ["container", "heavy"], "under_bed_bin");
add(container, ["cleaning", "graspable"], "dustpan");
add(lidded, ["container", "graspable", "lidded"], "lunchbox", "jewelry_box", "glasses_case", "food_container", "storage_box");
add(lidded, ["container", "luggage", "lidded"], "suitcase");
add(laptop, ["electronics", "graspable", "office"], "laptop");
add(flapBox, ["box", "container", "packing"], "flap_box");
add(small, ["graspable", "cleaning"], "sponge", "spray_bottle", "detergent_bottle");
add(small, ["graspable", "toiletry"], "soap_bar", "pill_bottle", "toothbrush", "toothpaste", "shampoo", "toilet_roll_spare");
add(small, ["graspable", "electronics"], "remote", "phone", "mouse", "keyboard", "game_controller");
add(small, ["graspable", "stationery", "office"], "stapler", "tape_dispenser", "pen", "marker", "pencil", "eraser", "chalk");
add(small, ["graspable", "personal"], "keys", "glasses", "jewelry", "wallet");
add(small, ["graspable", "pod"], "detergent_pod", "coffee_pod");
add(small, ["graspable", "trash"], "paper_ball", "trash_item", "scraps");
add(small, ["graspable", "kitchenware"], "oven_mitt", "napkin", "placemat");
add(small, ["graspable", "food", "bread"], "toast");
add(small, ["graspable", "clothing", "laundry", "proxy", "soft"], "clothes", "folded_towel", "sock_pair");
add(small, ["graspable", "soft", "proxy"], "cushion", "pillow");
add(small, ["graspable", "clothing"], "shoe");
add(small, ["graspable", "decor"], "picture_frame", "candle", "vase");
add(small, ["graspable", "appliance_part"], "iron");
add(small, ["graspable", "toy"], "rubber_duck", "ball", "stuffed_toy", "shape_block", "block");
add(small, ["graspable", "game"], "game_case");
add(small, ["graspable", "mail", "paper"], "mail");
add(small, ["graspable", "granular", "proxy"], "granule");
add(small, ["graspable"], "plug");
add(small, ["heavy", "electronics"], "robot_vacuum");
add(roll, ["graspable", "roll", "paper"], "toilet_roll", "paper_towel_roll");
add(hanger, ["graspable", "hanger"], "hanger");
add(kettle, ["graspable", "kitchenware", "appliance_part"], "kettle");
add(blenderJar, ["graspable", "kitchenware", "container"], "blender_jar");
add(pitcher, ["graspable", "kitchenware", "container", "drinkware"], "pitcher");
add(bowl, ["graspable", "kitchenware", "container"], "mixing_bowl");
add(plant, ["graspable", "plant", "decor"], "plant");
add(wateringCan, ["graspable"], "watering_can");
add(umbrella, ["graspable"], "umbrella");
add(bag, ["graspable", "bag"], "bag");
add(broom, ["graspable", "cleaning"], "broom");
add(chair, ["heavy", "furniture", "seat"], "dining_chair", "office_chair", "bar_stool");
add(chair, ["heavy", "furniture", "table"], "side_table");
