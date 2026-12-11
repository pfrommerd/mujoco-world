// Materials, palettes and lighting.
//
// A house samples one style (palette). The palette assigns a material family and a
// colour range to each role (floor, wall, cabinet face, countertop, hardware, appliance
// finish, ...), so a house is coherent rather than noise. Rooms override some roles at a
// sampled rate. Every material has an rgba fallback; image textures come from the
// fetched RoboCasa texture sets when they are installed, and MuJoCo's builtin
// procedural textures otherwise.
import {exists} from "mjcf";
import TEXTURES from "../data/textures.ts";
import {Rand} from "../lib/rand.ts";
import {hsv, r4, values} from "../lib/math.ts";

export type Family =
  | "wood" | "laminate" | "painted" | "stone" | "tile" | "metal" | "plastic" | "ceramic"
  | "glass" | "fabric" | "rubber" | "paper" | "plaster" | "brick" | "concrete" | "carpet";

export type Role =
  | "floor" | "wall" | "accent_wall" | "baseboard" | "cabinet" | "cabinet_alt" | "counter"
  | "hardware" | "appliance" | "appliance_trim" | "furniture" | "furniture_alt" | "fabric"
  | "upholstery" | "door" | "window_frame" | "glass" | "metal" | "porcelain" | "rubber"
  | "plastic" | "bath_tile" | "shelf" | "office" | "rug";

type Spec = {family: Family; h: [number, number]; s: [number, number]; v: [number, number]};
type Style = {name: string; roles: Partial<Record<Role, Spec[]>>};

const S = (family: Family, h: [number, number], s: [number, number], v: [number, number]): Spec => ({family, h, s, v});
const WOODS = [S("wood", [0.05, 0.1], [0.35, 0.7], [0.3, 0.75])];
const NEUTRAL = (v: [number, number]) => S("painted", [0, 1], [0, 0.06], v);
const STEEL = S("metal", [0.55, 0.62], [0.02, 0.08], [0.6, 0.85]);

const BASE: Record<Role, Spec[]> = {
  floor: [...WOODS, S("tile", [0, 1], [0, 0.15], [0.5, 0.9]), S("stone", [0.05, 0.12], [0.05, 0.25], [0.4, 0.8])],
  wall: [NEUTRAL([0.75, 0.97]), S("plaster", [0.08, 0.14], [0.05, 0.2], [0.7, 0.95])],
  accent_wall: [S("painted", [0, 1], [0.15, 0.45], [0.35, 0.8]), S("brick", [0.02, 0.06], [0.4, 0.6], [0.35, 0.6])],
  baseboard: [NEUTRAL([0.85, 1])],
  cabinet: [S("painted", [0, 1], [0, 0.35], [0.3, 0.95]), ...WOODS, S("laminate", [0, 1], [0, 0.1], [0.2, 0.95])],
  cabinet_alt: [S("painted", [0, 1], [0.1, 0.5], [0.2, 0.7]), ...WOODS],
  counter: [S("stone", [0, 1], [0, 0.12], [0.15, 0.95]), S("laminate", [0.05, 0.12], [0.05, 0.3], [0.5, 0.9]), ...WOODS],
  hardware: [STEEL, S("metal", [0.08, 0.12], [0.4, 0.7], [0.45, 0.75]), S("metal", [0, 1], [0, 0.05], [0.05, 0.2])],
  appliance: [STEEL, S("painted", [0, 1], [0, 0.03], [0.9, 0.98]), S("painted", [0, 1], [0, 0.05], [0.05, 0.15])],
  appliance_trim: [S("plastic", [0, 1], [0, 0.05], [0.05, 0.2]), STEEL],
  furniture: [...WOODS, S("painted", [0, 1], [0, 0.3], [0.2, 0.95])],
  furniture_alt: [S("metal", [0, 1], [0, 0.05], [0.1, 0.8]), ...WOODS],
  fabric: [S("fabric", [0, 1], [0.1, 0.6], [0.25, 0.85])],
  upholstery: [S("fabric", [0, 1], [0.05, 0.5], [0.2, 0.8])],
  door: [NEUTRAL([0.8, 0.98]), ...WOODS],
  window_frame: [NEUTRAL([0.85, 1]), S("metal", [0, 1], [0, 0.05], [0.1, 0.3])],
  glass: [S("glass", [0.5, 0.6], [0.05, 0.2], [0.8, 0.95])],
  metal: [STEEL],
  porcelain: [S("ceramic", [0, 1], [0, 0.04], [0.9, 1])],
  rubber: [S("rubber", [0, 1], [0, 0.1], [0.05, 0.2])],
  plastic: [S("plastic", [0, 1], [0.2, 0.9], [0.3, 0.95])],
  bath_tile: [S("tile", [0, 1], [0, 0.35], [0.5, 0.97])],
  shelf: [...WOODS, NEUTRAL([0.8, 0.98])],
  office: [S("laminate", [0, 1], [0, 0.08], [0.2, 0.95]), ...WOODS],
  rug: [S("carpet", [0, 1], [0.1, 0.7], [0.2, 0.8])],
};

/// House styles: overrides of the base role specs.
export const STYLES: Style[] = [
  {name: "modern", roles: {cabinet: [NEUTRAL([0.85, 0.98]), NEUTRAL([0.05, 0.2])], counter: [S("stone", [0, 1], [0, 0.04], [0.85, 0.98])], hardware: [S("metal", [0, 1], [0, 0.04], [0.05, 0.15])], floor: [S("concrete", [0, 1], [0, 0.04], [0.45, 0.75]), ...WOODS]}},
  {name: "farmhouse", roles: {cabinet: [S("painted", [0.25, 0.55], [0.08, 0.3], [0.55, 0.9]), NEUTRAL([0.88, 0.98])], counter: [S("wood", [0.06, 0.09], [0.4, 0.6], [0.45, 0.7])], hardware: [S("metal", [0.06, 0.1], [0.3, 0.6], [0.3, 0.55])], floor: WOODS}},
  {name: "industrial", roles: {cabinet: [S("metal", [0, 1], [0, 0.05], [0.25, 0.5]), S("wood", [0.05, 0.08], [0.4, 0.6], [0.25, 0.45])], wall: [S("brick", [0.02, 0.06], [0.4, 0.6], [0.35, 0.55]), S("concrete", [0, 1], [0, 0.04], [0.5, 0.75])], counter: [S("concrete", [0, 1], [0, 0.04], [0.4, 0.65])]}},
  {name: "midcentury", roles: {cabinet: [S("wood", [0.06, 0.09], [0.5, 0.75], [0.35, 0.6])], accent_wall: [S("painted", [0.05, 0.15], [0.5, 0.8], [0.6, 0.85]), S("painted", [0.45, 0.55], [0.4, 0.7], [0.4, 0.6])], upholstery: [S("fabric", [0.05, 0.15], [0.5, 0.8], [0.45, 0.8]), S("fabric", [0.45, 0.6], [0.3, 0.6], [0.3, 0.55])]}},
  {name: "scandinavian", roles: {floor: [S("wood", [0.08, 0.11], [0.15, 0.35], [0.75, 0.92])], cabinet: [NEUTRAL([0.9, 1]), S("wood", [0.08, 0.11], [0.15, 0.35], [0.75, 0.92])], wall: [NEUTRAL([0.92, 1])]}},
  {name: "rental", roles: {cabinet: [S("laminate", [0.08, 0.12], [0.1, 0.25], [0.75, 0.9]), NEUTRAL([0.9, 0.98])], counter: [S("laminate", [0.08, 0.12], [0.05, 0.2], [0.75, 0.9])], wall: [S("painted", [0.1, 0.13], [0.05, 0.15], [0.85, 0.95])], floor: [S("tile", [0.08, 0.12], [0.05, 0.2], [0.7, 0.85]), S("carpet", [0.08, 0.12], [0.1, 0.25], [0.5, 0.7])]}},
  {name: "traditional", roles: {cabinet: [S("wood", [0.03, 0.07], [0.5, 0.8], [0.2, 0.45])], counter: [S("stone", [0.05, 0.1], [0.1, 0.4], [0.3, 0.7])], hardware: [S("metal", [0.09, 0.12], [0.5, 0.75], [0.5, 0.75])]}},
  {name: "coastal", roles: {cabinet: [S("painted", [0.5, 0.6], [0.1, 0.35], [0.6, 0.95]), NEUTRAL([0.92, 1])], wall: [S("painted", [0.5, 0.58], [0.04, 0.15], [0.85, 0.97])]}},
  {name: "bold", roles: {cabinet: [S("painted", [0, 1], [0.45, 0.8], [0.3, 0.7])], accent_wall: [S("painted", [0, 1], [0.5, 0.9], [0.4, 0.8])], counter: [S("stone", [0, 1], [0, 0.05], [0.05, 0.15])]}},
];

// Image texture folders per family (from data/textures.ts), when installed.
const IMAGE_SETS: Partial<Record<Family, string[]>> = {
  wood: ["wood"], stone: ["marble"], tile: ["tiles"], brick: ["bricks"], metal: ["metals"],
  painted: [], plaster: ["gen_wall"], laminate: ["gen_cabinet"], concrete: ["flat"],
};
const ROLE_IMAGES: Partial<Record<Role, string[]>> = {
  floor: ["gen_floor"], wall: ["gen_wall"], cabinet: ["gen_cabinet"], counter: ["gen_counter"],
};

type Material = {name: string; rgba: number[]; texture?: string; texrepeat?: number[]; specular: number; shininess: number; reflectance?: number};
type Texture = {name: string; file?: string; builtin?: string; rgb1?: number[]; rgb2?: number[]; mark?: string; random?: number; width?: number; height?: number};

const SURFACE: Record<Family, [number, number, number]> = {
  // specular, shininess, reflectance
  wood: [0.2, 0.2, 0], laminate: [0.3, 0.4, 0], painted: [0.15, 0.2, 0], stone: [0.5, 0.6, 0.05],
  tile: [0.5, 0.7, 0.05], metal: [0.8, 0.8, 0.1], plastic: [0.4, 0.5, 0], ceramic: [0.6, 0.8, 0.05],
  glass: [0.9, 0.95, 0.2], fabric: [0.02, 0.05, 0], rubber: [0.05, 0.1, 0], paper: [0.05, 0.1, 0],
  plaster: [0.05, 0.1, 0], brick: [0.05, 0.1, 0], concrete: [0.1, 0.15, 0], carpet: [0, 0.02, 0],
};

export type LookOptions = {images?: boolean; style?: string};

/// Distinct image texture files per world.
const IMAGE_BUDGET = 16;

/// The materials of one world.
export class Look {
  readonly style: Style;
  readonly rand: Rand;
  readonly images: boolean;
  private assigned = new Map<string, string>();
  private materials = new Map<string, Material>();
  private textures = new Map<string, Texture>();
  private count = 0;
  private imageCount = 0;

  constructor(rand: Rand, options: LookOptions = {}) {
    this.rand = rand;
    this.style = options.style && options.style !== "any"
      ? (STYLES.find(s => s.name === options.style) ?? fail(`Unknown style ${options.style}`))
      : rand.choice(STYLES);
    this.images = options.images ?? imagesInstalled();
  }

  /// The material for a role, shared by every caller in the same `scope` (a room or
  /// fixture id, or "house").
  role(role: Role, scope = "house"): string {
    const key = role + "@" + scope;
    let name = this.assigned.get(key);
    if (!name) {
      // Rooms mostly inherit the house material; sometimes they get their own.
      const house = role + "@house";
      if (scope !== "house" && this.assigned.has(house) && !this.rand.fork(key).bool(overrideRate(role))) {
        name = this.assigned.get(house)!;
      } else {
        name = this.sample(role, this.rand.fork(key));
      }
      this.assigned.set(key, name);
    }
    return name;
  }

  /// A fresh material of a family with an explicit colour (objects, accents).
  color(family: Family, rgba: number[], label: string = family): string {
    const key = family + ":" + rgba.map(r4).join(",");
    let name = this.assigned.get(key);
    if (!name) {
      const [specular, shininess, reflectance] = SURFACE[family];
      name = `mat_${label}_${this.count++}`;
      this.materials.set(name, {name, rgba: rgba.map(r4), specular, shininess, reflectance: reflectance || undefined});
      this.assigned.set(key, name);
    }
    return name;
  }

  /// A random material of a family (for objects): `hue` range optional.
  random(family: Family, rand: Rand, h: [number, number] = [0, 1], s: [number, number] = [0.2, 0.8], v: [number, number] = [0.3, 0.9]): string {
    const rgba = hsv(rand.float(...h), rand.float(...s), rand.float(...v), family === "glass" ? 0.35 : 1);
    return this.color(family, rgba.map(x => Math.round(x * 20) / 20), family);
  }

  private sample(role: Role, rand: Rand): string {
    const specs = this.style.roles[role] ?? BASE[role];
    const spec = rand.choice(specs);
    const alpha = spec.family === "glass" ? 0.3 : 1;
    const rgba = hsv(rand.float(...spec.h), rand.float(...spec.s), rand.float(...spec.v), alpha);
    const [specular, shininess, reflectance] = SURFACE[spec.family];
    const name = `mat_${role}_${this.count++}`;
    const material: Material = {name, rgba, specular, shininess, reflectance: reflectance || undefined};
    const texture = this.texture(role, spec.family, rgba, rand);
    if (texture) {
      material.texture = texture.name;
      const tile = ["floor", "bath_tile", "wall", "accent_wall"].includes(role);
      material.texrepeat = tile ? [rand.float(0.6, 2), rand.float(0.6, 2)] : [1, 1];
      // Image textures carry their own colour; tint them lightly toward the sample.
      if (texture.file) material.rgba = rgba.map((c, i) => i === 3 ? c : r4(0.75 + 0.25 * c));
    }
    this.materials.set(name, material);
    return name;
  }

  private texture(role: Role, family: Family, rgba: number[], rand: Rand): Texture | undefined {
    if (family === "glass" || family === "metal" && !this.images) return undefined;
    if (this.images) {
      const sets = [...(ROLE_IMAGES[role] ?? []), ...(IMAGE_SETS[family] ?? [])];
      const files = sets.flatMap(set => (TEXTURES as Record<string, string[]>)[set] ?? []);
      if (files.length && rand.bool(0.85)) {
        // Decoded image textures dominate model memory (often 2048 px): a world uses at
        // most IMAGE_BUDGET distinct files, reusing ones it already has beyond that.
        const used = values(this.textures).filter(t => t.file && files.includes(t.file));
        if (this.imageCount >= IMAGE_BUDGET && used.length) return rand.choice(used);
        if (this.imageCount >= IMAGE_BUDGET) return this.builtin(role, family, rgba, rand);
        const file = rand.choice(files);
        const name = "tex_" + file.split("/").pop()!.replace(/\W/g, "_");
        if (!this.textures.has(name)) { this.textures.set(name, {name, file}); this.imageCount++; }
        return this.textures.get(name);
      }
    }
    return this.builtin(role, family, rgba, rand);
  }

  private builtin(role: Role, family: Family, rgba: number[], rand: Rand): Texture {
    // Builtin procedural textures: subtle noise or checker patterns in the sample colour.
    const dark = rgba.slice(0, 3).map(c => r4(c * rand.float(0.7, 0.9)));
    const light = rgba.slice(0, 3).map(c => r4(Math.min(1, c * rand.float(1.0, 1.1))));
    const builtin = family === "tile" || family === "carpet" && rand.bool(0.3) ? "checker" : "flat";
    const name = `tex_${role}_${this.count++}`;
    const texture: Texture = {
      name, builtin, rgb1: light, rgb2: dark, width: 256, height: 256,
      mark: builtin === "flat" ? "random" : "edge", random: builtin === "flat" ? r4(rand.float(0.01, 0.08)) : undefined,
    };
    this.textures.set(name, texture);
    return texture;
  }

  render(): unknown[] {
    return [
      ...values(this.textures).map(t => t.file
        ? <texture name={t.name} type="2d" file={t.file}/>
        : <texture name={t.name} type="2d" builtin={t.builtin} rgb1={t.rgb1} rgb2={t.rgb2} mark={t.mark}
                   markrgb={t.rgb2} random={t.random} width={t.width} height={t.height}/>),
      ...values(this.materials).map(m =>
        <material name={m.name} rgba={m.rgba} texture={m.texture} texrepeat={m.texrepeat}
                  texuniform={m.texture ? "true" : undefined}
                  specular={m.specular} shininess={m.shininess} reflectance={m.reflectance}/>),
    ];
  }

  summary() {
    return {style: this.style.name, materials: this.materials.size, textures: this.textures.size, images: this.images};
  }
}

const overrideRate = (role: Role) => (["wall", "floor", "accent_wall", "rug"].includes(role) ? 0.45 : 0.15);
const fail = (message: string): never => { throw new Error(message); };

let installed: boolean | undefined;
export function imagesInstalled(): boolean {
  if (installed === undefined) {
    const first = (TEXTURES as Record<string, string[]>).wood?.[0];
    installed = !!first && exists(first);
  }
  return installed;
}

// ---------------------------------------------------------------- lighting

export type LightSpec = {pos: number[]; dir: number[]; diffuse: number[]; directional?: boolean; castshadow?: boolean};

/// Ceiling lights per room and daylight. MuJoCo renders at most 8 lights, so large
/// houses get one light per room up to that budget, brightest rooms first.
export function lighting(rand: Rand, rooms: {center: number[]; height: number; area: number}[], focus?: number[]): LightSpec[] {
  const warmth = rand.float(-0.08, 0.08);
  const level = rand.float(0.35, 0.65);
  const tint = (v: number) => [r4(v * (1 + warmth)), r4(v), r4(v * (1 - warmth))];
  const lights: LightSpec[] = [{
    pos: [0, 0, 6], dir: [rand.float(-0.4, 0.4), rand.float(-0.4, 0.4), -1], directional: true,
    diffuse: tint(rand.float(0.25, 0.45)), castshadow: false,
  }];
  const ordered = rooms.slice().sort((a, b) => {
    const da = focus ? Math.hypot(a.center[0] - focus[0], a.center[1] - focus[1]) : -a.area;
    const db = focus ? Math.hypot(b.center[0] - focus[0], b.center[1] - focus[1]) : -b.area;
    return da - db;
  });
  for (const room of ordered.slice(0, 7)) {
    lights.push({
      pos: [room.center[0] + rand.float(-0.3, 0.3), room.center[1] + rand.float(-0.3, 0.3), room.height - 0.15],
      dir: [0, 0, -1], diffuse: tint(level * rand.float(0.8, 1.2)), castshadow: lights.length < 3,
    });
  }
  return lights;
}
