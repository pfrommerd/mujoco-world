// The object catalog: one index over SimReady assets, RoboCasa's Objaverse and
// Lightwheel meshes, and the procedural families. Each category resolves to a source by
// priority (SimReady, then RoboCasa, then procedural); the instance records which
// source it came from so splits can hold one out.
import {load, exists} from "mjcf";
import {COLLISION} from "@robots/groups.ts";
import INDEX from "@robocasa/data/objects_index.js";
import {Obj, Source} from "./object.ts";
import {PROCEDURAL} from "./procedural.tsx";
import {simreadyAssets, simreadyBody, SimReadyAsset} from "./simready.ts";
import {Rand} from "../lib/rand.ts";
import {Look} from "../look/materials.tsx";
import * as assets from "../lib/assets.tsx";
import {r4} from "../lib/math.ts";

// Our category -> RoboCasa categories with meshes for it.
const ROBOCASA: Record<string, string[]> = {
  apple: ["apple"], banana: ["banana"], bowl: ["bowl"], cup: ["cup"], glass: ["glass_cup"], mug: ["mug"], plate: ["plate"],
  pan: ["pan"], pot: ["pot"], kettle: ["kettle_non_electric"], water_bottle: ["bottled_water", "water_bottle"], cereal: ["cereal"],
  fork: ["fork"], knife: ["knife"], spoon: ["spoon"], spatula: ["spatula"], ladle: ["ladle"], sponge: ["sponge"],
  cutting_board: ["cutting_board"], tray: ["tray"], lemon: ["lemon"], lime: ["lime"], orange: ["orange"], potato: ["potato"],
  onion: ["onion"], tomato: ["tomato"], carrot: ["carrot"], cucumber: ["cucumber"], corn: ["corn"], eggplant: ["eggplant"],
  avocado: ["avocado"], egg: ["egg"], bread: ["bread"], baguette: ["baguette"], peach: ["peach"], pear: ["pear"], kiwi: ["kiwi"],
  wine: ["wine"], milk: ["milk"], ketchup: ["ketchup"], canned_food: ["canned_food"], can: ["can"], soda_can: ["can"],
  jam: ["jam"], jar: ["jar"], condiment_bottle: ["condiment_bottle"], pitcher: ["pitcher"], basket: ["basket"],
  placemat: ["placemat"], soap_bar: ["bar_soap"], spray_bottle: ["spray"], candle: ["candle"], lid: ["saucepan_lid"],
  bottle: ["bottled_drink", "beer", "liquor"], juice: ["juice"], olive_oil: ["olive_oil_bottle", "canola_oil"],
  food_container: ["tupperware"], mixing_bowl: ["bowl"], spice_jar: ["cinnamon", "paprika", "turmeric"], butter: ["butter_stick"],
  baking_tray: ["oven_tray", "baking_sheet"], cracker_box: ["boxed_food"], blender_jar: ["blender_jug"],
};

// Our category -> SimReady classes.
const SIMREADY: Record<string, string[]> = {
  bowl: ["bowl"], plate: ["plate"], spoon: ["spoon"], fork: ["fork"], spatula: ["spatula"], cutting_board: ["cutting board"],
  bottle: ["bottle"], pitcher: ["jug"], vase: ["vase"], orange: ["orange"], lemon: ["lemon"], lime: ["lime"], avocado: ["avocado"],
  onion: ["onion"], pen_cup: ["pencil/pen holder"], storage_bin: ["container"], package: ["cardboard box"], flap_box: [],
  basket: ["pail"], mixing_bowl: ["bowl"],
};

// Extra food categories from RoboCasa (mesh-only), for clutter and grocery tasks.
export const MESH_FOOD = ["bell_pepper", "broccoli", "cheese", "croissant", "donut", "garlic", "mango", "mushroom", "squash", "steak",
  "sweet_potato", "tangerine", "yogurt", "cake", "cupcake", "fish", "chips", "chocolate", "boxed_drink", "bagged_food", "bar", "hot_dog",
  "waffle", "beer", "liquor", "coffee_cup"];

type Model = [string, number[]];
const MODELS = (INDEX as unknown as {models: Record<string, Record<string, Model[]>>}).models;
const CATEGORIES = (INDEX as unknown as {categories: Record<string, Record<string, unknown>>}).categories;

let robocasaInstalled: boolean | undefined;
function robocasaReady() {
  if (robocasaInstalled === undefined) robocasaInstalled = exists(robocasaPath("objects/objaverse/apple/apple_0/model.xml"));
  return robocasaInstalled;
}

const robocasaPath = (rel: string) =>
  rel.startsWith("objects/objaverse/") ? "@robocasa/assets/robocasa-objaverse/objaverse/" + rel.slice(18)
  : rel.startsWith("objects/lightwheel/") ? "@robocasa/assets/robocasa-objects-lightwheel/lightwheel/" + rel.slice(19) : "@robocasa/assets/robocasa-assets/" + rel;

export type SourcePolicy = {sources: Source[]; exclude?: Source[]};

/// Every category that can be instantiated (procedural ones always; mesh-only food
/// when RoboCasa assets are installed).
export function categories(): string[] {
  return [...Object.keys(PROCEDURAL), ...(robocasaReady() ? MESH_FOOD : [])];
}

export function tagsOf(category: string): string[] {
  if (PROCEDURAL[category]) return PROCEDURAL[category].tags;
  const meta = CATEGORIES[category];
  if (!meta) return ["graspable"];
  const types = ([] as string[]).concat(meta.types as string | string[]);
  const flags = ["graspable", "washable", "microwavable", "cookable", "fridgable", "freezable"].filter(f => meta[f]);
  return ["food", ...types, ...flags];
}

/// Build an object of `category`, choosing a source by `policy`.
/// Whether a category has a procedural builder.
export const hasProcedural = (category: string) => !!PROCEDURAL[category];

/// `hints` are passed to procedural builders through `params` (e.g. `fitRadius`, the
/// radius a lid must have to cover its pot).
export function makeObject(id: string, category: string, rand: Rand, look: Look, policy: SourcePolicy = {sources: ["simready", "robocasa", "procedural"]},
                           hints: Record<string, unknown> = {}): Obj {
  const tags = tagsOf(category);
  for (const source of policy.sources) {
    if (policy.exclude?.includes(source)) continue;
    if (source === "simready" && rand.fork("sr").bool(0.6)) {
      const asset = pickSimReady(category, rand);
      if (asset) return fromSimReady(id, category, tags, asset);
    }
    if (source === "robocasa" && robocasaReady() && (rand.fork("rc").bool(0.6) || !PROCEDURAL[category])) {
      const model = pickRobocasa(category, rand);
      if (model) {
        const o = fromRobocasa(id, category, tags, model, rand);
        if (o) return o;
      }
    }
    if (source === "procedural" && PROCEDURAL[category]) {
      const o = new Obj(id, category, tags, PROCEDURAL[category].label);
      Object.assign(o.params, hints);
      PROCEDURAL[category].build(o, rand.fork("build"), look);
      o.model = "procedural/" + category;
      return o;
    }
  }
  // Fall back to any procedural stand-in so builds never fail on missing assets.
  const fallback = PROCEDURAL[category] ? category : "block";
  const o = new Obj(id, category, tags);
  PROCEDURAL[fallback].build(o, rand.fork("build"), look);
  o.model = "procedural/" + fallback;
  return o;
}

function pickSimReady(category: string, rand: Rand): SimReadyAsset | undefined {
  const classes = SIMREADY[category];
  if (!classes?.length) return undefined;
  const options = simreadyAssets().filter(a => classes.includes(a.class) && Math.max(...a.extent) < 0.6);
  return options.length ? rand.choice(options) : undefined;
}

function fromSimReady(id: string, category: string, tags: string[], asset: SimReadyAsset): Obj {
  const o = new Obj(id, category, tags);
  o.source = "simready";
  o.model = "simready/" + asset.name;
  simreadyBody(o.part, asset);
  // SimReady meshes have their origin at the bottom centre.
  o.half = [r4(asset.extent[0] / 2), r4(asset.extent[1] / 2), r4(asset.extent[2] / 2)];
  o.offset = [0, 0, o.half[2]];
  if (tags.includes("container")) o.region("interior", "container", [0, 0, o.half[2]], [o.half[0] * 0.55, o.half[1] * 0.55, o.half[2] * 0.8], [category, "container"]);
  return o;
}

function pickRobocasa(category: string, rand: Rand): string | undefined {
  const names = ROBOCASA[category] ?? (CATEGORIES[category] ? [category] : []);
  const models: string[] = [];
  for (const name of names) for (const reg of ["objaverse", "lightwheel"]) {
    const exclude = ((CATEGORIES[name]?.[reg] as {exclude?: string[]} | undefined)?.exclude) ?? [];
    for (const [path] of MODELS[name]?.[reg] ?? []) if (!exclude.some(x => path.includes(`/${x}/`))) models.push(path);
  }
  return models.length ? rand.choice(models) : undefined;
}

type XNode = {tag: string; attributes: Record<string, string>; children: XNode[]};

/// A RoboCasa object model, with its meshes and textures registered under a
/// model-specific prefix (shared across instances of the same model).
function fromRobocasa(id: string, category: string, tags: string[], rel: string, rand: Rand): Obj | undefined {
  const path = robocasaPath(rel);
  const dir = path.slice(0, path.lastIndexOf("/") + 1);
  const key = "rc_" + rel.replace(/^objects\//, "").replace(/\/model\.xml$/, "").replace(/\W+/g, "_");
  const meta = (CATEGORIES[category] ?? {}) as Record<string, Record<string, number | number[]>>;
  // RoboCasa category scales are a number or a per-axis vector.
  const raw = meta[rel.includes("lightwheel") ? "lightwheel" : "objaverse"]?.scale ?? 1;
  const sv = Array.isArray(raw) ? raw : [raw, raw, raw];
  const tag = sv.map(x => Math.round(x * 100)).join("_");
  const tree = load(path) as XNode;
  const find = (n: XNode, tag: string): XNode[] => [...(n.tag === tag ? [n] : []), ...n.children.flatMap(c => find(c, tag))];
  const meshes = new Map<string, string>(), mats = new Map<string, string>();
  for (const asset of find(tree, "asset")) {
    for (const node of asset.children) {
      const a = node.attributes;
      if (node.tag === "texture" && a.file) assets.texture(`${key}_tex_${a.name}`, dir + a.file);
      if (node.tag === "material") {
        mats.set(a.name, assets.material(`${key}_mat_${a.name}`, {
          rgba: a.rgba, texture: a.texture ? `${key}_tex_${a.texture}` : undefined,
          specular: a.specular, shininess: a.shininess && Number(a.shininess) >= 0 ? a.shininess : 0.3,
        }));
      }
      if (node.tag === "mesh" && a.file) {
        const s = (a.scale ?? "1 1 1").split(/\s+/).map((x, i) => r4(Number(x) * sv[i]));
        // The mesh's reference frame (refquat/refpos) is what the model's bounding box is in.
        meshes.set(a.name, assets.mesh(`${key}_mesh_${a.name}_${tag}`, dir + a.file, s, {refpos: a.refpos, refquat: a.refquat}));
      }
    }
  }
  const body = find(tree, "body").find(b => b.attributes.name === "object");
  if (!body) return undefined;
  const o = new Obj(id, category, tags);
  o.source = "robocasa";
  o.model = rel;
  let visual = 0, solid = 0;
  for (const g of body.children.filter(c => c.tag === "geom")) {
    const a = g.attributes;
    if (a.name === "reg_bbox") {
      const size = a.size.split(/\s+/).map(Number), pos = (a.pos ?? "0 0 0").split(/\s+/).map(Number);
      o.half = [r4(size[0] * sv[0]), r4(size[1] * sv[1]), r4(size[2] * sv[2])];
      o.offset = [r4(pos[0] * sv[0]), r4(pos[1] * sv[1]), r4(pos[2] * sv[2])];
      continue;
    }
    if (a.type !== "mesh" || !meshes.has(a.mesh)) continue;
    const isVisual = a.class === "visual" || a.contype === "0";
    if (isVisual) {
      visual++;
      o.part.mesh(meshes.get(a.mesh)!, {material: a.material ? mats.get(a.material) : undefined, collide: false, group: 1});
    } else {
      o.part.mesh(meshes.get(a.mesh)!, {...COLLISION, density: 400, friction: [0.95, 0.3, 0.1]});
      solid++;
    }
  }
  if (!visual) return undefined;
  // Some models ship without collision meshes: collide as their bounding box.
  if (!solid) o.part.box(o.offset, o.half, {...COLLISION, density: 400, friction: [0.95, 0.3, 0.1]});
  if (tags.includes("container") || tags.includes("receptacle")) {
    o.region("interior", "container", [o.offset[0], o.offset[1], o.offset[2] + o.half[2] * 0.15], [o.half[0] * 0.55, o.half[1] * 0.55, o.half[2] * 0.75], [category, "container"]);
  }
  void rand;
  return o;
}
