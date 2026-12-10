// Kitchen objects: RoboCasa's object catalog (kitchen_objects.py OBJ_CATEGORIES /
// OBJ_GROUPS), its selection policy (kitchen_object_utils.py ObjCat, sample_kitchen_object)
// and the object model (objects.py MJCFObject), plus ObjectFactory.create.
// Ported from RoboCasa (MIT); see LICENSE-ROBOCASA.
//
// The sandbox cannot list directories, so the models of each category come from
// data/objects_index.js (scripts/index_objects.py), which also holds every model's
// reg_bbox half size for the max_size rejection test. Model paths are relative to
// RoboCasa's asset root, e.g. "objects/objaverse/apple/apple_0/model.xml".
import INDEX from "../data/objects_index.js";
import {a2s, s2a} from "./et.js";
import {robosuite, xml} from "./assets.js";
import {NAMED_ATTRIBUTES, XMLObject, findElements} from "./fixture.js";
import {add, matmul, mul, norm, quatMatrix} from "./math.js";
import {deepcopy} from "./util.js";

// Registry names (as in obj_registries) and their asset directories.
const REGISTRY_DIRS = {objaverse: "objaverse", lightwheel: "lightwheel"};
const FLAGS = ["graspable", "washable", "microwavable", "cookable", "fridgable", "freezable", "dishwashable"];

const asArray = v => (Array.isArray(v) ? v : [v]);
const typesOf = meta => asArray(meta.types);

// ---------------------------------------------------------------- catalog

/// An object category in one registry (RoboCasa's ObjCat). Its models are the indexed
/// paths, discovered with ObjCat's rules (model_folders, exclude, is_auxiliary_obj).
export class ObjCat {
  constructor(name, types, {graspable = false, washable = false, microwavable = false, cookable = false,
                            fridgable = false, freezable = false, dishwashable = false, scale = 1.0,
                            solimp = [0.998, 0.998, 0.001], solref = [0.001, 2], density = 100,
                            friction = [0.95, 0.3, 0.1], priority = null, reg_type = "objaverse",
                            auxiliary_obj = null, is_auxiliary_obj = false, exclude = null,
                            model_folders = null, models = []} = {}) {
    this.name = name;
    this.types = asArray(types);
    this.reg_type = reg_type;
    Object.assign(this, {graspable, washable, microwavable, cookable, fridgable, freezable, dishwashable});
    this.auxiliary_obj = auxiliary_obj;
    this.is_auxiliary_obj = is_auxiliary_obj;
    Object.assign(this, {scale, solimp, solref, density, friction, priority});
    this.exclude = exclude || [];
    this.model_folders = model_folders || [`${reg_type}/${name}`];
    this.mjcf_paths = models.map(([path]) => path);
  }

  get_mjcf_kwargs() {
    const {scale, solimp, solref, density, friction, priority} = this;
    return deepcopy({scale, solimp, solref, density, friction, priority});
  }
}

/// RoboCasa's OBJ_GROUPS: "all", each category, each type, and named groups.
function groupsFor(categories) {
  const cats = types => Object.keys(categories).filter(name => typesOf(categories[name]).some(t => types.includes(t)));
  const groups = {all: Object.keys(categories)};
  for (const name of Object.keys(categories)) groups[name] = [name];
  const allTypes = [];
  for (const meta of Object.values(categories)) {
    for (const t of typesOf(meta)) if (!allTypes.includes(t)) allTypes.push(t);
  }
  for (const kind of allTypes) groups[kind] = cats([kind]);
  const food = ["vegetable", "fruit", "sweets", "dairy", "meat", "bread_food", "pastry", "cooked_food"];
  groups.food = cats(food);
  groups.in_container = cats([...food, "tool", "iced_item"]);
  Object.assign(groups, {
    container: ["plate"],
    kettle: ["kettle_non_electric"],
    cookware: ["pan", "pot", "saucepan", "kettle_non_electric"],
    pots_and_pans: ["pan", "pot"],
    food_set1: ["apple", "baguette", "banana", "carrot", "cheese", "cucumber", "egg", "lemon", "orange", "potato"],
    group1: ["apple", "carrot", "banana", "bowl", "can"],
    container_set2: ["plate", "bowl"],
    oven_ready: ["corn", "fish", "steak", "tray", "potato", "sweet_potato", "chicken_drumstick", "eggplant", "broccoli"],
  });
  return groups;
}

/// {category: {registry: ObjCat}} and the groups (RoboCasa's OBJ_CATEGORIES/OBJ_GROUPS).
function buildCatalog() {
  const raw = INDEX.categories;
  const categories = {};
  for (const [name, values] of Object.entries(raw)) {
    const common = deepcopy(values);
    const options = {};
    for (const registry of Object.keys(REGISTRY_DIRS)) {
      options[registry] = common[registry] ?? null;
      delete common[registry];
    }
    categories[name] = {};
    for (const [registry, config] of Object.entries(options)) {
      if (config === null) continue;
      const {types, ...rest} = {...config, ...common};
      categories[name][registry] = new ObjCat(name, types, {
        ...rest, reg_type: REGISTRY_DIRS[registry], models: INDEX.models[name][registry]});
    }
  }
  return {categories, groups: groupsFor(raw)};
}

export const {categories: OBJ_CATEGORIES, groups: OBJ_GROUPS} = buildCatalog();

// reg_bbox half sizes of every indexed model (and of the model_upright.xml variants).
const HALF_SIZES = {...INDEX.upright};
for (const regs of Object.values(INDEX.models)) {
  for (const models of Object.values(regs)) for (const [path, half] of models) HALF_SIZES[path] = half;
}

function bboxHalfSize(path) {
  if (path in HALF_SIZES) return HALF_SIZES[path];
  // Not indexed (another XML of an indexed model's directory): read it.
  const geom = findElements(xml(path), "geom", {name: "reg_bbox"});
  if (geom === null) throw new Error(`${path} has no reg_bbox geom`);
  return s2a(geom.get("size"));
}

// ---------------------------------------------------------------- selection

const MAX_ATTEMPTS = 10000;

/// RoboCasa's sample_kitchen_object: sample until the model's reg_bbox, scaled, fits
/// max_size. Returns [mjcf_kwargs, info].
export function sampleKitchenObject(groups, rng, {exclude_groups = null, obj_registries = ["objaverse", "lightwheel"],
                                                  split = null, max_size = [null, null, null], object_scale = null,
                                                  rotate_upright = false, ...flags} = {}) {
  for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
    const [kwargs, info] = sampleHelper(groups, rng, {exclude_groups, obj_registries, split, object_scale, rotate_upright, ...flags});
    const half = bboxHalfSize(info.mjcf_path);
    const scale = asArray(kwargs.scale);
    const size = half.map((h, i) => h * 2 * scale[scale.length === 1 ? 0 : i]);
    if ((max_size || []).every((m, i) => m === null || m === undefined || !(size[i] > m))) return [kwargs, info];
  }
  throw new Error(`No object of ${JSON.stringify(groups)} fits max_size ${JSON.stringify(max_size)}`);
}

function sampleHelper(groups, rng, {exclude_groups = null, obj_registries = ["objaverse"], split = null,
                                    object_scale = null, rotate_upright = false, ...flags} = {}) {
  let mjcfKwargs, cat, mjcfPath;
  if (typeof groups === "string" && groups.endsWith(".xml")) {
    // A specific model: find the category whose registry lists its directory's model.xml.
    mjcfPath = groups;
    const modelXml = mjcfPath.slice(0, mjcfPath.lastIndexOf("/") + 1) + "model.xml";
    cat = null;
    for (const candidate of Object.keys(OBJ_CATEGORIES)) {
      const reg = obj_registries.find(r => r in OBJ_CATEGORIES[candidate] && OBJ_CATEGORIES[candidate][r].mjcf_paths.includes(modelXml));
      if (reg !== undefined) {
        mjcfKwargs = OBJ_CATEGORIES[candidate][reg].get_mjcf_kwargs();
        cat = candidate;
        break;
      }
    }
    if (cat === null) throw new Error(`${mjcfPath} is in no category of registries ${obj_registries}`);
    mjcfKwargs.mjcf_path = mjcfPath;
  } else {
    groups = asArray(groups);
    const excluded = exclude_groups === null || exclude_groups === undefined ? [] : asArray(exclude_groups);
    const lookup = g => {
      if (!(g in OBJ_GROUPS)) throw new Error(`Unknown object group ${JSON.stringify(g)}`);
      return OBJ_GROUPS[g];
    };
    const invalid = excluded.flatMap(lookup);
    // Categories of the groups that exist in some registry and have the requested flags
    // (checked in every registry the category has).
    const valid = [];
    for (const g of groups) {
      for (const c of lookup(g)) {
        if (valid.includes(c) || invalid.includes(c)) continue;
        const regs = obj_registries.filter(r => r in OBJ_CATEGORIES[c]);
        if (!regs.length) continue;
        if (regs.some(r => FLAGS.some(f => flags[f] === true && OBJ_CATEGORIES[c][r][f] !== true))) continue;
        valid.push(c);
      }
    }
    if (!valid.length) throw new Error(`No object category matches ${JSON.stringify(groups)}`);
    cat = rng.choice(valid);
    // Models per registry, optionally split into pretrain (first) and target (last) models.
    const choices = {};
    for (const reg of obj_registries) {
      let regChoices = reg in OBJ_CATEGORIES[cat] ? [...OBJ_CATEGORIES[cat][reg].mjcf_paths] : [];
      if (split !== null && split !== undefined && reg in OBJ_CATEGORIES[cat]) {
        const th = Math.max(regChoices.length - 5, Math.ceil(regChoices.length / 2));
        if (split === "pretrain") regChoices = regChoices.slice(0, th);
        else if (split === "target") regChoices = regChoices.slice(th);
        else throw new Error(`Unknown split ${split}`);
      }
      choices[reg] = regChoices;
    }
    const counts = obj_registries.map(reg => choices[reg].length);
    if (!counts.some(n => n > 0)) throw new Error(`Category ${cat} has no models in ${obj_registries}`);
    const chosenReg = rng.choice(obj_registries, counts);
    mjcfPath = rng.choice(choices[chosenReg]);
    if (rotate_upright) mjcfPath = mjcfPath.replace("model.xml", "model_upright.xml");
    mjcfKwargs = OBJ_CATEGORIES[cat][chosenReg].get_mjcf_kwargs();
    mjcfKwargs.mjcf_path = mjcfPath;
  }
  if (object_scale !== null && object_scale !== undefined) {
    if (typeof object_scale === "number") {
      mjcfKwargs.scale = typeof mjcfKwargs.scale === "number" ? mjcfKwargs.scale * object_scale : mjcfKwargs.scale.map(e => e * object_scale);
    } else {
      const scale = typeof mjcfKwargs.scale === "number" ? [0, 1, 2].map(() => mjcfKwargs.scale) : mjcfKwargs.scale;
      mjcfKwargs.scale = [0, 1, 2].map(i => scale[i] * object_scale[i]);
    }
  }
  const containing = Object.keys(OBJ_GROUPS).filter(g => OBJ_GROUPS[g].includes(cat));
  return [mjcfKwargs, {groups_containing_sampled_obj: containing, groups, cat, split, mjcf_path: mjcfPath}];
}

// ---------------------------------------------------------------- model

/// The robosuite asset path of an authored absolute path through a ".../robosuite/..."
/// directory (some model.xml files name robosuite's textures that way).
function robosuiteFile(file) {
  const parts = file.split("/");
  const i = parts.lastIndexOf("robosuite");
  if (i < 0) return null;
  const rel = parts.slice(i + 1).join("/");
  if (!rel.startsWith("models/assets/")) throw new Error(`Unsupported robosuite path ${file}`);
  return robosuite(rel.slice("models/assets/".length));
}

/// A catalog object (RoboCasa's MJCFObject): the model's object body with a free joint,
/// RoboCasa scaling, every name prefixed and contact parameters on all geoms.
export class MJCFObject extends XMLObject {
  constructor(name, mjcf_path, {scale = 1.0, solimp = [0.998, 0.998, 0.001], solref = [0.001, 1], density = 100,
                                friction = [0.95, 0.3, 0.1], margin = null, rgba = null, priority = null} = {}) {
    if (typeof scale === "number") scale = [scale, scale, scale];
    else if (!Array.isArray(scale) || scale.length !== 3) throw new Error(`got invalid scale: ${scale}`);
    super(mjcf_path, name, {scale, duplicateCollisionGeoms: false, joints: [{type: "free", damping: "0.0005"}],
                            robocasaScale: true});
    Object.assign(this, {mjcf_path, solimp, solref, density, friction, margin, rgba, priority});
    for (const element of this.asset.children) {
      const file = element.get("file");
      const relocated = file === null ? null : robosuiteFile(file);
      if (relocated !== null) element.set("file", relocated);
    }
    // Catalog objects prefix textures and names containing "tex" too, unlike fixtures.
    for (const element of this.root.iter()) {
      for (const key of NAMED_ATTRIBUTES) {
        const value = element.get(key);
        if (value !== null && !value.startsWith(this.naming_prefix)) element.set(key, this.naming_prefix + value);
      }
    }
    for (const geom of this._obj.iter("geom")) {
      geom.update({solref: a2s(solref), solimp: a2s(solimp), density, friction: a2s(friction)});
      if (margin !== null) geom.set("margin", margin);
      if (rgba !== null && geom.get("group") === "1") geom.set("rgba", a2s(rgba));
      if (priority !== null) geom.set("priority", priority);
    }
    // Regions (reg_* geoms): invisible, with their corner points.
    this._regions = {};
    for (const geom of this.worldbody.iter("geom")) {
      const gname = (geom.get("name") ?? "").split(this.naming_prefix)[1];
      if (gname === undefined || !gname.startsWith("reg_")) continue;
      const color = s2a(geom.get("rgba"));
      color[color.length - 1] = 0;
      geom.set("rgba", a2s(color));
      const pos = s2a(geom.get("pos"));
      let size = s2a(geom.get("size"));
      if (geom.get("type") === "cylinder") size = [size[0], size[0], size[1]];
      const corner = sign => add(pos, mul(size, sign));
      this._regions[gname.slice(4)] = {elem: geom, p0: corner([-1, -1, -1]), px: corner([1, -1, -1]),
                                       py: corner([-1, 1, -1]), pz: corner([-1, -1, 1])};
    }
  }

  _bbox() {
    const geom = this._regions.bbox.elem;
    return [s2a(geom.get("pos")), s2a(geom.get("size"))];
  }

  get root_body() {
    return this._obj.get("name");
  }
  get joints() {
    return this._obj.iter("joint").map(j => j.get("name"));
  }
  get contact_geoms() {
    return this._obj.iter("geom").filter(g => [null, "0"].includes(g.get("group"))).map(g => g.get("name"));
  }
  get visual_geoms() {
    return this._obj.iter("geom").filter(g => g.get("group") === "1").map(g => g.get("name"));
  }
  get horizontal_radius() {
    return norm(this._bbox()[1].slice(0, 2));
  }
  get bottom_offset() {
    const [pos, size] = this._bbox();
    return [pos[0], pos[1], pos[2] - size[2]];
  }
  get top_offset() {
    const [pos, size] = this._bbox();
    return [pos[0], pos[1], pos[2] + size[2]];
  }
  /// Full extents of the bounding-box region.
  get size() {
    return this._bbox()[1].map(x => x * 2);
  }
  get anchor_offset() {
    const site = this.worldbody.find(`./body/site[@name="${this.naming_prefix}anchor_site"]`);
    return site === null ? null : s2a(site.get("pos"));
  }

  /// The 8 bounding-box corners, rotated by `rot` (an xyzw quaternion, as robosuite)
  /// and translated by `trans`.
  get_bbox_points(trans = null, rot = null) {
    const [center, size] = this._bbox();
    const signs = [[-1, -1, -1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1], [1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]];
    const rotation = rot === null ? null : quatMatrix([rot[3], rot[0], rot[1], rot[2]]);
    trans = trans ?? [0, 0, 0];
    return signs.map(sign => {
      const p = add(center, mul(size, sign));
      return add(rotation === null ? p : matmul(rotation, p), trans);
    });
  }
}

// ---------------------------------------------------------------- factory

/// Names of a fixture's class and its base classes.
function classNames(fixture) {
  const names = [];
  if (fixture === null || fixture === undefined || typeof fixture !== "object") return names;
  for (let c = fixture.constructor; typeof c === "function" && c.name; c = Object.getPrototypeOf(c)) names.push(c.name);
  return names;
}

/// Select an object for a task's object config (ObjectFactory.create's sampling) without
/// building it. Returns [mjcf_kwargs, info].
export function sampleObject(cfg, rng, {registries = ["objaverse", "lightwheel"], split = null} = {}) {
  let groups, exclude = null;
  if (cfg.info !== undefined && cfg.info !== null) {
    // Reuse a model: its path after ".../objects/", relative to the asset root.
    const path = cfg.info.mjcf_path.replaceAll("\\", "/");
    groups = "objects/" + ("/" + path).split("/objects/").pop();
  } else {
    groups = cfg.obj_groups ?? "all";
    exclude = cfg.exclude_obj_groups ?? null;
  }
  const flags = Object.fromEntries(FLAGS.map(k => [k, cfg[k] ?? null]));
  // Placement on/in a fixture implies object properties. (`includes` on a string group is a
  // substring test, as Python's `in`.)
  const kinds = classNames(cfg.placement?.fixture);
  const any = cats => cats.some(c => groups.includes(c));
  if (kinds.includes("Sink")) flags.washable = true;
  else if (kinds.includes("Dishwasher")) flags.dishwashable = true;
  else if (kinds.includes("Microwave")) flags.microwavable = true;
  else if (kinds.includes("Stove")) flags.cookable = !any(["pan", "kettle_non_electric", "pot", "saucepan", "cookware"]);
  else if (kinds.includes("Oven")) flags.cookable = !any(["oven_tray", "pan", "pot", "saucepan", "cake"]);
  else if (kinds.some(k => k.startsWith("Fridge"))) flags.fridgable = true;
  return sampleKitchenObject(groups, rng, {
    exclude_groups: exclude, obj_registries: registries, split, max_size: cfg.max_size ?? [null, null, null],
    object_scale: cfg.object_scale ?? null, rotate_upright: cfg.rotate_upright ?? false, ...flags});
}

/// Build a task object from its config (RoboCasa's ObjectFactory.create): `{model, info}`
/// with `model` an MJCFObject and `info` the selection (cat, groups, split, mjcf_path, ...).
export function createObject(cfg, rng, options = {}) {
  const [kwargs, info] = sampleObject(cfg, rng, options);
  const {mjcf_path, ...rest} = kwargs;
  return {model: new MJCFObject(cfg.name, mjcf_path, rest), info};
}
