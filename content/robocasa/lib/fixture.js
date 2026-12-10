// Fixture base classes: XML-model fixtures (robosuite's MujocoXMLObject with RoboCasa's
// regions and scaling), XML sub-objects (panels, handles) and the primitive
// Box/Wall/Floor. Ported from RoboCasa/robosuite (MIT); see LICENSE-ROBOCASA.
import {Element, a2s, s2a, str, subElement} from "./et.js";
import {asset, xml} from "./assets.js";
import {abs, add, eye, inv3, matmul, mean, mul, rotZ, sub, elementRotation} from "./math.js";
import {deepcopy} from "./util.js";

// (An array: iterating Sets while exceptions unwind trips the engine.)
export const NAMED_ATTRIBUTES = Object.freeze(
  ("class childclass name objname material texture joint joint1 joint2 jointinparent geom geom1 geom2 mesh " +
   "fixed actuator tendon tendon1 tendon2 slidesite cranksite body body1 body2 hfield target prefix site").split(" "));

const SECTIONS = ["worldbody", "actuator", "sensor", "asset", "tendon", "equality", "contact", "default"];

export function findElements(root, tags, attribs = null, returnFirst = true) {
  tags = typeof tags === "string" ? [tags] : tags;
  const matches = root.iter().filter(e => tags.includes(e.tag) &&
    Object.entries(attribs || {}).every(([k, v]) => e.get(k) === v));
  return returnFirst ? matches[0] ?? null : (matches.length ? matches : null);
}

export function newGeom(name, type, size, pos = [0, 0, 0], group = 0, extra = {}) {
  const attrib = {name, type, size, pos, group};
  for (const [k, v] of Object.entries(extra)) if (v !== null && v !== undefined) attrib[k] = v;
  return new Element("geom", attrib);
}

export const textureName = file => file.split("textures/")[1].split(".")[0];

/// (parent, element) pairs of `kind` under `root`.
export function getElements(root, kind, parent = null) {
  const out = parent !== null && root.tag === kind ? [[parent, root]] : [];
  for (const child of root.children) out.push(...getElements(child, kind, root));
  return out;
}

export function setGeomDimensions(sizes, positions, geoms, rotated = false) {
  if (rotated) {
    for (const side of Object.keys(sizes)) {
      if (side.includes("door") || side.includes("trim")) sizes[side] = [0, 2, 1].map(i => sizes[side][i]);
    }
  }
  for (const side of Object.keys(positions)) {
    for (const geom of geoms[side]) {
      if (geom === null) throw new Error(`Did not find geom: ${side}`);
      geom.set("pos", a2s(positions[side]));
      geom.set("size", a2s(sizes[side]));
    }
  }
}

const vec3 = scale => (typeof scale === "number" ? [scale, scale, scale] : scale.length === 1 ? [scale[0], scale[0], scale[0]] : [...scale]);

function scaleSize(value, scale, what) {
  if (value.length === 3) return mul(value, scale);
  if (value.length === 2) return mul(value, [mean(scale.slice(0, 2)), scale[2]]);
  if (value.length === 1) return [value[0] * mean(scale)];
  throw new Error(`Unsupported ${what} size dimensions`);
}

/// Shared extraction of an object body from an MJCF file (robosuite's MujocoXMLObject):
/// inline default classes, absolute asset paths, name the object body "main",
/// duplicate collision geometry as visual geometry, add joints and a site.
class XMLModel {
  constructor(file, name, {duplicateCollisionGeoms = true, joints = null} = {}) {
    this.name = name;
    this._name = name;
    this.naming_prefix = name + "_";
    this.file = file;
    this.root = xml(file);
    for (const tag of SECTIONS) {
      let element = this.root.find(tag);
      if (element === null) element = subElement(this.root, tag);
      this[tag] = element;
    }
    const defaults = {};
    for (const c of this.default.children) defaults[c.get("class")] = Object.fromEntries(c.children.map(e => [e.tag, e]));
    for (const element of this.root.iter()) {
      const cls = element.pop("class");
      if (cls !== null) {
        const settings = defaults[cls]?.[element.tag];
        if (settings) for (const [k, v] of Object.entries(settings.attrib)) if (element.get(k) === null) element.set(k, v);
      }
    }
    this.root.remove(this.default);
    this._obj = this.worldbody.find("./body/body[@name='object']");
    if (this._obj === null) throw new Error(`${file}: fixture XML has no object body`);
    this._obj.set("name", "main");
    const parents = new Map();
    for (const p of this._obj.iter()) for (const c of p.children) parents.set(c, p);
    this._obj.iter("geom").forEach((geom, i) => {
      const parent = parents.get(geom);
      if (![0, 1].includes(Number(geom.get("group")))) {
        parent.remove(geom);
        return;
      }
      geom.set("name", geom.get("name", `g${i}`));
      if (duplicateCollisionGeoms && [null, "0"].includes(geom.get("group"))) {
        const visual = geom.clone();
        visual.update({group: "1", conaffinity: "0", contype: "0", mass: "1e-8", name: geom.get("name") + "_visual"});
        parent.append(visual);
        geom.set("rgba", "0.5 0 0 1");
        geom.pop("material");
      }
    });
    if (joints === "default") joints = [{type: "free"}];
    (joints || []).forEach((joint, i) => subElement(this._obj, "joint", {name: `joint${i}`, ...joint}));
    subElement(this._obj, "site", {pos: "0 0 0", size: "0.002 0.002 0.002", rgba: "1 0 0 0", type: "sphere", group: "0", name: "default_site"});
  }

  // The source prefixes the extracted object first, then the complete XML.
  prefixNames() {
    for (const root of [this._obj, this.root]) {
      for (const element of root.iter()) {
        if (element.tag === "texture") continue;
        for (const key of NAMED_ATTRIBUTES) {
          const value = element.get(key);
          if (value !== null && !value.startsWith(this.naming_prefix) && !value.includes("tex")) {
            element.set(key, this.naming_prefix + value);
          }
        }
      }
    }
  }

  get_obj() {
    return this._obj;
  }
  set_pos(pos) {
    this._obj.set("pos", a2s(pos));
  }
  set_euler(euler) {
    this._obj.set("euler", a2s(euler));
  }
  get pos() {
    return s2a(this._obj.get("pos"));
  }
  get euler() {
    return s2a(this._obj.get("euler", "0 0 0"));
  }
  get rot() {
    return this.euler[2];
  }
  _get_elements_by_name(geomNames, bodyNames = null, jointNames = null) {
    const geoms = Object.fromEntries(geomNames.map(n =>
      [n, ["", "_visual"].map(suffix => findElements(this._obj, "geom", {name: `${this.name}_${n}${suffix}`}))]));
    const bodies = Object.fromEntries((bodyNames || []).map(n => [n, findElements(this._obj, "body", {name: `${this.name}_${n}`})]));
    const joints = Object.fromEntries((jointNames || []).map(n => [n, findElements(this._obj, "joint", {name: `${this.name}_${n}`})]));
    return [geoms, bodies, joints];
  }
  merge_assets(other) {
    for (const a of other.asset.children) {
      if (findElements(this.asset, a.tag, {name: a.get("name")}) === null) this.asset.append(a);
    }
  }

  // robosuite's scale_mjcf_model: positions and (box) sizes scale per axis.
  set_scale_robosuite(scale, obj = null) {
    obj = obj ?? this._obj;
    scale = vec3(scale);
    this._scale = scale;
    for (const geom of obj.iter("geom")) {
      if (geom.get("pos") !== null) geom.set("pos", a2s(mul(s2a(geom.get("pos")), scale)));
      if (geom.get("size") !== null) geom.set("size", a2s(scaleSize(s2a(geom.get("size")), scale, "geom")));
    }
    this.scaleMeshesSites(scale, obj, false);
  }

  // RoboCasa's ProcGenFixture scaling: geometry sizes follow their orientation and
  // slide joint ranges scale too.
  set_scale(scale) {
    scale = vec3(scale);
    this._scale = scale;
    for (const geom of this._obj.iter("geom")) {
      if (geom.get("pos") !== null) geom.set("pos", a2s(mul(s2a(geom.get("pos")), scale)));
      if (geom.get("size") === null) continue;
      const rotation = elementRotation(geom, s2a);
      let size = s2a(geom.get("size"));
      const inverse = inv3(rotation);
      if (size.length === 3) size = abs(matmul(inverse, mul(matmul(rotation, size), scale)));
      else if (size.length === 2) size = abs(matmul(inverse, mul(matmul(rotation, [size[0], ...size]), scale))).slice(1, 3);
      else throw new Error("Unsupported geom size dimensions");
      geom.set("size", a2s(size));
    }
    this.scaleMeshesSites(scale, this._obj, true);
  }

  scaleMeshesSites(scale, obj, joints) {
    for (const mesh of this.asset.findall("mesh")) mesh.set("scale", a2s(mul(s2a(mesh.get("scale", "1 1 1")), scale)));
    for (const element of obj.iter()) {
      if (element !== obj && element.tag === "body" && element.get("pos") !== null) {
        element.set("pos", a2s(mul(s2a(element.get("pos")), scale)));
      }
      if (element.tag === "joint") {
        if (element.get("pos") !== null) element.set("pos", a2s(mul(s2a(element.get("pos")), scale)));
        if (joints && element.get("type") === "slide") {
          const axis = s2a(element.get("axis", "0 0 1")).map((v, i) => [v, i]).filter(([v]) => v !== 0);
          if (!axis.length) throw new Error("Joint axis must be non-zero for slide joints");
          if (axis.length === 1) element.set("range", a2s(mul(s2a(element.get("range", "0 0")), Math.min(...scale))));
        }
      }
    }
    for (const site of this.worldbody.iter("site")) {
      if (site.get("pos") !== null) site.set("pos", a2s(mul(s2a(site.get("pos")), scale)));
      if (site.get("size") !== null) site.set("size", a2s(scaleSize(s2a(site.get("size")), scale, "site")));
    }
  }
}

/// A sub-object (cabinet panel, handle): robosuite scaling by default.
export class XMLObject extends XMLModel {
  constructor(file, name, {scale = null, duplicateCollisionGeoms = true, joints = null, robocasaScale = false} = {}) {
    super(file, name, {duplicateCollisionGeoms, joints});
    this._scale = scale;
    if (scale !== null) (robocasaScale ? this.set_scale(scale) : this.set_scale_robosuite(scale));
    this._contact_geoms = this._obj.iter("geom").filter(e => [null, "0"].includes(e.get("group"))).map(e => e.get("name"));
    this._visual_geoms = this._obj.iter("geom").filter(e => e.get("group") === "1").map(e => e.get("name"));
    this.prefixNames();
  }
}

/// RoboCasa's procedural fixture base (fixtures/fixture.py ProcGenFixture/Fixture):
/// an XML model with named regions (reg_* geoms) defining its size and origin.
export class ProcGenFixture extends XMLModel {
  constructor(file, name, {pos = null, scale = 1, size = null, max_size = null, placement = null,
                           duplicate_collision_geoms = true, rng = null, joints = null} = {}) {
    super(file, name, {duplicateCollisionGeoms: duplicate_collision_geoms, joints});
    if (scale !== null) this.set_scale(scale);
    this._contact_geoms = this._obj.iter("geom").filter(e => [null, "0"].includes(e.get("group"))).map(e => e.get("name"));
    this._visual_geoms = this._obj.iter("geom").filter(e => e.get("group") === "1").map(e => e.get("name"));
    this.prefixNames();
    if (pos !== null) this.set_pos(pos);
    this._add_init_elements();
    this._regions = {};
    for (const geom of this.worldbody.iter("geom")) {
      let gname = geom.get("name");
      if (gname === null) continue;
      gname = gname.split(this.naming_prefix)[1];
      if (gname === undefined || !gname.startsWith("reg_")) continue;
      const rgba = s2a(geom.get("rgba"));
      rgba[3] = 0;
      geom.set("rgba", a2s(rgba));
      let half = s2a(geom.get("size"));
      if (geom.get("type") === "cylinder") half = [half[0], half[0], half[1]];
      this._regions[gname.slice(4)] = {elem: geom};
      this.update_regions({[gname.slice(4)]: {pos: s2a(geom.get("pos")), halfsize: half}}, false);
    }
    if (size !== null) this.set_scale_from_size(size, max_size);
    this.size = [this.width, this.depth, this.height];
    const region = this._regions.main ?? this._regions.bbox;
    this.origin_offset = region === undefined ? [0, 0, 0] : [
      mean([region.p0[0], region.px[0]]), mean([region.p0[1], region.py[1]]), mean([region.p0[2], region.pz[2]])];
    this._placement = placement;
    this.rng = rng;
    this._joint_infos = {};
    this._joints = this._obj.iter("joint").map(j => j.get("name").replace(new RegExp("^" + escape(this.naming_prefix)), ""));
    for (const elem of this.worldbody.iter("joint")) {
      const jname = elem.get("name");
      if (jname !== null) this._joint_infos[jname] = elem.get("range") === null ? {} : {range: s2a(elem.get("range"))};
    }
  }

  _add_init_elements() {}

  document() {
    const root = new Element("mujoco", {model: this.name});
    subElement(root, "compiler", {angle: "radian"});
    root.append(this.asset.clone());
    subElement(root, "worldbody").append(this._obj.clone());
    return root;
  }

  _dimension(axis) {
    const r = this._regions.main ?? this._regions.bbox;
    return r === undefined ? null : r[["px", "py", "pz"][axis]][axis] - r.p0[axis];
  }
  get width() {
    return this._dimension(0);
  }
  get depth() {
    return this._dimension(1);
  }
  get height() {
    return this._dimension(2);
  }
  /// The main (or bbox) region's lower corner, relative to the fixture (RoboCasa Fixture).
  get bottom_offset() {
    const r = this._regions.main ?? this._regions.bbox;
    if (r === undefined) throw new Error(`${this.name} has no main or bbox region`);
    return r.p0;
  }
  /// The authored top site's position (robosuite MujocoXMLObject).
  get top_offset() {
    const site = this.worldbody.find(`./body/site[@name='${this.naming_prefix}top_site']`);
    return s2a(site.get("pos"));
  }
  get horizontal_radius() {
    const site = this.worldbody.find(`./body/site[@name='${this.naming_prefix}horizontal_radius_site']`);
    const [x, y] = s2a(site.get("pos"));
    return Math.hypot(x, y);
  }

  set_origin(origin) {
    this.set_pos(add(origin, matmul(rotZ(this.rot), this.origin_offset.map(x => -x))));
  }

  _remove_element(elem) {
    elem.update({rgba: "0 0 0 0", pos: "0 0 10", size: "0.01 0.01 0.01"});
  }

  update_regions(regions, updateElem = true) {
    for (const [rname, region] of Object.entries(regions)) {
      const [pos, half] = [region.pos, region.halfsize];
      if (updateElem) this._regions[rname].elem.update({pos: a2s(pos), size: a2s(half)});
      for (const [point, sign] of [["p0", [-1, -1, -1]], ["px", [1, -1, -1]], ["py", [-1, 1, -1]], ["pz", [-1, -1, 1]]]) {
        this._regions[rname][point] = add(pos, mul(sign, half));
      }
    }
  }

  set_scale_from_size(size, maxSize = null) {
    if (size.length !== 3) throw new Error("size must have 3 entries");
    const current = [this.width, this.depth, this.height];
    const scale = size.map((v, i) => (v === null ? null : v / current[i]));
    scale[0] = scale[0] || scale[2] || scale[1];
    scale[1] = scale[1] || scale[0] || scale[2];
    scale[2] = scale[2] || scale[0] || scale[1];
    let s = scale;
    if (maxSize !== null && maxSize !== undefined) {
      let adjustment = 1;
      for (let i = 0; i < 3; i++) if (maxSize[i] !== null) adjustment = Math.min(adjustment, maxSize[i] / (current[i] * s[i]));
      s = mul(s, adjustment);
    }
    this.set_scale(s);
    for (const region of Object.values(this._regions)) {
      for (const key of ["p0", "px", "py", "pz"]) if (region[key]) region[key] = mul(region[key], s);
    }
  }

  get_state() {
    return null;
  }
}

const escape = text => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

// ------------------------------------------------------------------ primitives

const SIDE_QUATERNIONS = {back: [-0.707, 0.707, 0, 0], front: [0, 0, 0.707, -0.707],
  left: [0.5, 0.5, -0.5, -0.5], right: [0.5, -0.5, -0.5, 0.5], floor: [0.707, 0, 0, 0.707]};

/// A procedural box, wall or floor (robosuite BoxObject as RoboCasa configures it).
export function buildPrimitive(kind, name, args) {
  args = deepcopy(args);
  const take = (key, fallback) => {
    if (!(key in args)) return fallback;
    const value = args[key];
    delete args[key];
    return value;
  };
  let position = take("pos", null);
  let size = take("size");
  let quaternion = kind !== "box" ? take("quat", null) : null;
  let texture, materialAttrs, textureAttrs, halfSize, published, originOffset, shared, prefix;
  let density = 1000, friction = [1, 0.005, 0.0001], solref = [0.02, 1], solimp = [0.9, 0.95, 0.001];
  if (kind === "box") {
    texture = take("texture", "textures/wood/dark_wood_parquet.png");
    materialAttrs = take("mat_attrib", {shininess: "0.1"});
    textureAttrs = take("tex_attrib", {type: "cube"});
    halfSize = size.map(x => x / 2);
    published = [...size];
    originOffset = [0, 0, 0];
    shared = true;
    prefix = "box";
  } else {
    let side;
    if (kind === "floor") {
      size = [size[1], size[0], size[2]];
      side = "floor";
      texture = take("texture", "textures/bricks/red_bricks.png");
      materialAttrs = take("mat_attrib", {texrepeat: "2 2", texuniform: "true", reflectance: "0.1", shininess: "0.1"});
    } else {
      side = take("wall_side", "back");
      texture = take("texture", "textures/bricks/white_bricks.png");
      materialAttrs = take("mat_attrib", {texrepeat: "3 3", reflectance: "0.1", shininess: "0.1", texuniform: "true"});
    }
    textureAttrs = take("tex_attrib", {type: "2d"});
    const backing = take("backing", false);
    const extended = take("backing_extended", [false, false]);
    const wallTh = take("default_wall_th", 0.02);
    const backingTh = take("default_backing_th", 0.1);
    take("enclosing_wall", false);
    if (backing) texture = "textures/flat/light_gray.png";
    if (!(side in SIDE_QUATERNIONS)) throw new Error(`Invalid wall side ${side}`);
    quaternion = SIDE_QUATERNIONS[side];
    size = [...size];
    position = [...position];
    if (side === "floor") {
      size[0] += wallTh * 2;
      size[1] += wallTh * 2;
      position[2] -= size[2];
      if (backing) position[2] -= wallTh * 2;
    } else {
      size[0] += wallTh * 2;
      const shift = !backing ? size[2] : size[2] + wallTh * 2;
      if (side === "left") position[0] -= shift;
      else if (side === "right") position[0] += shift;
      else if (side === "back") position[1] += shift;
      else if (side === "front") position[1] -= shift;
      if (backing) {
        size[1] += wallTh + backingTh;
        position[2] -= wallTh + backingTh;
        if (extended[0]) {
          size[0] += backingTh;
          if (side === "left" || side === "right") position[1] += backingTh;
          else position[0] -= backingTh;
        }
        if (extended[1]) {
          size[0] += backingTh;
          if (side === "left" || side === "right") position[1] -= backingTh;
          else position[0] += backingTh;
        }
      }
    }
    halfSize = [...size];
    published = [...size];
    originOffset = null;
    shared = false;
    prefix = "wall";
    take("rng", null);
    take("obj_type", "all");
    take("duplicate_collision_geoms", true);
    density = take("density", null) ?? 1000;
    const f = take("friction", null);
    friction = f === null ? [1, 0.005, 0.0001] : typeof f === "number" ? [f, 0.005, 0.0001] : f;
    take("rgba", null);
    solref = take("solref", null) ?? [0.02, 1];
    solimp = take("solimp", null) ?? [0.9, 0.95, 0.001];
    const rest = Object.keys(args).filter(k => !["size_max", "size_min"].includes(k));
    if (rest.length) throw new Error(`Unsupported BoxObject arguments: ${rest.sort().join(", ")}`);
  }
  const materialName = shared ? prefix + "_mat" : `${name}_${prefix}_mat`;
  const textureNameAttr = shared ? prefix : `${name}_${prefix}`;
  const assetElem = new Element("asset");
  subElement(assetElem, "texture", {...stringify(textureAttrs || {}), name: textureNameAttr, file: asset(texture)});
  subElement(assetElem, "material", {...stringify(materialAttrs || {}), name: materialName, texture: textureNameAttr});
  const body = new Element("body", {name: name + "_main", pos: "0 0 0"});
  const common = {type: "box", size: a2s(halfSize.map(Number)), pos: "0 0 0"};
  subElement(body, "geom", {...common, name: name + "_g0", group: "0", rgba: "0.5 0 0 1", density: str(density),
                            friction: a2s(friction), solref: a2s(solref), solimp: a2s(solimp)});
  subElement(body, "geom", {...common, name: name + "_g0_vis", conaffinity: "0", contype: "0", mass: "1e-8",
                            group: "1", material: materialName});
  subElement(body, "site", {name: name + "_default_site", pos: "0 0 0", size: "0.002 0.002 0.002", rgba: "1 0 0 1",
                            type: "sphere", group: "0"});
  if (position !== null) body.set("pos", a2s(position));
  if (quaternion !== null) body.set("quat", a2s(quaternion));
  return {name, kind, body, asset: assetElem, size: published, position, origin_offset: originOffset};
}

const stringify = values => Object.fromEntries(Object.entries(values).map(([k, v]) => [k, str(v)]));

export class Box {
  constructor({pos, size, name = "box", rng = null, ...kwargs}) {
    const primitive = buildPrimitive("box", name, {pos, size, ...kwargs});
    this._obj = primitive.body;
    this.asset = primitive.asset;
    this.name = name;
    this._name = name;
    this.naming_prefix = name + "_";
    this.size = size;
    this.pos = pos;
    this.origin_offset = [0, 0, 0];
    this.scale = 1;
    this._scale = null;
    this.rng = rng;
  }
  get_obj() {
    return this._obj;
  }
  set_pos(pos) {
    this.pos = pos;
    this._obj.set("pos", a2s(pos));
  }
  get rot() {
    return s2a(this._obj.get("euler", "0.0 0.0 0.0"))[2];
  }
}

export class Wall {
  static kind = "wall";
  constructor({name, pos, size, rng = null, ...kwargs}) {
    const kind = this.constructor.kind;
    this.wall_side = kind === "wall" ? kwargs.wall_side ?? "back" : "floor";
    this.enclosing_wall = kwargs.enclosing_wall ?? false;
    const primitive = buildPrimitive(kind, name, {pos, size, ...kwargs});
    this.name = name;
    this._name = name;
    this.naming_prefix = name + "_";
    this._obj = primitive.body;
    this.asset = primitive.asset;
    this.pos = primitive.position;
    this.size = primitive.size;
    this.rng = rng;
    this._scale = null;
  }
  get kind() {
    return this.constructor.kind;
  }
  get_obj() {
    return this._obj;
  }
  set_pos(pos) {
    this.pos = pos;
    this._obj.set("pos", a2s(pos));
  }
  get rot() {
    return s2a(this._obj.get("euler", "0.0 0.0 0.0"))[2];
  }
}

export class Floor extends Wall {
  static kind = "floor";
}

export {eye, sub};
