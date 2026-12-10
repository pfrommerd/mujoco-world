// Procedural cabinets, drawers and shelves (RoboCasa fixtures/cabinets.py).
// Ported from RoboCasa (MIT); see LICENSE-ROBOCASA.
import {a2s, s2a, subElement} from "../et.js";
import {ProcGenFixture, newGeom, setGeomDimensions} from "../fixture.js";
import {add, div, sub, sum} from "../math.js";
import {deepcopy, range} from "../util.js";
import {
  CabinetShelf, DividedWindowCabinetPanel, FullWindowedCabinetPanel, RaisedCabinetPanel, setTexture,
  ShakerCabinetPanel, SlabCabinetPanel, VisualMeshPanel,
} from "./panels.js";

const pad3 = n => String(n).padStart(3, "0");
const panelPath = dir => `fixtures/cabinets/cabinet_panels/${dir}/model.xml`;

export const VISUAL_MESH_PANEL_PATH_REG = {
  ...Object.fromEntries(range(51).map(i => `CabinetDoorPanel${pad3(i + 1)}`).map(n => [n, panelPath(n)])),
  beige_slab: panelPath("beige_slab_door"),
  red_slab: panelPath("red_slab_door"),
  vertical_grain: panelPath("vertical_grain_door"),
  wood_slab: panelPath("wood_slab_door"),
};

/// The ProcGenFixture options among a fixture config's remaining keys (others are ignored).
function fixtureOptions({pos = null, scale = 1, max_size = null, placement = null, duplicate_collision_geoms = true,
                         rng = null, joints = null}) {
  return {pos, scale, max_size, placement, duplicate_collision_geoms, rng, joints};
}

/// Default shelf count of single and hinge cabinets by height.
function levelsForHeight(height) {
  if (height <= 0.6) return 1;
  if (height <= 0.8) return 2;
  if (height <= 1.5) return 3;
  if (height <= 2.0) return 4;
  return 5;
}

/// A procedurally sized cabinet built from primitive geoms.
///
/// `size` is [w, d, h]; `thickness` of the walls; `door_gap` is subtracted from door
/// width and height; `handle_type`/`handle_config` and `panel_type`/`panel_config`
/// configure the doors; `open_top` hides the top; `texture` is an asset path.
/// Subclasses pass their own attributes as `params`, set before `_create_cab` runs.
class Cabinet extends ProcGenFixture {
  constructor({xml, name, size, thickness = 0.03, door_gap = 0.003, handle_type = "bar", handle_config = null,
               panel_type = "raised", panel_config = null, open_top = false, texture = null, num_levels = 0,
               is_corner_cab = null, params = {}, ...kwargs}) {
    super(xml, name, fixtureOptions(kwargs));
    Object.assign(this, params);
    this.panel_type = panel_type;
    this.panel_config = panel_config ?? {};
    this.handle_type = handle_type;
    this.handle_config = handle_config ?? {};
    this.num_levels = num_levels;
    this._add_level_regions();
    this.thickness = thickness;
    this.door_gap = door_gap;
    this.size = [...size];
    this.texture = texture;
    this.is_corner_cab = is_corner_cab;
    this.geoms = null;
    this._create_cab();
    if (this.geoms !== null && "top" in this.geoms && open_top) {
      for (const elem of this.geoms.top) this._remove_element(elem);
    }
    this._set_texture();
  }

  get_reset_region_names() {
    return range(this.num_levels).map(i => `level${i}`);
  }

  /// Reset regions by name: {offset, size, height} relative to the fixture; regions
  /// whose bottom lies outside `z_range` (absolute height) are skipped.
  get_reset_regions(env = null, reset_region_names = null, z_range = [0.45, 1.5]) {
    const regions = {};
    for (const name of reset_region_names ?? this.get_reset_region_names()) {
      const reg = this._regions[name];
      if (reg === undefined) continue;
      const {p0, px, py, pz} = reg;
      if (z_range !== null) {
        const z = this.pos[2] + p0[2];
        if (z < z_range[0] || z > z_range[1]) continue;
      }
      regions[name] = {offset: [(p0[0] + px[0]) / 2, (p0[1] + py[1]) / 2, p0[2]], size: [px[0] - p0[0], py[1] - p0[1]],
                       height: pz[2] - p0[2]};
    }
    return regions;
  }

  /// The source's `_add_init_elements`: one region geom per level. It runs inside the
  /// ProcGenFixture constructor there, before regions are collected; here the level
  /// count is only known after it, so the regions are registered directly.
  _add_level_regions() {
    for (const i of range(this.num_levels)) {
      const region = `level${i}`;
      const geom = subElement(this._obj, "geom", {name: `${this.name}_reg_${region}`, type: "box", pos: a2s([0, 0, 0]),
        size: a2s([0.0001, 0.0001, 0.0001]), group: "1", conaffinity: "0", contype: "0", rgba: "0.0 1.0 0.0 0.0"});
      this._regions[region] = {elem: geom};
      this.update_regions({[region]: {pos: [0, 0, 0], halfsize: [0.0001, 0.0001, 0.0001]}}, false);
    }
  }

  _set_texture() {
    setTexture(this, this.texture);
  }

  _create_cab() {
    throw new Error("Not implemented");
  }

  /// Places a door panel of size [w, th, h] at `pos` in `parent_body`, with its handle at
  /// `handle_hpos`/`handle_vpos`.
  _add_door({w, h, th, pos, parent_body, handle_hpos, handle_vpos, door_name = "door"}) {
    const panelConfig = deepcopy(this.panel_config);
    let PanelClass;
    if (this.panel_type === "slab" || this.panel_type === null) {
      PanelClass = SlabCabinetPanel;
    } else if (this.panel_type === "shaker") {
      PanelClass = ShakerCabinetPanel;
    } else if (this.panel_type === "raised") {
      PanelClass = RaisedCabinetPanel;
    } else if (this.panel_type === "divided_window") {
      PanelClass = DividedWindowCabinetPanel;
    } else if (this.panel_type === "full_window") {
      PanelClass = FullWindowedCabinetPanel;
    } else if (this.panel_type in VISUAL_MESH_PANEL_PATH_REG) {
      PanelClass = VisualMeshPanel;
      panelConfig.xml = VISUAL_MESH_PANEL_PATH_REG[this.panel_type];
    } else if (this.panel_type === "no_panel") {
      return;
    } else {
      throw new Error(`Unsupported panel type ${this.panel_type}`);
    }
    const dg = this.door_gap;
    panelConfig.handle_hpos = handle_hpos;
    panelConfig.handle_vpos = handle_vpos;
    const door = new PanelClass({...panelConfig, size: [w - dg, th, h - dg], name: `${this.name}_${door_name}`,
                                 texture: this.texture, handle_type: this.handle_type, handle_config: this.handle_config});
    const doorElem = door.get_obj();
    const doorRegMain = door._get_components().reg_main;
    const regMainPos = doorRegMain === undefined ? [0, 0, 0] : s2a(doorRegMain[0].get("pos", "0 0 0"));
    doorElem.set("pos", a2s(sub(pos, regMainPos)));
    this.merge_assets(door);
    parent_body.append(doorElem);
  }

  /// Adds shelves (all but the bottom level) and sets the level reset regions.
  _add_levels(num_levels, upper_level_indent = 0.005) {
    const [x, y, z] = this.size.map(d => d / 2);
    const th = this.thickness / 2;
    const regions = {};
    const totalIntHeight = 2 * (z - th);
    for (const i of range(num_levels)) {
      const levelZ = -z + th + i * (totalIntHeight / num_levels);
      const indent = i === 0 ? 0 : upper_level_indent;
      const levelPos = [0, indent, levelZ];
      const levelHalf = [x - 2 * th, y - th * 2 - indent, th];
      if (i > 0) {
        const level = new CabinetShelf({pos: levelPos, size: levelHalf.map(v => v * 2), name: `${this.name}_level${i}`,
                                        texture: this.texture});
        this.merge_assets(level);
        this.get_obj().append(level.get_obj());
      }
      const regionPos = [levelPos[0], levelPos[1], -z + th + (i + 0.5) * (totalIntHeight / num_levels)];
      const regionHalf = [levelHalf[0], levelHalf[1], totalIntHeight / num_levels / 2 - th];
      regions[`level${i}`] = {pos: regionPos, halfsize: regionHalf};
    }
    this.update_regions(regions, true);
  }

  /// Full names of the door joints (with their ranges in `_joint_infos`).
  get door_joint_names() {
    return Object.keys(this._joint_infos).filter(name => name.toLowerCase().includes("door"));
  }

  get nat_lang() {
    return "cabinet";
  }
}

/// The exterior walls (top, bottom, back, left, right) shared by single/hinge cabinets and drawers.
function shellDimensions(x, y, z, th) {
  const sizes = {top: [x, y - th, th], bottom: [x, y - th, th], back: [x - 2 * th, th, z - 2 * th],
                 left: [th, y - th, z - 2 * th], right: [th, y - th, z - 2 * th]};
  const positions = {top: [0, th, z - th], bottom: [0, th, -z + th], back: [0, y - th, 0], left: [-x + th, th, 0],
                     right: [x - th, th, 0]};
  return [sizes, positions];
}

/// A cabinet with one door opening to the `orientation` side ("left" or "right").
export class SingleCabinet extends Cabinet {
  constructor({size, name = "single_cab", orientation = "right", num_levels = null, ...kwargs}) {
    if (!["left", "right"].includes(orientation)) throw new Error(`Invalid orientation ${orientation}`);
    if (num_levels === null) num_levels = levelsForHeight(size[2]);
    if (!(num_levels >= 1)) throw new Error("num_levels must be at least 1");
    super({...kwargs, name, xml: "fixtures/cabinets/cabinet_single.xml", size, num_levels,
           params: {orientation, cabinet_type: "single"}});
    this._joint_infos[this.door_joint_names[0]].range = orientation === "right" ? [0, 1.57] : [-1.57, 0];
  }

  _get_cab_components() {
    return this._get_elements_by_name(["top", "bottom", "back", "right", "left", "door"], ["hingedoor"], ["doorhinge"]);
  }

  _create_cab() {
    const [x, y, z] = this.size.map(d => d / 2);
    const th = this.thickness / 2;
    const [geoms, bodies, joints] = this._get_cab_components();
    this.geoms = geoms;
    const [sizes, positions] = shellDimensions(x, y, z, th);
    setGeomDimensions(sizes, positions, this.geoms, true);
    bodies.hingedoor.set("pos", a2s([0, 0, 0]));
    if (this.orientation === "right") {
      joints.doorhinge.set("pos", a2s([x - th, -y, 0]));
      joints.doorhinge.set("range", a2s([0, 1.57]));
    } else {
      joints.doorhinge.set("pos", a2s([-x + th, -y, 0]));
      joints.doorhinge.set("range", a2s([-1.57, 0]));
    }
    this._add_door({w: x * 2, h: z * 2, th: th * 2, pos: [0, -y + th, 0], parent_body: bodies.hingedoor,
                    handle_hpos: this.orientation === "left" ? "right" : "left",
                    handle_vpos: this.panel_config.handle_vpos ?? "bottom"});
    this._add_levels(this.num_levels, 0.005);
    this.update_regions({main: {pos: [0, 0, 0], halfsize: [x, y, z]}}, true);
  }

  get handle_name() {
    return `${this.name}_door_handle_handle`;
  }

  get door_name() {
    return `${this.name}_hingedoor`;
  }
}

/// A cabinet with two doors opening outwards.
export class HingeCabinet extends Cabinet {
  constructor({size, name = "hinge_cab", num_levels = null, ...kwargs}) {
    if (num_levels === null) num_levels = levelsForHeight(size[2]);
    if (!(num_levels >= 1)) throw new Error("num_levels must be at least 1");
    super({...kwargs, name, xml: "fixtures/cabinets/cabinet_hinge.xml", size, num_levels,
           params: {cabinet_type: "hinge"}});
  }

  _get_cab_components() {
    return this._get_elements_by_name(["top", "bottom", "back", "right", "left"], ["hingeleftdoor", "hingerightdoor"],
                                      ["leftdoorhinge", "rightdoorhinge"]);
  }

  _create_cab() {
    const [x, y, z] = this.size.map(d => d / 2);
    const th = this.thickness / 2;
    const [geoms, bodies, joints] = this._get_cab_components();
    this.geoms = geoms;
    bodies.hingeleftdoor.set("pos", a2s([0, 0, 0]));
    bodies.hingerightdoor.set("pos", a2s([0, 0, 0]));
    joints.leftdoorhinge.set("pos", a2s([-x + th, -y, 0]));
    joints.rightdoorhinge.set("pos", a2s([x - th, -y, 0]));
    const [sizes, positions] = shellDimensions(x, y, z, th);
    setGeomDimensions(sizes, positions, this.geoms, true);
    const doorX = {left: -x / 2, right: x / 2};
    const handleVpos = this.panel_config.handle_vpos ?? "bottom";
    for (const side of ["left", "right"]) {
      this._add_door({w: x, h: z * 2, th: th * 2, pos: [doorX[side], -y + th, 0], parent_body: bodies[`hinge${side}door`],
                      handle_hpos: side === "right" ? "left" : "right", handle_vpos: handleVpos,
                      door_name: `${side}_door`});
    }
    this._add_levels(this.num_levels, 0.005);
    this.update_regions({main: {pos: [0, 0, 0], halfsize: [x, y, z]}}, true);
  }

  get left_handle_name() {
    return `${this.name}_left_door_handle_handle`;
  }

  get right_handle_name() {
    return `${this.name}_right_door_handle_handle`;
  }
}

/// Open shelves with `num_levels` levels.
export class OpenCabinet extends Cabinet {
  constructor({name = "shelves", num_levels = 2, ...kwargs}) {
    super({...kwargs, xml: "fixtures/cabinets/cabinet_open.xml", name, num_levels});
  }

  _get_cab_components() {
    return this._get_elements_by_name(["top", "bottom"])[0];
  }

  /// Reset regions of shelf `shelf_level` (negative counts from the top), or of all
  /// shelves whose bottom lies within `z_range`.
  get_reset_regions(env = null, shelf_level = null, z_range = [0.45, 1.5]) {
    const regions = [];
    for (const [key, reg] of Object.entries(this._regions)) {
      const m = /^level(\d+)$/.exec(key);
      if (!m) continue;
      if (shelf_level === null && z_range !== null) {
        const z = this.pos[2] + reg.p0[2];
        if (z < z_range[0] || z > z_range[1]) continue;
      }
      regions.push([Number(m[1]), key, reg]);
    }
    if (!regions.length) throw new Error(`No 'levelX' regions found for '${this.name}' within z_range ${z_range}`);
    regions.sort((a, b) => a[0] - b[0]);
    const describe = ({p0, px, py, pz}) => ({offset: [(p0[0] + px[0]) / 2, (p0[1] + py[1]) / 2, p0[2]],
                                             size: [px[0] - p0[0], py[1] - p0[1]], height: pz[2] - p0[2]});
    if (shelf_level !== null) {
      const n = regions.length;
      const index = shelf_level >= 0 ? shelf_level : n + shelf_level;
      if (index < 0 || index >= n) throw new Error(`shelf_level ${shelf_level} out of range (0..${n - 1} or negative)`);
      const [, key, reg] = regions[index];
      return {[key]: describe(reg)};
    }
    return Object.fromEntries(regions.map(([, key, reg]) => [key, describe(reg)]));
  }

  _create_cab() {
    const [x, y, z] = this.size.map(d => d / 2);
    const th = this.thickness / 2;
    const regions = {main: {pos: [0, 0, 0], halfsize: [x, y, z]}};
    const totalIntHeight = 2 * (z - th);
    for (const i of range(this.num_levels)) {
      const levelPos = [0, 0, -z + th + i * (totalIntHeight / this.num_levels)];
      const levelHalf = [x, y, th];
      const level = new CabinetShelf({pos: levelPos, size: levelHalf.map(v => v * 2), name: `${this.name}_level${i}`,
                                      texture: this.texture});
      this.merge_assets(level);
      this.get_obj().append(level.get_obj());
      const regionPos = [0, 0, -z + th + (i + 0.5) * (totalIntHeight / this.num_levels)];
      const regionHalf = [x, y, totalIntHeight / this.num_levels / 2 - th];
      regions[`level${i}`] = {pos: regionPos, halfsize: regionHalf};
    }
    this.update_regions(regions, true);
  }

  get nat_lang() {
    return "shelves";
  }
}

/// A drawer: a cabinet shell with a sliding inner box; its handle is horizontal.
export class Drawer extends Cabinet {
  constructor({name = "drawer", handle_config = null, ...kwargs}) {
    handle_config = {...(handle_config ?? {}), orientation: "horizontal"};
    super({...kwargs, xml: "fixtures/cabinets/drawer.xml", name, handle_config, params: {cabinet_type: "drawer"}});
  }

  get_reset_region_names() {
    return ["int"];
  }

  _get_cab_components() {
    return this._get_elements_by_name(
      ["top", "bottom", "back", "right", "left", "inner_bottom", "inner_back", "inner_right", "inner_left"],
      ["inner_box"], ["slidejoint"]);
  }

  _create_cab() {
    const [x, y, z] = this.size.map(d => d / 2);
    const th = this.thickness / 2;
    const [geoms, bodies, joints] = this._get_cab_components();
    this.geoms = geoms;
    // Core cabinet housing, then the inner box.
    const ix = x - 2 * th - 0.001;
    const iy = y - 2 * th;
    const iz = z - 2 * th - 0.001;
    const [sizes, positions] = shellDimensions(x, y, z, th);
    Object.assign(sizes, {inner_bottom: [ix, iy, th], inner_back: [ix - 2 * th, th, iz - 2 * th],
                          inner_left: [th, iy, iz - 2 * th], inner_right: [th, iy, iz - 2 * th]});
    Object.assign(positions, {inner_bottom: [0, 0, -iz + th], inner_back: [0, iy - th, 0], inner_left: [-ix + th, 0, 0],
                              inner_right: [ix - th, 0, 0]});
    setGeomDimensions(sizes, positions, this.geoms, true);
    bodies.inner_box.set("pos", a2s([0, 0, 0]));
    joints.slidejoint.set("pos", a2s([0, -y, 0]));
    joints.slidejoint.set("range", a2s([-y * 2, 0]));
    this._add_door({w: x * 2, h: z * 2, th: th * 2, pos: [0, -y + th, 0], parent_body: bodies.inner_box,
                    handle_hpos: "center", handle_vpos: "center"});
    const intP0 = [-ix + 2 * th, -iy, -iz + 2 * th];
    const intP1 = [ix - 2 * th, iy - 2 * th, iz];
    this.update_regions({main: {pos: [0, 0, 0], halfsize: [x, y, z]},
                         int: {pos: div(add(intP0, intP1), 2), halfsize: div(sub(intP1, intP0), 2)}}, true);
  }

  get nat_lang() {
    return "drawer";
  }

  get handle_name() {
    return `${this.name}_door_handle_handle`;
  }

  /// The slide joint (the source's door state methods use the range [-0.55 * depth, 0]).
  get door_joint_names() {
    return Object.keys(this._joint_infos).filter(name => name.includes("slidejoint"));
  }
}

/// A panel door without a handle (unopenable stack members), optionally backed by a
/// solid box (`solid_body`).
export class PanelCabinet extends Cabinet {
  constructor({name = "panel_cab", solid_body = false, ...kwargs}) {
    super({...kwargs, xml: "fixtures/cabinets/panel.xml", name, handle_type: null,
           params: {cabinet_type: "panel", solid_body}});
  }

  _get_cab_components() {
    return this._get_elements_by_name([], [], []);
  }

  _create_cab() {
    const [x, y, z] = this.size.map(d => d / 2);
    const th = this.thickness / 2;
    if (this.solid_body) {
      const geomName = this._name + "_body";
      const [size, pos] = [[x, y - th, z], [0, th, 0]];
      this._obj.append(newGeom(geomName, "box", size, pos, 0, {density: 10, rgba: "0.5 0 0 1"}));
      this._obj.append(newGeom(geomName + "_visual", "box", size, pos, 1, {material: this._name + "_mat", density: 10,
                                                                         conaffinity: 0, contype: 0, mass: 1e-8}));
    }
    this._add_door({w: x * 2, h: z * 2, th: th * 2, pos: [0, -y + th, 0], parent_body: this.get_obj(),
                    handle_hpos: "center", handle_vpos: "center"});
  }
}

/// A cabinet hollowed out around `interior_obj` (a fixture), which it positions.
///
/// `size` [x, y, z] and/or `padding` [[-x, +x], [-y, +y], [-z, +z]] (wall thicknesses)
/// determine each other per axis; `interior_padding` adds to computed sizes.
export class HousingCabinet extends Cabinet {
  constructor({interior_obj, size = null, padding = null, interior_padding = null, name = "housing_cab", ...kwargs}) {
    if (size === null && padding === null) throw new Error("Must specify size or padding for housing cabinet");
    size = size === null ? [null, null, null] : [...size];
    padding = padding === null ? [[null, null], [null, null], [null, null]]
      : padding.map(p => (p === null ? [null, null] : [...p]));
    interior_padding = interior_padding ?? [null, null, null];
    for (const d of range(3)) {
      const p = padding[d];
      if (size[d] === null) {
        if (p[0] === null || p[1] === null) {
          throw new Error("If size is not specified for a dimension, both padding values must be");
        }
        size[d] = p[0] + p[1] + interior_obj.size[d];
        if (interior_padding[d] !== null) size[d] += interior_padding[d];
      } else if (p[0] === null && p[1] === null) {
        p[0] = p[1] = (size[d] - interior_obj.size[d]) / 2;
      } else if (p[0] === null) {
        p[0] = size[d] - interior_obj.size[d] - p[1];
      } else if (p[1] === null) {
        p[1] = size[d] - interior_obj.size[d] - p[0];
      } else if (size[d] !== p[0] + p[1] + interior_obj.size[d]) {
        throw new Error("Housing cabinet size does not match its padding and interior");
      }
      padding[d] = p.map(v => (Math.abs(v) > 1e-6 ? v : 0));
      if (size[d] < 0 || padding[d][1] < 0 || (d !== 1 && padding[d][0] < 0)) throw new Error("Negative cab size or padding");
    }
    super({...kwargs, xml: "fixtures/cabinets/cabinet_housing.xml", name, size,
           params: {cabinet_type: "housing", interior_obj: null, padding}});
    this.interior_obj = interior_obj;
    this._place_interior_obj();
  }

  /// Sets the position of the cabinet and the interior object.
  set_pos(pos) {
    super.set_pos(pos);
    if (this.interior_obj) this._place_interior_obj();
  }

  _place_interior_obj() {
    const origin = range(3).map(d => this.pos[d] + (this.padding[d][0] - this.padding[d][1]) / 2);
    this.interior_obj.set_origin(origin);
  }

  _create_cab() {
    const [x, y, z] = this.size.map(d => d / 2);
    const p = this.padding;
    const positions = {
      top: [0, -p[1][1] / 2, z - p[2][1] / 2],
      bottom: [0, -p[1][1] / 2, -z + p[2][0] / 2],
      back: [0, y - p[1][1] / 2, 0],
      left: [-x + p[0][0] / 2, -p[1][1] / 2, 0],
      right: [x - p[0][1] / 2, -p[1][1] / 2, 0],
    };
    const sizes = {
      top: [x, y - p[1][1] / 2, p[2][1] / 2],
      bottom: [x, y - p[1][1] / 2, p[2][0] / 2],
      back: [x, p[1][1] / 2, z],
      left: [p[0][0] / 2, y - p[1][1] / 2, z - sum(p[2]) / 2],
      right: [p[0][1] / 2, y - p[1][1] / 2, z - sum(p[2]) / 2],
    };
    for (const [geom, size] of Object.entries(sizes)) {
      if (!size.every(d => d > 0)) continue;
      const geomName = this._name + "_" + geom;
      this._obj.append(newGeom(geomName, "box", size, positions[geom], 0, {density: 10, rgba: "0.5 0 0 1"}));
      this._obj.append(newGeom(geomName + "_visual", "box", size, positions[geom], 1, {
        material: this._name + "_mat", density: 10, conaffinity: 0, contype: 0, mass: 1e-8}));
    }
    const intP0 = [-x + p[0][0], -y + p[1][0], -z + p[2][0]];
    const intP1 = [x - p[0][1], y - p[1][1], z - p[2][1]];
    this.update_regions({main: {pos: [0, 0, 0], halfsize: [x, y, z]},
                         int: {pos: div(add(intP0, intP1), 2), halfsize: div(sub(intP1, intP0), 2)}}, true);
  }
}
