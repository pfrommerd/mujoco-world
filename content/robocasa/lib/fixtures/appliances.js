// Model-based fixtures: appliances, sinks, fridges, accessories and wall accessories
// (RoboCasa fixtures/{hood,dish_rack,blender,...,accessories}.py). Only model
// construction is ported, plus pure helpers (joint names, reset regions); the
// env-driven state machines (update_state, set_*_state, buttons) are not.
// Ported from RoboCasa (MIT); see LICENSE-ROBOCASA.
import {s2a} from "../et.js";
import {NAMED_ATTRIBUTES, ProcGenFixture, findElements} from "../fixture.js";
import {mean} from "../math.js";

/// A fixture from a RoboCasa model directory (`.../model.xml` is implied).
class Fixture extends ProcGenFixture {
  constructor({xml, name, ...kwargs}) {
    if (!xml.endsWith(".xml")) xml = xml.replace(/\/+$/, "") + "/model.xml";
    super(xml, name, kwargs);
    // ProcGenFixture shares textures (and names containing "tex") as cabinets
    // do; ordinary fixtures prefix every named reference, so complete that here
    // and refresh the joint keys.
    for (const element of this.root.iter()) {
      for (const key of NAMED_ATTRIBUTES) {
        const value = element.get(key);
        if (value !== null && !value.startsWith(this.naming_prefix)) element.set(key, this.naming_prefix + value);
      }
    }
    this._joint_infos = {};
    for (const element of this.worldbody.iter("joint")) {
      const jname = element.get("name");
      if (jname !== null) this._joint_infos[jname] = element.get("range") === null ? {} : {range: s2a(element.get("range"))};
    }
  }

  get_reset_region_names() {
    return ["int"];
  }

  get nat_lang() {
    return this.name;
  }

  /// Reset regions by name: {offset, size, height} in the fixture frame, keeping
  /// regions whose bottom (in the world, at the fixture's position) is within z_range.
  get_reset_regions(env = null, {reset_region_names = null, z_range = [0.45, 1.5]} = {}) {
    const regions = {};
    for (const name of reset_region_names ?? this.get_reset_region_names()) {
      const reg = this._regions[name];
      if (reg === undefined) continue;
      if (z_range !== null) {
        const z = this.pos[2] + reg.p0[2];
        if (z < z_range[0] || z > z_range[1]) continue;
      }
      regions[name] = regionBounds(reg);
    }
    return regions;
  }
}

/// A region's reset bounds: the center of its bottom face, its xy size and height.
function regionBounds({p0, px, py, pz}) {
  return {offset: [mean([p0[0], px[0]]), mean([p0[1], py[1]]), p0[2]], size: [px[0] - p0[0], py[1] - p0[1]],
          height: pz[2] - p0[2]};
}

export class Hood extends Fixture {
  constructor({xml = "fixtures/hoods/basic_silver.xml", name = "hood", ...kwargs} = {}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
  }
  get nat_lang() {
    return "range hood";
  }
}

export class DishRack extends Fixture {
  constructor({xml = "fixtures/accessories/dish_racks/DishRack026", name = "dish_rack", ...kwargs} = {}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    this._rack_reg_names = Object.keys(this._regions).filter(r => r.startsWith("int_"));
  }
  get_reset_region_names() {
    return this._rack_reg_names;
  }
  get nat_lang() {
    return "dish rack";
  }
}

export class Blender extends Fixture {
  static BLENDER_LID_POS_THRESH = 0.04;

  constructor({xml, name = "blender", ...kwargs}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    this.lid_closed_pos = null;
    this.blender_lid = null;
  }
  /// The lid (a BlenderLid placed with the blender).
  add_auxiliary_fixture(auxiliary) {
    this.blender_lid = auxiliary;
  }
  get nat_lang() {
    return "blender";
  }
}

export class BlenderLid extends Fixture {
  constructor({xml, name = "blender_lid", has_free_joints = true, ...kwargs}) {
    const joints = has_free_joints ? [{type: "free", damping: "0.0005"}] : null;
    super({...kwargs, xml, name, duplicate_collision_geoms: false, joints});
  }
  get nat_lang() {
    return "blender lid";
  }
}

/// Joint names of a fixture's controls, keyed by control (prefixed names).
const jointNames = (fixture, joints) =>
  Object.fromEntries(Object.entries(joints).map(([key, joint]) => [key, fixture.naming_prefix + joint]));

export class StandMixer extends Fixture {
  constructor({xml = "fixtures/stand_mixers/StandMixer003", name = "stand_mixer", mirror_placement = false, ...kwargs} = {}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    this.mirror_placement = mirror_placement;
    this._joint_names = jointNames(this, {button_head_lock: "button_head_lock_joint", bowl: "bowl_joint",
                                          knob_speed: "knob_speed_joint", head: "head_joint"});
  }
  get_reset_region_names() {
    return ["bowl"];
  }
  get nat_lang() {
    return "stand mixer";
  }
}

export class ElectricKettle extends Fixture {
  constructor({xml = "fixtures/electric_kettles/ElectricKettle003", name = "electric_kettle", ...kwargs} = {}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    this._joint_names = jointNames(this, {lid: "lid_joint", switch: "switch_joint", lid_button: "button_lid_joint"});
  }
  get nat_lang() {
    return "electric kettle";
  }
}

export class Microwave extends Fixture {
  constructor({xml = "fixtures/microwaves/standard", name = "microwave", ...kwargs} = {}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
  }
  get door_joint_names() {
    return [`${this.name}_microjoint`];
  }
  get handle_name() {
    return `${this.name}_door_handle_main`;
  }
  get door_name() {
    return `${this.name}_door`;
  }
  get_reset_region_names() {
    return ["tray"];
  }
  get nat_lang() {
    return "microwave";
  }
}

export class CoffeeMachine extends Fixture {
  constructor({xml, name = "coffee_machine", ...kwargs}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    this._receptacle_pouring_site = this.worldbody.find(`./body/body/site[@name='${this.naming_prefix}receptacle_place_site']`);
    this._coffee_liquid_site_names = ["coffee_liquid_left", "coffee_liquid_right", "coffee_liquid"]
      .map(postfix => this.naming_prefix + postfix)
      .filter(site => this.worldbody.find(`./body/body/site[@name='${site}']`) !== null);
    this._start_button_names = [];
    for (const geom of this.worldbody.iter("geom")) {
      const gname = geom.get("name");
      if (gname === null) continue;
      const stripped = gname.slice(this.naming_prefix.length);
      if (stripped.includes("start_button")) this._start_button_names.push(stripped);
    }
    if (!this._start_button_names.length) throw new Error(`${name}: coffee machine has no start button`);
  }
  /// The region under the dispenser, for placing a mug.
  get_reset_regions() {
    return {bottom: {offset: s2a(this._receptacle_pouring_site.get("pos")), size: [0.01, 0.01]}};
  }
  get nat_lang() {
    return "coffee machine";
  }
}

export class Toaster extends Fixture {
  constructor({xml, name = "toaster", ...kwargs}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    const prefix = this.naming_prefix;
    this._slots = this.worldbody.iter("geom").map(g => g.get("name") ?? "").filter(n => n.endsWith("_floor"))
      .map(n => (n.startsWith(prefix) ? n.slice(prefix.length) : n).slice(0, -"_floor".length));
    this._slot_pairs = Array.from({length: Math.floor(this._slots.length / 2)}, (_, i) => i);
    this._floor_geoms = {};
    for (const slot of this._slots) {
      const geom = findElements(this.worldbody, "geom", {name: `${prefix}${slot}_floor`});
      if (geom !== null) this._floor_geoms[slot] = geom;
    }
    this._controls = {button: "button_cancel", knob: "knob_doneness", lever: "lever"};
    this._joint_names = {};
    const joints = this.worldbody.iter("joint").map(j => j.get("name") ?? "");
    for (const [ctrl, tag] of Object.entries(this._controls)) {
      const names = joints.filter(n => n.includes(tag)).sort();
      this._slot_pairs.forEach((pair, i) => {
        if (i < names.length) this._joint_names[`${ctrl}_${pair}`] = names[i];
      });
    }
  }
  get_reset_region_names() {
    return ["slotL", "slotR", "sideL_slotL", "sideL_slotR", "sideR_slotL", "sideR_slotR"];
  }
  /// Slot regions of one slot pair (0-N, or all) and side ("left"/"right", or both).
  get_reset_regions(env = null, {slot_pair = null, side = null, ...kwargs} = {}) {
    if (slot_pair !== null && !(Number.isInteger(slot_pair) && slot_pair >= 0 && slot_pair < this._slot_pairs.length)) {
      throw new Error(`Invalid slot_pair ${slot_pair}; must be null or an int in 0-${this._slot_pairs.length - 1}`);
    }
    if (side !== null && side !== "left" && side !== "right") throw new Error(`Invalid side ${side}; must be null, 'left' or 'right'`);
    let names = this.get_reset_region_names();
    if (slot_pair === 0) names = names.filter(r => r.includes("sideL") || ["slotL", "slotR"].includes(r));
    else if (slot_pair === 1) names = names.filter(r => r.includes("sideR"));
    else if (slot_pair !== null) names = [];
    if (side === "left") names = names.filter(r => r.includes("slotL"));
    else if (side === "right") names = names.filter(r => r.includes("slotR"));
    return super.get_reset_regions(env, {...kwargs, reset_region_names: names});
  }
  get nat_lang() {
    return "toaster";
  }
}

/// The lowest (level 0) or second-lowest (level 1, when present) of the regions
/// named `<kind><index>` for one of `kinds`: [index, name, region] or null.
function pickLevel(regions, kinds, level) {
  const found = [];
  for (const [key, reg] of Object.entries(regions)) {
    const m = new RegExp(`^(${kinds.join("|")})(\\d+)$`).exec(key);
    if (m) found.push([Number(m[2]), key, reg, m[1]]);
  }
  const byKind = kinds.map(kind => found.filter(f => f[3] === kind).sort((a, b) => a[0] - b[0]));
  for (const list of byKind) {
    if (list.length) return level === 1 && list.length > 1 ? list[1] : list[0];
  }
  return null;
}

export class ToasterOven extends Fixture {
  constructor({xml = "fixtures/toaster_ovens/ToasterOven055", name = "toaster_oven", ...kwargs} = {}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    this._joint_names = jointNames(this, {door: "door_joint", doneness: "knob_doneness_joint",
      function: "knob_function_joint", temperature: "knob_temp_joint", time: "knob_time_joint",
      rack: "rack0_joint", tray: "tray0_joint"});
  }
  get_reset_region_names() {
    return ["rack0", "rack1", "tray0", "tray1"];
  }
  /// One reset region at a rack level (0 bottom, 1 top if present), racks before
  /// trays; routes the rack/tray joint name to that level.
  get_reset_regions(env = null, {rack_level = 0} = {}) {
    const region = pickLevel(this._regions, ["rack", "tray"], rack_level);
    if (region === null) throw new Error(`No rack or tray reset regions found for ${this.name}`);
    const [level, key, reg, kind] = region;
    this._joint_names[kind] = `${this.naming_prefix}${kind}${level}_joint`;
    return {[key]: regionBounds(reg)};
  }
  get nat_lang() {
    return "toaster oven";
  }
}

export class Dishwasher extends Fixture {
  constructor({xml = "fixtures/dishwashers/Dishwasher031", name = "dishwasher", ...kwargs} = {}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    this._joint_names = jointNames(this, {door: "door_joint", rack: "rack1_joint"});
  }
  get_reset_region_names() {
    return ["rack0", "rack1"];
  }
  get nat_lang() {
    return "dishwasher";
  }
}

export class Oven extends Fixture {
  constructor({xml = "fixtures/ovens/Oven048", name = "oven", ...kwargs} = {}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    this._joint_names = jointNames(this, {door: "door_joint", timer: "knob_time_joint",
                                          temperature: "knob_temp_joint", rack: "rack0_joint"});
  }
  get_reset_region_names() {
    return ["rack0", "rack1"];
  }
  /// One reset region at a rack level (0 bottom, 1 top if present); routes the
  /// rack joint name to that level.
  get_reset_regions(env = null, {rack_level = 0} = {}) {
    const region = pickLevel(this._regions, ["rack"], rack_level);
    if (region === null) throw new Error(`No rack reset regions found for rack_level ${rack_level}`);
    const [level, key, reg] = region;
    this._joint_names.rack = `${this.naming_prefix}rack${level}_joint`;
    return {[key]: regionBounds(reg)};
  }
  get nat_lang() {
    return "oven";
  }
}

export const STOVE_LOCATIONS = ["rear_left", "rear_center", "rear_right", "front_left", "front_center", "front_right",
  "center", "left", "right"];

export class Stove extends Fixture {
  static STOVE_LOW_MIN = 0.35;
  static STOVE_HIGH_MIN = (80 * Math.PI) / 180;

  constructor({xml = "fixtures/stoves/basic_sleek_induc", name = "stove", stove_type = "standard", ...kwargs} = {}) {
    if (!["standard", "wide"].includes(stove_type)) throw new Error(`Invalid stove_type ${stove_type}`);
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    this.stove_type = stove_type;
    this._knob_joints = null;
    this._burner_sites = null;
  }
  /// Burner regions (place sites, else flame sites) by location.
  get_reset_regions(env = null, {locs = null} = {}) {
    const regions = {};
    for (const location of locs ?? STOVE_LOCATIONS) {
      const site = this._site(`burner_${location}_place_site`) ?? this._site(`burner_on_${location}`);
      if (site !== null) regions[location] = {offset: s2a(site.get("pos")), size: [0.1, 0.1]};
    }
    return regions;
  }
  _site(name) {
    return this.worldbody.find(`./body/body/site[@name='${this.naming_prefix}${name}']`);
  }
  /// Knob joint elements by burner location (null where absent).
  get knob_joints() {
    if (this._knob_joints === null) {
      this._knob_joints = Object.fromEntries(STOVE_LOCATIONS.map(loc =>
        [loc, this.worldbody.find(`./body/body/body/joint[@name='${this.naming_prefix}knob_${loc}_joint']`)]));
    }
    return this._knob_joints;
  }
  /// Flame site elements by burner location (null where absent).
  get burner_sites() {
    if (this._burner_sites === null) {
      this._burner_sites = Object.fromEntries(STOVE_LOCATIONS.map(loc => [loc, this._site(`burner_on_${loc}`)]));
    }
    return this._burner_sites;
  }
  get nat_lang() {
    return "stove";
  }
}

export class Stovetop extends Stove {
  constructor({xml = "fixtures/stoves/sleek_silver_top_gas", name = "stove", ...kwargs} = {}) {
    super({...kwargs, xml, name});
  }
}

class Fridge extends Fixture {
  constructor({xml = "fixtures/fridges/Refrigerator033", name = "fridge", ...kwargs} = {}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    this._fridge_door_joint_names = [];
    this._freezer_door_joint_names = [];
    this._drawer_joint_names = [];
    for (const joint of Object.keys(this._joint_infos)) {
      const stripped = joint.slice(this.name.length + 1);
      if (stripped.includes("door") && stripped.includes("fridge")) this._fridge_door_joint_names.push(joint);
      else if (stripped.includes("door") && stripped.includes("freezer")) this._freezer_door_joint_names.push(joint);
      else if (stripped.includes("drawer")) this._drawer_joint_names.push(joint);
    }
    this._fridge_reg_names = Object.keys(this._regions).filter(r => r.includes("fridge"));
    this._freezer_reg_names = Object.keys(this._regions).filter(r => r.includes("freezer"));
  }

  get_reset_region_names() {
    return [...this._fridge_reg_names, ...this._freezer_reg_names];
  }

  /// Shelf/drawer regions of a compartment ("fridge"/"freezer") ordered bottom to
  /// top; rack_index picks one (0 lowest, -1 highest, -2 second highest) and
  /// bypasses z_range. Shelves lower than 0.2 are skipped unless drawers are asked for.
  get_reset_regions(env = null, {compartment = "fridge", z_range = [0.5, 1.5], rack_index = null, reg_type = "shelf"} = {}) {
    if (!["fridge", "freezer"].includes(compartment)) throw new Error(`Invalid compartment ${compartment}`);
    if (typeof reg_type === "string") {
      if (!["shelf", "drawer"].includes(reg_type)) throw new Error(`Invalid reg_type ${reg_type}`);
      reg_type = [reg_type];
    }
    const names = this.get_reset_region_names().filter(r => r.includes(compartment) &&
      (r.includes("drawer") ? reg_type.includes("drawer") : reg_type.includes("shelf")));
    const regions = [];
    for (const name of names) {
      const reg = this._regions[name];
      if (reg === undefined) continue;
      const {p0, px, py, pz} = reg;
      if (pz[2] - p0[2] < 0.2 && !reg_type.includes("drawer")) continue;
      const z = this.pos[2] + p0[2];
      if (rack_index === null && (z < z_range[0] || z > z_range[1])) continue;
      regions.push([name, {offset: [mean([p0[0], px[0]]), mean([p0[1], py[1]]), p0[2]], size: [px[0] - p0[0], py[1] - p0[1]]}, z]);
    }
    regions.sort((a, b) => a[2] - b[2]);
    const pick = list => Object.fromEntries(list.map(([name, region]) => [name, region]));
    if (rack_index === null) return pick(regions);
    if (rack_index === -1) return pick(regions.slice(-1));
    if (rack_index === -2) return pick(regions.length > 1 ? [regions[regions.length - 2]] : regions.slice(-1));
    if (rack_index >= 0 && rack_index < regions.length) return pick([regions[rack_index]]);
    throw new Error(`rack_index ${rack_index} out of range for ${compartment} regions (${regions.length} available)`);
  }

  get nat_lang() {
    return "fridge";
  }
}

export class FridgeFrenchDoor extends Fridge {
  constructor({xml = "fixtures/fridges/Refrigerator064", ...kwargs} = {}) {
    super({...kwargs, xml});
  }
}

export class FridgeSideBySide extends Fridge {
  constructor({xml = "fixtures/fridges/Refrigerator031", ...kwargs} = {}) {
    super({...kwargs, xml});
  }
}

export class FridgeBottomFreezer extends Fridge {
  constructor({xml = "fixtures/fridges/Refrigerator060", ...kwargs} = {}) {
    super({...kwargs, xml});
  }
}

export class Sink extends Fixture {
  constructor({xml = "fixtures/sink.xml", name = "sink", ...kwargs} = {}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false});
    this._handle_joint = null;
    this._water_site = null;
    this._high_water_radius = null;
  }
  get_reset_region_names() {
    return ["basin", "basin_right", "basin_left"];
  }
  /// Basin regions; `side` ("left"/"right") selects one basin of a double sink.
  get_reset_regions(env = null, {side = null} = {}) {
    let names;
    if ("basin_left" in this._regions) {
      const chosen = typeof side === "string" ? side.toLowerCase() : null;
      names = chosen === "left" ? ["basin_left"] : chosen === "right" ? ["basin_right"] : ["basin_left", "basin_right"];
    } else if ("basin" in this._regions) {
      if (side !== null) throw new Error("Side selection is not supported: this sink has a single basin");
      names = ["basin"];
    } else {
      names = this.get_reset_region_names();
    }
    return super.get_reset_regions(env, {reset_region_names: names});
  }
  /// The faucet handle joint element.
  get handle_joint() {
    if (this._handle_joint === null) {
      this._handle_joint = this.worldbody.find(`./body/body/body/joint[@name='${this.naming_prefix}handle_joint']`);
    }
    return this._handle_joint;
  }
  /// The water flow site element.
  get water_site() {
    if (this._water_site === null) this._water_site = this.worldbody.find(`./body/body/body/site[@name='${this.naming_prefix}water']`);
    return this._water_site;
  }
  get high_water_radius() {
    if (this._high_water_radius === null) this._high_water_radius = s2a(this.water_site.get("size"))[0];
    return this._high_water_radius;
  }
  get nat_lang() {
    return "sink";
  }
}

/// Miscellaneous objects (fixed, or free-floating with has_free_joints).
export class Accessory extends Fixture {
  constructor({xml, name, has_free_joints = false, pos = null, is_clutter = false, ...kwargs}) {
    const joints = has_free_joints ? [{type: "free", damping: "0.0005"}] : null;
    super({...kwargs, xml, name, duplicate_collision_geoms: false, joints, pos});
    this.is_clutter = is_clutter;
  }
}

/// Objects attached to a wall (outlets, clocks, paintings, ...) or the floor:
/// placed `protrusion` out of the `attach_to` wall and turned to face the room.
export class WallAccessory extends Fixture {
  constructor({xml, name, pos, attach_to = null, protrusion = 0.02, ...kwargs}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false, pos});
    this.wall = attach_to;
    if (this.wall !== null) {
      if (protrusion !== null) {
        this.protrusion = protrusion;
      } else {
        this.protrusion = this.wall.wall_side === "floor" ? this.height / 2 : this.depth / 2;
        this.protrusion += this.wall.size[2];
      }
    } else {
      this.protrusion = null;
    }
    this._place_accessory();
  }

  _place_accessory() {
    if (this.wall === null) return;
    let [x, y, z] = this.pos;
    const side = this.wall.wall_side;
    if (side === "back") {
      y = this.wall.pos[1] - this.protrusion;
    } else if (side === "front") {
      this.set_euler([0, 0, this.rot + 3.1415]);
      y = this.wall.pos[1] + this.protrusion;
    } else if (side === "right") {
      x = this.wall.pos[0] - this.protrusion;
      this.set_euler([0, 0, this.rot - 1.5708]);
    } else if (side === "left") {
      x = this.wall.pos[0] + this.protrusion;
      this.set_euler([0, 0, this.rot + 1.5708]);
    } else if (side === "floor") {
      z = this.wall.pos[2] + this.protrusion;
    } else {
      throw new Error(`Invalid wall side ${side}`);
    }
    this.set_pos([x, y, z]);
  }
}

export class Stool extends WallAccessory {
  constructor({xml, name, pos, attach_to = null, protrusion = null, z_rot = null, ...kwargs}) {
    super({...kwargs, xml, name, pos, attach_to, protrusion});
    if (z_rot !== null) this.set_euler([0, 0, z_rot]);
  }
  get nat_lang() {
    return "stool";
  }
}
