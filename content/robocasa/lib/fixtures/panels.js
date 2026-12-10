// Cabinet door panels and shelves (RoboCasa fixtures/cabinet_panels.py).
// Ported from RoboCasa (MIT); see LICENSE-ROBOCASA.
import {a2s, s2a} from "../et.js";
import {asset} from "../assets.js";
import {XMLObject, findElements, getElements, setGeomDimensions, textureName} from "../fixture.js";
import {range} from "../util.js";
import {BarHandle, BoxedHandle, KnobHandle, VisualMeshElongatedHandle, VisualMeshKnobHandle} from "./handles.js";

const pad3 = n => String(n).padStart(3, "0");
const handlePath = name => `fixtures/handles/${name}/model.xml`;

const KNOB_HANDLES = [16, 35, 36, 42, 51].map(i => `CabinetHandle${pad3(i)}`);

export const VISUAL_MESH_ELONGATED_HANDLE_REG = {
  ...Object.fromEntries(range(50).map(i => `CabinetHandle${pad3(i + 1)}`).filter(n => !KNOB_HANDLES.includes(n))
    .map(n => [n, handlePath(n)])),
  flat: handlePath("flat_handle"),
  irregularity: handlePath("irregularity_handle"),
  rectangular: handlePath("rectangular_handle"),
  protruding_rectangular: handlePath("protruding_rectangular_handle"),
};

export const VISUAL_MESH_KNOB_HANDLE_REG = Object.fromEntries(KNOB_HANDLES.map(n => [n, handlePath(n)]));

/// Sets a fixture part's texture (the `tex` texture and the `<name>_mat` material).
/// The texture name comes from the asset-relative path, as in the source.
export function setTexture(model, texture) {
  if (texture === null || texture === undefined) return;
  const element = findElements(model.root, "texture", {name: "tex"});
  let texName = textureName(texture);
  if (element.get("type") === "2d") texName += "_2d";
  element.set("name", texName);
  element.set("file", asset(texture));
  const material = findElements(model.root, "material", {name: `${model.name}_mat`});
  material.set("texture", texName);
}

/// Base class for cabinet panels (doors) attached to a cabinet body.
///
/// `size` is [w, d, h]; the handle (`handle_type`, `handle_config`) is placed at
/// `handle_hpos` (left/right/center) and `handle_vpos` (bottom/top/center).
/// Subclasses pass their own attributes as `params`, set before the panel is created.
export class CabinetPanel extends XMLObject {
  constructor({xml, size, name, handle_type = "bar", handle_config = null, handle_hpos = null, handle_vpos = null,
               texture = null, handle_hpercent = 0.825, handle_vpercent = 0.8, duplicate_collision_geoms = true,
               params = {}}) {
    super(xml, name, {duplicateCollisionGeoms: duplicate_collision_geoms});
    Object.assign(this, params);
    this.size = size;
    this.texture = texture;
    this.handle_type = handle_type;
    this.handle_config = handle_config;
    this.handle_hpos = handle_hpos;
    this.handle_vpos = handle_vpos;
    this.handle_hpercent = handle_hpercent;
    this.handle_vpercent = handle_vpercent;
    this._set_texture();
    this._create_panel();
    this._add_handle();
  }

  _set_texture() {
    setTexture(this, this.texture);
  }

  /// Creates the handle, positions it by handle_hpos/handle_vpos and attaches it to the panel body.
  _add_handle() {
    if (this.handle_type === null || this.handle_type === undefined) return;
    const config = {...(this.handle_config ?? {})};
    let HandleClass, vpad, hpad;
    if (this.handle_type === "bar") {
      [HandleClass, vpad, hpad] = [BarHandle, 0.2, 0.05];
    } else if (this.handle_type === "knob") {
      [HandleClass, vpad, hpad] = [KnobHandle, 0.05, 0.05];
    } else if (this.handle_type === "boxed") {
      [HandleClass, vpad, hpad] = [BoxedHandle, 0.2, 0.05];
    } else if (this.handle_type in VISUAL_MESH_ELONGATED_HANDLE_REG) {
      [HandleClass, vpad, hpad] = [VisualMeshElongatedHandle, 0.2, 0.05];
      config.xml = VISUAL_MESH_ELONGATED_HANDLE_REG[this.handle_type];
    } else if (this.handle_type in VISUAL_MESH_KNOB_HANDLE_REG) {
      [HandleClass, vpad, hpad] = [VisualMeshKnobHandle, 0.05, 0.05];
      config.xml = VISUAL_MESH_KNOB_HANDLE_REG[this.handle_type];
    } else {
      throw new Error(`Unsupported handle type ${this.handle_type}`);
    }
    const [panelW, panelH] = [this.size[0], this.size[2]];
    const handle = new HandleClass({...config, name: `${this.name}_handle`, panel_w: panelW, panel_h: panelH});
    const handleElem = handle.get_obj();
    const handleHeight = handle.length !== null && handle.length !== undefined && handle.orientation === "vertical"
      ? handle.length : 0.05;
    let handleZ, handleX;
    if (this.handle_vpos === "bottom") handleZ = (-(panelH / 2) + handleHeight / 2) * this.handle_vpercent;
    else if (this.handle_vpos === "top") handleZ = (panelH / 2 - handleHeight / 2) * this.handle_vpercent;
    else if (this.handle_vpos === "center") handleZ = 0.0;
    else throw new Error(`Unsupported handle vpos ${this.handle_vpos}`);
    if (this.handle_hpos === "left") handleX = -(panelW / 2) * this.handle_hpercent;
    else if (this.handle_hpos === "right") handleX = (panelW / 2) * this.handle_hpercent;
    else if (this.handle_hpos === "center") handleX = 0.0;
    else throw new Error(`Unsupported handle hpos ${this.handle_hpos}`);
    const depthOfs = handle._get_depth_ofs();
    let yOffset = depthOfs === null ? 0 : depthOfs - this.size[1] / 2;
    const regMain = findElements(this.root, "geom", {name: `${this.naming_prefix}reg_main`});
    if (regMain !== null) yOffset += s2a(regMain.get("pos"))[1];
    handleElem.set("pos", a2s([handleX, yOffset, handleZ]));
    this.merge_assets(handle);
    this.get_obj().append(handleElem);
  }
}

/// A simple flat panel.
export class SlabCabinetPanel extends CabinetPanel {
  constructor(kwargs) {
    super({...kwargs, xml: "fixtures/cabinets/cabinet_panels/slab.xml"});
  }

  _get_components() {
    return this._get_elements_by_name(["door"])[0];
  }

  _create_panel() {
    const [x, y, z] = this.size.map(d => d / 2);
    setGeomDimensions({door: [x, y, z]}, {door: [0, 0, 0]}, this._get_components(), true);
  }
}

/// Door and four trims of shaker-style panels (also used by raised and full-window panels).
function createShakerPanel(panel) {
  const [x, y, z] = panel.size.map(d => d / 2);
  const [trimTh, trimSize] = [panel.trim_th / 2, panel.trim_size / 2];
  const doorTh = y - trimTh;
  const doorY = trimTh / 2;
  const trimY = -doorTh / 2;
  const sizes = {
    door: [x - trimSize * 2, doorTh, z - trimSize * 2],
    trim_left: [trimSize, trimTh, z],
    trim_right: [trimSize, trimTh, z],
    trim_top: [x - 2 * trimSize, trimTh, trimSize],
    trim_bottom: [x - 2 * trimSize, trimTh, trimSize],
  };
  const positions = {
    door: [0, doorY, 0],
    trim_left: [-x + trimSize, trimY, 0],
    trim_right: [x - trimSize, trimY, 0],
    trim_top: [0, trimY, z - trimSize],
    trim_bottom: [0, trimY, -z + trimSize],
  };
  setGeomDimensions(sizes, positions, panel._get_components(), true);
}

/// A flat panel with a trim of depth `trim_th` and width `trim_size`.
export class ShakerCabinetPanel extends CabinetPanel {
  constructor({trim_th = 0.02, trim_size = 0.08, ...kwargs}) {
    super({...kwargs, xml: "fixtures/cabinets/cabinet_panels/shaker.xml", params: {trim_th, trim_size}});
  }

  _get_components() {
    return this._get_elements_by_name(["door", "trim_left", "trim_right", "trim_bottom", "trim_top"])[0];
  }

  _create_panel() {
    createShakerPanel(this);
  }
}

/// A shaker panel with a raised door portion, `raised_gap` from the trims.
export class RaisedCabinetPanel extends CabinetPanel {
  constructor({trim_th = 0.02, trim_size = 0.08, raised_gap = 0.01, ...kwargs}) {
    super({...kwargs, xml: "fixtures/cabinets/cabinet_panels/raised.xml", params: {trim_th, trim_size, raised_gap}});
  }

  _get_components() {
    return this._get_elements_by_name(["door", "door_raised", "trim_left", "trim_right", "trim_bottom", "trim_top"])[0];
  }

  _create_panel() {
    createShakerPanel(this);
    const [x, y, z] = this.size.map(d => d / 2);
    const [trimSize, trimTh] = [this.trim_size / 2, this.trim_th / 2];
    const raisedGap = this.raised_gap / 2;
    const sizes = {door_raised: [x - 2 * trimSize - 2 * raisedGap, trimTh, z - 2 * trimSize - 2 * raisedGap]};
    const positions = {door_raised: [0, -(y - trimTh) / 2, 0]};
    setGeomDimensions(sizes, positions, this._get_components(), true);
  }
}

/// A windowed door with trims around and two trims crossing the window.
export class DividedWindowCabinetPanel extends CabinetPanel {
  constructor({trim_th = 0.02, trim_size = 0.08, ...kwargs}) {
    super({...kwargs, xml: "fixtures/cabinets/cabinet_panels/divided_window.xml", params: {trim_th, trim_size}});
  }

  _get_components() {
    return this._get_elements_by_name(
      ["door", "trim_left", "trim_right", "trim_bottom", "trim_top", "horiz_trim", "vert_trim"])[0];
  }

  _create_panel() {
    const [x, y, z] = this.size.map(d => d / 2);
    const [trimTh, trimSize] = [this.trim_th / 2, this.trim_size / 2];
    const doorTh = y - trimTh;
    const doorY = trimTh / 2;
    const trimY = -doorTh / 2;
    const sizes = {
      door: [x - trimSize * 2, doorTh, z - trimSize * 2],
      trim_left: [trimSize, trimTh, z],
      trim_right: [trimSize, trimTh, z],
      trim_top: [x - 2 * trimSize, trimTh, trimSize],
      trim_bottom: [x - 2 * trimSize, trimTh, trimSize],
      vert_trim: [trimSize / 3.5, trimTh, z],
      horiz_trim: [x - 2 * trimSize, trimTh, trimSize / 3.5],
    };
    const positions = {
      door: [0, doorY, 0],
      trim_left: [-x + trimSize, trimY, 0],
      trim_right: [x - trimSize, trimY, 0],
      trim_top: [0, trimY, z - trimSize],
      trim_bottom: [0, trimY, -z + trimSize],
      vert_trim: [0, trimY, 0],
      horiz_trim: [0, trimY, 0],
    };
    setGeomDimensions(sizes, positions, this._get_components(), true);
  }
}

/// A windowed door with trims around; the window has the given `opacity`.
export class FullWindowedCabinetPanel extends CabinetPanel {
  constructor({trim_th = 0.02, trim_size = 0.08, opacity = 0.5, ...kwargs}) {
    super({...kwargs, xml: "fixtures/cabinets/cabinet_panels/full_window.xml", params: {trim_th, trim_size, opacity}});
  }

  _get_components() {
    return this._get_elements_by_name(["door", "trim_left", "trim_right", "trim_bottom", "trim_top"])[0];
  }

  _create_panel() {
    createShakerPanel(this);
    this._set_opacity();
  }

  _set_opacity() {
    const material = findElements(this.root, "material", {name: `${this.name}_transparent_material`});
    material.set("rgba", `1 1 1 ${this.opacity}`);
  }
}

/// A shelf: a flat box of `size` [w, d, h] whose geom sits at `pos` in its body.
export class CabinetShelf extends XMLObject {
  constructor({size, texture, name, pos = null}) {
    super("fixtures/cabinets/cabinet_panels/shelf.xml", name, {duplicateCollisionGeoms: true});
    this.size = [...size];
    this._shelf_pos = pos ?? [0, 0, 0];
    this._create_panel();
    this.texture = texture;
    setTexture(this, this.texture);
  }

  /// The shelf geom's position (the source's `pos` attribute; not the body position).
  get pos() {
    return this._shelf_pos;
  }

  _get_components() {
    return this._get_elements_by_name(["shelf"])[0];
  }

  _create_panel() {
    setGeomDimensions({shelf: this.size.map(d => d / 2)}, {shelf: this.pos}, this._get_components());
  }
}

/// A panel from a mesh model, scaled (robosuite-style) so its main region spans `size`.
export class VisualMeshPanel extends CabinetPanel {
  constructor(kwargs) {
    super({...kwargs, duplicate_collision_geoms: false});
    this._set_physics_params(1, {density: 0});
    this._set_physics_params(0, {density: 10});
  }

  _get_components() {
    return this._get_elements_by_name(["reg_main"])[0];
  }

  _create_panel() {
    const geoms = this._get_components();
    const size = s2a(geoms.reg_main[0].get("size"));
    const [x, y, z] = this.size.map(d => d / 2);
    this.set_scale_robosuite([x / size[0], y / size[1], z / size[2]]);
  }

  _set_physics_params(geomGroup, {solimp = [0.9, 0.95, 0.001, 0.5, 2], solref = [0.02, 1], density = 10,
                                  friction = [1, 0.005, 0.0001]} = {}) {
    for (const [, geom] of getElements(this._obj, "geom")) {
      if (Number(geom.get("group", "-1")) !== geomGroup) continue;
      geom.set("solref", a2s(solref));
      geom.set("solimp", a2s(solimp));
      geom.set("density", String(density));
      geom.set("friction", a2s(friction));
    }
  }
}
