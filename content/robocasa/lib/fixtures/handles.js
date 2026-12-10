// Handles attached to cabinet and drawer panels (RoboCasa fixtures/handles.py).
// Ported from RoboCasa (MIT); see LICENSE-ROBOCASA.
import {a2s, s2a} from "../et.js";
import {asset} from "../assets.js";
import {XMLObject, findElements, textureName} from "../fixture.js";

/// Base class for all handles attached to cabinet/drawer panels.
///
/// `orientation` is "vertical" or "horizontal" (drawers); `length` the handle length.
/// Subclasses pass their own attributes as `params`, which are set before
/// `_create_handle` runs (the source sets them before calling the base constructor).
export class Handle extends XMLObject {
  constructor({name, xml, panel_w, panel_h, texture = "textures/metals/bright_metal.png", orientation = "vertical",
               length = null, duplicate_collision_geoms = true, params = {}}) {
    super(xml, name, {duplicateCollisionGeoms: duplicate_collision_geoms, robocasaScale: true});
    Object.assign(this, params);
    this.length = length;
    this.orientation = orientation;
    this.texture = texture;
    this.panel_w = panel_w;
    this.panel_h = panel_h;
    this.side = null;
    this._create_handle();
    this._set_texture();
  }

  _get_depth_ofs() {
    return null;
  }

  /// The texture is shared between handles of one class (named after it).
  _set_texture() {
    const texture = findElements(this.root, "texture", {name: "tex"});
    const texName = `${this.constructor.name}_${textureName(this.texture)}`;
    texture.set("file", asset(this.texture));
    texture.set("name", texName);
    const material = findElements(this.root, "material", {name: `${this.name}_mat`});
    material.set("texture", texName);
  }

  /// Sets positions, sizes and (optionally) Euler angles of the named geoms and their visual copies.
  _set_geoms(positions, sizes, eulers = {}) {
    const [geoms] = this._get_components();
    for (const side of Object.keys(positions)) {
      for (const geom of geoms[side]) {
        if (geom === null) continue;
        geom.set("pos", a2s(positions[side]));
        geom.set("size", a2s(sizes[side]));
        if (eulers[side] !== undefined) geom.set("euler", a2s(eulers[side]));
      }
    }
  }
}

/// Swaps x and z of a position (connectors of horizontal handles).
const swapXZ = p => [p[2], p[1], p[0]];

/// A bar handle; `handle_pad` is the minimum gap between handle ends and panel edges.
export class BarHandle extends Handle {
  constructor({length = 0.24, handle_pad = 0.04, ...kwargs}) {
    super({...kwargs, xml: "fixtures/handles/bar_handle.xml", length, params: {handle_pad}});
  }

  _get_components() {
    return this._get_elements_by_name(["handle", "handle_connector_top", "handle_connector_bottom"], [], []);
  }

  _create_handle() {
    if (this.panel_h <= 0) throw new Error(`Invalid panel height: ${this.panel_h}`);
    if (this.length <= 0) throw new Error(`Invalid handle length: ${this.length}`);
    if (this.panel_h < this.length + 2 * this.handle_pad) {
      this.length = this.panel_h - 2 * this.handle_pad;
      if (this.length <= 0) {
        throw new Error(`Panel height ${this.panel_h} is too small for bar handles with padding ${this.handle_pad}`);
      }
    }
    const offset = (this.length / 2) * 0.6;
    const connLen = 0.05;
    const positions = {
      handle: [0, -connLen, 0],
      handle_connector_top: [0, -connLen / 2, offset],
      handle_connector_bottom: [0, -connLen / 2, -offset],
    };
    const sizes = {handle: [0.013, this.length / 2], handle_connector_top: [0.008, connLen / 2],
                   handle_connector_bottom: [0.008, connLen / 2]};
    const eulers = {};
    if (this.orientation === "horizontal") {
      positions.handle_connector_top = swapXZ(positions.handle_connector_top);
      positions.handle_connector_bottom = swapXZ(positions.handle_connector_bottom);
      eulers.handle = [0, 1.5708, 0];
    }
    this._set_geoms(positions, sizes, eulers);
  }
}

/// A boxed (rectangular bar) handle.
export class BoxedHandle extends Handle {
  constructor({length = 0.24, handle_pad = 0.04, ...kwargs}) {
    super({...kwargs, xml: "fixtures/handles/boxed_handle.xml", length, params: {handle_pad}});
  }

  _get_components() {
    return this._get_elements_by_name(["handle", "handle_connector_top", "handle_connector_bottom"], [], []);
  }

  _create_handle() {
    if (this.panel_h < this.length + 2 * this.handle_pad) this.length = this.panel_h - 2 * this.handle_pad;
    const connLen = 0.05;
    const connectorDepth = connLen / 2 - 0.01;
    const connectorZ = this.length / 2 - 0.01;
    const positions = {
      handle: [0, -connLen, 0],
      handle_connector_top: [0, -connLen / 2, connectorZ],
      handle_connector_bottom: [0, -connLen / 2, -connectorZ],
    };
    const sizes = {handle: [0.01, 0.01, this.length / 2], handle_connector_top: [0.01, 0.01, connectorDepth],
                   handle_connector_bottom: [0.01, 0.01, connectorDepth]};
    const eulers = {};
    if (this.orientation === "horizontal") {
      positions.handle_connector_top = swapXZ(positions.handle_connector_top);
      positions.handle_connector_bottom = swapXZ(positions.handle_connector_bottom);
      eulers.handle = [0, 1.5708, 0];
    }
    this._set_geoms(positions, sizes, eulers);
  }
}

/// A round knob.
export class KnobHandle extends Handle {
  constructor({handle_pad = 0.07, ...kwargs}) {
    super({...kwargs, xml: "fixtures/handles/knob_handle.xml", params: {handle_pad}});
  }

  _get_components() {
    return this._get_elements_by_name(["handle"], [], []);
  }

  _create_handle() {
    this._set_geoms({handle: [0, -0.017, 0]}, {handle: [0.015, 0.017]});
  }
}

/// The (half) size of a mesh handle's main region.
function regionSize(handle) {
  const [geoms] = handle._get_elements_by_name(["reg_main"], [], []);
  return s2a(geoms.reg_main[0].get("size"));
}

/// A mesh handle scaled to `half_size` (entries null keep the model's size) and the
/// clamped handle length.
export class VisualMeshElongatedHandle extends Handle {
  constructor({xml = "fixtures/handles/irregularity_handle/model.xml", name = "irregularity_handle", handle_pad = 0.04,
               half_size = null, length = 0.24, ...kwargs}) {
    // The source appends the length to the configured list in place; a copy gives the same sizes.
    half_size = half_size === null ? [null, null] : [...half_size];
    super({...kwargs, xml, name, length, duplicate_collision_geoms: false, params: {handle_pad, half_size}});
  }

  _create_handle() {
    if (this.panel_h < this.length + 2 * this.handle_pad) {
      this.length = this.panel_h - 2 * this.handle_pad;
      if (this.length <= 0) {
        throw new Error(`Panel height ${this.panel_h} is too small for bar handles with padding ${this.handle_pad}`);
      }
    }
    this.half_size.push(this.length / 2);
    const defaultSize = regionSize(this);
    this.half_size = defaultSize.map((d, i) => this.half_size[i] ?? d);
    this.set_scale(this.half_size.map((h, i) => h / defaultSize[i]));
    if (this.orientation === "horizontal") this._obj.set("euler", a2s([0, 1.5708, 0]));
  }

  _get_depth_ofs() {
    return -1 * (this.half_size[1] - 0.0025);
  }
}

/// A mesh knob scaled to `radius` and `depth`.
export class VisualMeshKnobHandle extends Handle {
  constructor({xml = "fixtures/handles/irregularity_handle/model.xml", name = "irregularity_handle", radius = 0.015,
               depth = 0.017, ...kwargs}) {
    super({...kwargs, xml, name, duplicate_collision_geoms: false, params: {radius, depth}});
  }

  _create_handle() {
    const halfSize = [this.radius, this.depth, this.radius];
    const defaultSize = regionSize(this);
    this.set_scale(halfSize.map((h, i) => h / defaultSize[i]));
  }

  _get_depth_ofs() {
    return -1 * (this.depth - 0.0025);
  }
}
