// Windows: procedural windows built from boxes (WindowProc) and model windows
// attached to a wall (Window), with the minimal robosuite generated objects they
// use (CustomMaterial, BoxObject, CompositeBodyObject).
// Ported from RoboCasa/robosuite (MIT); see LICENSE-ROBOCASA and LICENSE-ROBOSUITE.
import {Element, a2s, s2a, str, subElement} from "../et.js";
import {asset} from "../assets.js";
import {NAMED_ATTRIBUTES} from "../fixture.js";
import {WallAccessory} from "./appliances.js";

const strings = values => Object.fromEntries(Object.entries(values).map(([k, v]) => [k, str(v)]));

/// A texture and the material using it (only shared texture files).
export class CustomMaterial {
  constructor({texture, tex_name, mat_name, tex_attrib = null, mat_attrib = null, shared = false}) {
    if (typeof texture !== "string" || !texture.includes("/") || !shared) {
      throw new Error("Window materials require a shared texture file");
    }
    this.tex_attrib = strings({...(tex_attrib || {}), name: tex_name, file: texture});
    this.mat_attrib = strings({...(mat_attrib || {}), name: mat_name, texture: tex_name});
    this.shared = shared;
  }
}

/// A box body of half-extents `size`: a collision and a visual geom (or only the
/// visual one for obj_type "visual"), a free joint by default and a site.
export class BoxObject {
  constructor({name, size, material, obj_type = "all", joints = "default"}) {
    if (size.length !== 3) throw new Error("box size should have length 3");
    if (!["all", "visual"].includes(obj_type) || !["default", null].includes(joints)) {
      throw new Error("Unsupported window box mode");
    }
    this.name = name;
    this.size = [...size];
    this.asset = new Element("asset");
    subElement(this.asset, "texture", material.tex_attrib);
    subElement(this.asset, "material", material.mat_attrib);
    this._obj = new Element("body", {name: name + "_main", pos: "0 0 0"});
    const common = {type: "box", size: a2s(this.size), pos: "0 0 0"};
    if (obj_type === "all") {
      subElement(this._obj, "geom", {...common, name: name + "_g0", group: "0", rgba: "0.5 0 0 1", density: "1000",
                                     friction: "1 0.005 0.0001", solref: "0.02 1.0", solimp: "0.9 0.95 0.001"});
    }
    subElement(this._obj, "geom", {...common, name: name + "_g0_vis", conaffinity: "0", contype: "0", mass: "1e-8",
                                   group: "1", material: material.mat_attrib.name});
    if (joints === "default") subElement(this._obj, "joint", {type: "free", name: name + "_joint0"});
    subElement(this._obj, "site", {name: name + "_default_site", pos: "0 0 0", size: "0.002 0.002 0.002",
                                   rgba: "1 0 0 1", type: "sphere", group: "0"});
  }
  get_obj() {
    return this._obj;
  }
}

/// A fixed body of sub-objects at given positions/orientations, their names and
/// assets prefixed with this object's name.
export class CompositeBodyObject {
  /// Subclasses that must prepare their parts first call `_compose` themselves.
  constructor(name = null, objects = [], object_locations = [], object_quats = [], joints = null) {
    if (name !== null) this._compose(name, objects, object_locations, object_quats, joints);
  }

  _compose(name, objects, object_locations, object_quats, joints = null) {
    if (joints !== null) throw new Error("Window composite must be fixed");
    this.name = name;
    this.naming_prefix = name + "_";
    this.objects = [...objects];
    this.object_locations = object_locations.map(p => [...p]);
    this.object_quats = object_quats.map(q => (q === null ? null : [...q]));
    this.asset = new Element("asset");
    this._obj = new Element("body", {name: name + "_root", pos: "0 0 0"});
    subElement(this._obj, "site", {name: name + "_default_site", pos: "0 0 0", size: "0.002 0.002 0.002",
                                   rgba: "1 0 0 0", type: "sphere", group: "0"});
    this._top = this._bottom = this._horizontal = 0;
    this.objects.forEach((obj, i) => {
      const [pos, quat] = [this.object_locations[i], this.object_quats[i]];
      const child = obj.get_obj();
      for (const joint of child.findall("joint")) child.remove(joint);
      child.set("pos", a2s(pos));
      child.set("quat", a2s(quat === null ? [1, 0, 0, 0] : quat));
      this.merge_assets(obj);
      this._prefix(child);
      this._obj.append(child);
      this._top = Math.max(this._top, pos[2] + obj.size[2]);
      this._bottom = Math.min(this._bottom, pos[2] - obj.size[2]);
      this._horizontal = Math.max(this._horizontal, Math.max(pos[0], pos[1]) + Math.hypot(obj.size[0], obj.size[1]));
    });
    this._prefix(this.asset);
  }

  _prefix(root) {
    for (const element of root.iter()) {
      for (const key of NAMED_ATTRIBUTES) {
        const value = element.get(key);
        if (value !== null) element.set(key, this.naming_prefix + value);
      }
    }
  }

  get_obj() {
    return this._obj;
  }

  merge_assets(other) {
    for (const a of other.asset.children) {
      if (!this.asset.children.some(e => e.tag === a.tag && e.get("name") === a.get("name"))) this.asset.append(a);
    }
  }

  get top_offset() {
    return [0, 0, this._top];
  }
  get bottom_offset() {
    return [0, 0, this._bottom];
  }
  get horizontal_radius() {
    return this._horizontal;
  }
}

/// numpy.linspace(start, end, n).
function linspace(start, end, n) {
  if (n === 1) return [start];
  const step = (end - start) / (n - 1);
  return Array.from({length: n}, (_, i) => (i === n - 1 ? end : start + i * step));
}

/// Procedural window(s) side by side: trim around each glass pane and one backing
/// pane (`size` covers all `num_windows` windows along x).
class WindowProcBase extends CompositeBodyObject {
  constructor({name, size, pos = null, quat = null, window_bak = "textures/others/bk7.png",
               texture = "textures/flat/white.png", trim_th = 0.02, trim_size = 0.015, num_windows = 1, rng = null,
               ...kwargs}) {
    super();
    this._init_options(kwargs);
    this.size = size;
    this.origin_offset = [0, 0, 0];
    this.window_size = [size[0] / num_windows, size[1], size[2]];
    this.texture = asset(texture);
    this.window_bak = asset(window_bak);
    this.num_windows = num_windows;
    this.pos = pos ?? [0, 0, 0];
    const tex_attrib = {type: "2d"};
    this.quats = [];
    this.trim_size = trim_size;
    this.trim_th = trim_th;
    const trim_mat_attrib = {texrepeat: "4 4", specular: "0.1", shininess: "0.1", texuniform: "true"};
    const mat_attrib = {texrepeat: "1 1", specular: "0.1", shininess: "0.1", texuniform: "true"};
    this.trim_mat = new CustomMaterial({texture: this.texture, tex_name: "panel_tex", mat_name: "panel_mat",
                                        tex_attrib, mat_attrib: trim_mat_attrib, shared: true});
    this.window_mat = new CustomMaterial({texture: this.window_bak, tex_name: "blurred_bak", mat_name: "window_mat",
                                          tex_attrib, mat_attrib, shared: true});
    this.center = [0, 0, 0];
    this.scale = 1.0;
    this.create_window();
    this._compose(name, this.objects, this.positions, this.quats, null);
    this.rng = rng;
  }

  /// Subclass options that create_window needs (JS cannot set fields before super()).
  _init_options(kwargs) {}

  /// The trims and glass of each window, then the backing pane, as in the
  /// cabinet panel builders.
  create_window() {
    const [x, y, z] = this.window_size.map(v => v / 2);
    const [trim, th] = [this.trim_size, this.trim_th];
    const doorTh = y - th;
    const sizes = [];
    const names = [];
    for (let i = 0; i < this.num_windows; i++) {
      sizes.push([trim, th, z], [trim, th, z], [x - 2 * trim, th, trim], [x - 2 * trim, th, trim], [trim / 2, th, z],
                 [x - 2 * trim, th, trim / 2]);
    }
    for (let i = 0; i < this.num_windows; i++) {
      for (const base of ["trim_left", "trim_right", "trim_top", "trim_bottom", "vert_trim", "horiz_trim"]) names.push(`${base}_${i}`);
    }
    sizes.push([x * this.num_windows, z, doorTh]);
    names.push("door");
    const positions = [];
    for (const offset of this._get_window_offsets()) {
      positions.push([-x + trim + offset, -0.0045, 0], [x - trim + offset, -0.0045, 0], [offset, -0.0045, z - trim],
                     [offset, -0.0045, -z + trim], [offset, -0.0045, 0], [offset, -0.0045, 0]);
    }
    positions.push([0, 0, 0]);
    this.objects = names.map((objName, i) => new BoxObject({name: objName, size: sizes[i],
      material: objName.includes("door") ? this.window_mat : this.trim_mat}));
    this.positions = positions;
    this.quats = [...new Array(this.objects.length - 1).fill(null), [0, 0, 0.7071081, 0.7071055]];
  }

  /// x offsets of the individual windows.
  _get_window_offsets() {
    const x = this.window_size[0] / 2;
    return linspace(-this.size[0] / 2 + x, this.size[0] / 2 - x, this.num_windows);
  }

  set_pos(pos) {
    this.pos = pos;
    this._obj.set("pos", a2s(pos));
  }

  get nat_lang() {
    return "windows";
  }

  get rot() {
    return s2a(this._obj.get("euler", "0.0 0.0 0.0"))[2];
  }
}

/// A procedural window with a frame of width `frame_width` around it.
export class WindowProc extends WindowProcBase {
  _init_options({frame_width = 0.05}) {
    this.frame_width = frame_width;
  }

  create_window() {
    const fw = this.frame_width;
    this.window_size = [(this.size[0] - fw) / this.num_windows, this.size[1], this.size[2] - fw];
    super.create_window();
    const [, y, z] = this.window_size.map(v => v / 2);
    const sizes = [[this.size[0] / 2, y, fw / 4], [this.size[0] / 2, y, fw / 4], [fw / 4, y, z], [fw / 4, y, z]];
    const names = ["frame_top", "frame_bot", "frame_right", "frame_left"];
    const val = (this.size[0] - fw) / 2;
    const framePositions = [[0, 0.00145, z + fw / 4], [0, 0.00145, -z - fw / 4], [val + fw / 4, 0.00145, 0],
                            [-val - fw / 4, 0.00145, 0]];
    this.positions.push(...framePositions);
    this.quats.push(...framePositions.map(() => null));
    names.forEach((objName, i) => this.objects.push(new BoxObject({name: objName, size: sizes[i], material: this.trim_mat})));
  }

  /// x offsets of the individual windows inside the frame.
  _get_window_offsets() {
    const x = this.window_size[0] / 2;
    return linspace((this.frame_width - this.size[0]) / 2 + x, (this.size[0] - this.frame_width) / 2 - x, this.num_windows);
  }
}

/// A model window on a wall, with a background pane behind the glass unless
/// exclude_background.
export class Window extends WallAccessory {
  constructor({xml = "fixtures/windows/top_hang_window/model.xml", name = "window", window_bkg = "textures/flat/white.png",
               attach_to = null, exclude_background = false, ...kwargs} = {}) {
    super({...kwargs, xml, name, attach_to, protrusion: null});
    this.window_bkg = asset(window_bkg);
    if (!exclude_background) this._add_background();
  }

  _add_background() {
    const tex_attrib = {type: "2d"};
    const mat_attrib = {texrepeat: "1 1", specular: "0.1", shininess: "0.1", texuniform: "true"};
    this.window_mat = new CustomMaterial({texture: this.window_bkg, tex_name: "window_bkg", mat_name: "window_mat",
                                          tex_attrib, mat_attrib, shared: true});
    // Slightly smaller than the window so the background does not show around it.
    const half = this.size.map(v => v / 2);
    const [x, y, z] = [half[0] * 0.95, 0.0005, half[2] * 0.95];
    const background = new BoxObject({name: `${this.name}_window_background`, size: [x, z, y], material: this.window_mat,
                                      obj_type: "visual", joints: null});
    const pos = s2a(this._regions.main.elem.get("pos"));
    pos[1] += (half[1] - 0.001) * 0.95;
    const body = background.get_obj();
    body.set("pos", a2s(pos));
    body.set("quat", a2s([0.7071055, 0.7071081, 0, 0]));
    this.merge_assets(background);
    this._obj.append(body);
  }

  get nat_lang() {
    return "window";
  }
}
