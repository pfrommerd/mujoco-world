// Procedural counters, optionally with an opening around an interior fixture
// such as a sink (RoboCasa fixtures/counter.py, MIT; see LICENSE-ROBOCASA).
import {a2s} from "../et.js";
import {asset} from "../assets.js";
import {ProcGenFixture, findElements, newGeom, textureName} from "../fixture.js";
import {add, div, sub} from "../math.js";

const SIDES = ["left", "right", "front", "back"];
const clip = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

export class Counter extends ProcGenFixture {
  constructor({name = "counter", size = [0.72, 0.6, 0.6], overhang = 0, top_texture = null, top_thickness = 0.03,
               half_top = [false, false], base_texture = null, base_color = null, base_opening = [false, false],
               hollow = [false, true], interior_obj = null, obj_y_percent = 0.5, obj_x_percent = 0.5,
               island_only = false, collision_rng = null, ...kwargs}) {
    const hasOpening = interior_obj !== null && interior_obj !== undefined;
    const file = hasOpening ? "fixtures/counters/counter_with_opening/model.xml" : "fixtures/counters/counter/model.xml";
    super(file, name, {...kwargs, size: null});
    this.collision_rng = collision_rng;
    this.has_opening = hasOpening;
    this.interior_obj = null;
    this._size = [...size];
    this.size = this._size;
    this.th = top_thickness;
    this.overhang = overhang;
    this.half_top = half_top;
    this.island_only = island_only;
    if (hollow.length !== 2) throw new Error("hollow must have two entries");
    this.hollow = hollow;
    if (base_opening.length !== 2 || base_opening.filter(Boolean).length > 1) {
      throw new Error(`Invalid value for base_opening: ${base_opening}`);
    }
    this.base_opening = base_opening;
    if (base_opening.filter(Boolean).length === 1) this.hollow = [false, false];
    if (!hasOpening) {
      this._make_counter();
    } else {
      if (typeof interior_obj === "string") throw new Error("Sink must be initialized before CounterSink");
      this.interior_obj = interior_obj;
      this.obj_x_percent = obj_x_percent;
      this.obj_y_percent = obj_y_percent;
      this._make_counter_with_opening(this._place_interior_obj());
    }
    this._set_texture(top_texture, base_texture, base_color);
    const [x, y, z] = div(this.size, 2);
    const p0 = [-x, -y + this.overhang, -z];
    const p1 = [x, y, z];
    this.update_regions({main: {pos: div(add(p0, p1), 2), halfsize: div(sub(p1, p0), 2)}}, true);
  }

  // The template's regions size the fixture until the counter's own size is set.
  get width() {
    return this._size ? this._size[0] : super.width;
  }
  get depth() {
    return this._size ? this._size[1] : super.depth;
  }
  get height() {
    return this._size ? this._size[2] : super.height;
  }

  // A debug color for collision geometry (randomized in RoboCasa).
  _collisionRgba() {
    const rng = this.collision_rng ?? this.rng;
    const rgb = rng ? [rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0, 1)] : [0.5, 0.5, 0.5];
    return a2s([...rgb, 0.5]);
  }

  _set_texture(topTexture, baseTexture, baseColor) {
    this.top_texture = topTexture;
    this.base_texture = baseTexture;
    let texture = findElements(this.root, "texture", {name: "tex_top_2d"});
    let texName = textureName(topTexture) + "_2d";
    texture.set("name", texName);
    texture.set("file", asset(topTexture));
    findElements(this.root, "material", {name: `${this.name}_counter_top`}).set("texture", texName);
    texture = findElements(this.root, "texture", {name: "tex_base"});
    texName = textureName(baseTexture);
    texture.set("name", texName);
    texture.set("file", asset(baseTexture));
    findElements(this.root, "material", {name: `${this.name}_counter_base`}).set("texture", texName);
    const prefix = this.name !== "counter" ? this.naming_prefix : "";
    if (baseColor !== null && baseColor !== undefined) {
      this.base_color = baseColor;
      const material = findElements(this.root, "material", {name: prefix + "counter_base"});
      if (this.base_color.length === 3) this.base_color.push(1);
      material.set("rgba", a2s(this.base_color));
    }
  }

  _geoms(names) {
    const geoms = {};
    for (const n of names) {
      geoms[n] = ["", "_visual"].map(postfix => findElements(this._obj, "geom", {name: `${this.name}_${n}${postfix}`}));
    }
    return geoms;
  }

  _get_counter_geoms() {
    const names = SIDES.map(s => "base_" + s);
    names.push(...(this.has_opening ? SIDES.map(s => "top_" + s) : ["top"]));
    return this._geoms(names);
  }

  /// Sets the interior fixture's origin; returns the paddings [left, right, front, back]
  /// between the counter's edges and the fixture (plus a gap).
  _place_interior_obj() {
    let [xp, yp] = [this.obj_x_percent, this.obj_y_percent];
    const depthPadding = this.overhang + 0.015;
    const top = [this.size[0], this.size[1] - depthPadding, this.size[2]];
    const gap = 0.02;
    const obj = this.interior_obj;
    const maxX = (top[0] - gap - obj.width / 2) / top[0];
    xp = clip(xp, 1 - maxX, maxX);
    const maxY = (top[1] - gap - obj.depth / 2) / top[1];
    yp = clip(yp, 1 - maxY, maxY);
    const pos = this.pos;
    obj.set_origin([pos[0] + (xp - 0.5) * top[0], pos[1] + depthPadding / 2 + (yp - 0.5) * top[1],
                    pos[2] + top[2] / 2 - obj.height / 2]);
    return [xp * top[0] - obj.width / 2, (1 - xp) * top[0] - obj.width / 2,
            yp * top[1] - obj.depth / 2 + depthPadding, (1 - yp) * top[1] - obj.depth / 2];
  }

  /// Splits a top of `size` at `pos` into chunks of at most `chunk` along x.
  _get_chunks(pos, size, chunk = 0.5) {
    const xs = new Array(Math.ceil(size[0] / chunk)).fill(chunk);
    xs[xs.length - 1] = size[0] - xs.slice(0, -1).reduce((a, b) => a + b, 0);
    const sizes = xs.map(x => [x, size[1], size[2]]);
    const left = pos[0] - size[0] / 2;
    const positions = xs.map((x, i) => [left + xs.slice(0, Math.max(0, i)).reduce((a, b) => a + b, 0) + x / 2, pos[1], pos[2]]);
    return [positions, sizes];
  }

  _addTop(geomName, pos, size, rgba, regionName) {
    this._obj.append(newGeom(geomName + "_visual", "box", div(size, 2), pos, 1,
      {material: this._name + "_counter_top", density: 10, conaffinity: 0, contype: 0, mass: 1e-8}));
    this._visual_geoms.push(`${regionName}_visual`);
    const [positions, sizes] = this._get_chunks(pos, size, 0.5);
    sizes.forEach((s, i) => {
      this._obj.append(newGeom(`${geomName}_${i}`, "box", div(s, 2), positions[i], 0, {density: 10, rgba}));
      this._contact_geoms.push(`${regionName}_${i}`);
    });
  }

  _setBase(geoms, sizes, positions) {
    const open = this.base_opening.filter(Boolean).length;
    const hollow = this.hollow.filter(Boolean).length;
    for (const side of SIDES) {
      for (const elem of geoms["base_" + side]) {
        if ((side === "front" && this.hollow[1]) || (side === "back" && this.hollow[0]) || (open === 0 && hollow > 0)) {
          this._remove_element(elem);
        } else {
          elem.set("pos", a2s(positions[side]));
          elem.set("size", a2s(sizes[side]));
        }
      }
    }
  }

  /// A contiguous counter: a top (full or half width) and possibly a base.
  _make_counter() {
    const [w, d, h] = this.size;
    const th = this.th;
    const geoms = this._geoms(SIDES.map(s => "base_" + s));
    if (this.half_top.filter(Boolean).length >= 2) throw new Error("half_top may extend one side");
    let pos, size;
    if (!this.half_top.some(Boolean)) {
      pos = [0, 0, h / 2 - th / 2];
      size = [w, d, th];
    } else {
      size = [w / 2, d, th];
      pos = [this.half_top[1] ? w / 4 : -w / 4, 0, h / 2 - th / 2];
    }
    this._addTop(this._name + "_top", pos, size, this._collisionRgba(), "top");
    const [baseSize, basePos] = this._get_base_dimensions();
    this._setBase(geoms, baseSize, basePos);
  }

  /// A counter around an interior fixture: tops and base walls on each side.
  _make_counter_with_opening(padding) {
    const [w, d, h] = this.size;
    const th = this.th;
    const obj = this.interior_obj;
    const sideTh = this.base_opening.filter(Boolean).length === 1 ? 0.2 : 0.0002;
    const [left, right, front, back] = padding;
    if (front < this.overhang) {
      throw new Error(`Overhang value is too large, must be lower than front padding (${front.toFixed(2)})`);
    }
    const topSize = {back: [obj.width, back, h - th], front: [obj.width, front - this.overhang, h - th],
                     left: [left, d - this.overhang, h - th], right: [right, d - this.overhang, h - th]};
    const topPos = {back: [left, front + obj.depth, -th], front: [left, this.overhang, -th],
                    left: [0, this.overhang, -th], right: [left + obj.width, this.overhang, -th]};
    const baseSize = {back: [w, 0.0002, h - th], front: [w, 0.0002, h - th],
                      left: [sideTh, d - this.overhang, h - th], right: [sideTh, d - this.overhang, h - th]};
    const basePos = {back: [0, d, -th], front: [0, -d + 2 * this.overhang, -th],
                     left: [-w + sideTh, this.overhang, -th], right: [w - sideTh, this.overhang, -th]};
    if (this.base_opening[0]) basePos.front = [0, 0, -th];
    else if (this.base_opening[1]) basePos.back = [0, 0, -th];
    const geoms = this._geoms(SIDES.map(s => "base_" + s));
    const rgba = this._collisionRgba();
    const halfBase = {};
    const halfPos = {};
    for (const side of SIDES) {
      topPos[side][0] += topSize[side][0] / 2 - w / 2;
      topPos[side][1] += topSize[side][1] / 2 - d / 2;
      topPos[side][2] /= 2;
      halfPos[side] = div(basePos[side], 2);
      halfBase[side] = div(baseSize[side], 2);
    }
    this._setBase(geoms, halfBase, halfPos);
    for (const side of SIDES) {
      const pos = [...topPos[side]];
      const size = [...topSize[side]];
      pos[2] = (h - th) / 2;
      size[2] = th;
      if (side !== "back") {
        size[1] += this.overhang;
        pos[1] -= this.overhang / 2;
      }
      this._addTop(`${this._name}_top_${side}`, pos, size, rgba, `top_${side}`);
    }
  }

  /// Sizes and positions of the base walls, considering base openings.
  _get_base_dimensions() {
    const [x, y, z] = div(this.size, 2);
    const overhang = this.overhang / 2;
    const th = this.th / 2;
    const sideTh = this.base_opening.filter(Boolean).length === 1 ? 0.1 : 0.0001;
    const size = {back: [x - sideTh * 2, th, z - th], front: [x - sideTh * 2, th, z - th],
                  left: [sideTh, y - overhang, z - th], right: [sideTh, y - overhang, z - th]};
    const pos = {back: [0, y - th, -th], front: [0, -y + 2 * overhang + th, -th],
                 left: [-x + sideTh, overhang, -th], right: [x - sideTh, overhang, -th]};
    if (this.base_opening[0]) pos.front = [0, 0, -th];
    else if (this.base_opening[1]) pos.back = [0, 0, -th];
    return [size, pos];
  }

  set_pos(pos) {
    super.set_pos(pos);
    if (this.interior_obj) this._place_interior_obj();
  }
}
