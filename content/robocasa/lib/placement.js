// Fixture lookup, reset regions, placement sampling and robot base placement
// (RoboCasa kitchen.get_fixture, fixture_utils, object_utils, placement_samplers
// and env_utils; MIT, see LICENSE-ROBOCASA). Fixtures and objects are the ported
// classes; `kitchen` is {fixtures, rng, layoutId, layout, objects, objectCfgs}.
import {s2a} from "./et.js";
import {add, dot, eulerMatrix, inv3, matmul, mean, mul, norm, quatMatrix, sub, matQuat} from "./math.js";
import {deepcopy} from "./util.js";

export class PlacementError extends Error {}
export class SamplingError extends Error {}

/// Whether `obj` is an instance of a class named `name` (or a subclass).
export function isA(obj, name) {
  for (let p = obj && Object.getPrototypeOf(obj); p && p !== Object.prototype; p = Object.getPrototypeOf(p)) {
    if (p.constructor.name === name) return true;
  }
  return false;
}
const isAny = (obj, names) => names.some(n => isA(obj, n));

export const FixtureType = Object.freeze({
  MICROWAVE: 1, STOVE: 2, OVEN: 3, SINK: 4, COFFEE_MACHINE: 5, TOASTER: 6, TOASTER_OVEN: 7, FRIDGE: 8,
  DISHWASHER: 9, BLENDER: 10, STAND_MIXER: 11, ELECTRIC_KETTLE: 12, STOOL: 13, COUNTER: 14, ISLAND: 15,
  COUNTER_NON_CORNER: 16, DINING_COUNTER: 17, CABINET: 18, CABINET_WITH_DOOR: 19, CABINET_SINGLE_DOOR: 20,
  CABINET_DOUBLE_DOOR: 21, SHELF: 22, DRAWER: 23, TOP_DRAWER: 24, WINDOW: 25, DISH_RACK: 26, COUNTER_NON_DINING: 27,
});
const T = FixtureType;
const CLASS_TYPES = {
  [T.SINK]: "Sink", [T.STOVE]: "Stove", [T.OVEN]: "Oven", [T.FRIDGE]: "Fridge", [T.DISHWASHER]: "Dishwasher",
  [T.ELECTRIC_KETTLE]: "ElectricKettle", [T.COFFEE_MACHINE]: "CoffeeMachine", [T.STAND_MIXER]: "StandMixer",
  [T.TOASTER]: "Toaster", [T.TOASTER_OVEN]: "ToasterOven", [T.BLENDER]: "Blender", [T.MICROWAVE]: "Microwave",
  [T.STOOL]: "Stool", [T.DISH_RACK]: "DishRack", [T.DRAWER]: "Drawer", [T.WINDOW]: "Window",
};

const diningPrefix = f => f.name.startsWith("island") || f.name.startsWith("dining");
const opened = f => (f.base_opening ?? []).filter(Boolean).length;

export function fixtureIsType(fixture, type) {
  if (fixture === null || fixture === undefined) return false;
  if (type in CLASS_TYPES) return isA(fixture, CLASS_TYPES[type]);
  switch (type) {
    case T.ISLAND:
      return isA(fixture, "Counter") && (fixture.island_only || fixture.name.includes("island"));
    case T.COUNTER:
    case T.COUNTER_NON_CORNER:
      return isA(fixture, "Counter") && !fixture.name.includes("corner");
    case T.DINING_COUNTER:
      return isA(fixture, "Counter") && !fixture.island_only && (diningPrefix(fixture) || opened(fixture) > 0);
    case T.COUNTER_NON_DINING:
      if (!isA(fixture, "Counter")) return false;
      if (fixture.island_only) return true;
      return !(diningPrefix(fixture) || opened(fixture) > 0);
    case T.CABINET:
    case T.CABINET_WITH_DOOR:
    case T.CABINET_SINGLE_DOOR:
    case T.CABINET_DOUBLE_DOOR: {
      const classes = {[T.CABINET]: ["SingleCabinet", "HingeCabinet", "OpenCabinet"],
        [T.CABINET_WITH_DOOR]: ["SingleCabinet", "HingeCabinet"], [T.CABINET_SINGLE_DOOR]: ["SingleCabinet"],
        [T.CABINET_DOUBLE_DOOR]: ["HingeCabinet"]}[type];
      if (!isAny(fixture, classes) || fixture.name.includes("stack") || fixture.is_corner_cab === true) return false;
      return Object.keys(resetRegions(fixture, null, {z_range: [1.0, 1.5]})).length > 0;
    }
    case T.TOP_DRAWER:
      return isA(fixture, "Drawer") && fixture.pos[2] >= 0.7 && fixture.pos[2] <= 0.9;
    default:
      throw new Error(`Unknown fixture type ${type}`);
  }
}

// ------------------------------------------------------------------ frames and boxes

export const rotOf = f => f.rot;

/// A fixture-frame offset in the world (OU.get_pos_after_rel_offset).
export const posAfterRelOffset = (fixture, offset) => add(fixture.pos, matmul(eulerMatrix([0, 0, fixture.rot]), offset));

/// Fixture B's position and rotation in fixture A's frame.
export function relTransform(a, b) {
  const ra = eulerMatrix([0, 0, a.rot]);
  const rb = eulerMatrix([0, 0, b.rot]);
  const inv = inv3(ra);
  return [matmul(inv, sub(b.pos, a.pos)), matmul(inv, rb)];
}

export function fixtureToPointRelOffset(fixture, point, rot = null) {
  return matmul(inv3(eulerMatrix([0, 0, rot ?? fixture.rot])), sub(point, fixture.pos));
}

function regionKey(fixture) {
  if ("main" in fixture._regions) return "main";
  if ("bbox" in fixture._regions) return "bbox";
  throw new Error(`${fixture.name} has no main or bbox region`);
}

/// The exterior bounding box points p0, px, py, pz (and four more with allPoints).
export function extSites(fixture, {allPoints = false, relative = true} = {}) {
  if (fixture.get_ext_sites) return fixture.get_ext_sites(allPoints, relative);
  if (isA(fixture, "Wall")) return wallSites(fixture, allPoints, relative);
  const r = fixture._regions[regionKey(fixture)];
  let sites = [r.p0, r.px, r.py, r.pz];
  if (allPoints) {
    const [p0, px, py, pz] = sites;
    sites = [...sites, [p0[0], py[1], pz[2]], [px[0], py[1], pz[2]], [px[0], py[1], p0[2]], [px[0], p0[1], pz[2]]];
  }
  return relative ? sites : sites.map(o => posAfterRelOffset(fixture, o));
}

const WALL_QUATS = {back: [-0.707, 0.707, 0, 0], front: [0, 0, 0.707, -0.707], left: [0.5, 0.5, -0.5, -0.5],
  right: [0.5, -0.5, -0.5, 0.5], floor: [0.707, 0, 0, 0.707]};

// A wall's (or floor's) box: its half size rotated by its side, corners sorted by octant.
function wallSites(wall, allPoints, relative) {
  const h = wall.size;
  const [p0, px, py, pz] = [[-h[0], -h[1], -h[2]], [h[0], -h[1], -h[2]], [-h[0], h[1], -h[2]], [-h[0], -h[1], h[2]]];
  let sites = [p0, px, py, pz, [p0[0], py[1], pz[2]], [px[0], py[1], pz[2]], [px[0], py[1], p0[2]], [px[0], p0[1], pz[2]]];
  if (!relative) {
    const r = quatMatrix(WALL_QUATS[wall.wall_side]);
    sites = sites.map(o => add(wall.pos, matmul(r, o)));
    const order = {"-1,-1,-1": 0, "1,-1,-1": 1, "-1,1,-1": 2, "-1,-1,1": 3, "1,1,-1": 4, "1,-1,1": 5, "-1,1,1": 6, "1,1,1": 7};
    const out = new Array(sites.length);
    for (const p of sites) out[order[sub(p, wall.pos).map(Math.sign).join(",")]] = p;
    sites = out;
  }
  return allPoints ? sites : sites.slice(0, 4);
}

/// World bounding box points of a fixture or object at `trans` with wxyz `rot`.
export function bboxPoints(obj, trans = null, rot = null) {
  if (isA(obj, "MJCFObject")) {
    // Kitchen objects take xyzw quaternions, as robosuite.
    return obj.get_bbox_points(trans, rot === null ? null : [rot[1], rot[2], rot[3], rot[0]]);
  }
  const offsets = extSites(obj, {allPoints: true, relative: true});
  const t = trans ?? obj.pos;
  const r = rot !== null ? quatMatrix(rot) : eulerMatrix([0, 0, obj.rot]);
  return offsets.map(p => add(matmul(r, p), t));
}

export function pointInFixture(point, fixture, only2d = false) {
  const [p0, px, py, pz] = extSites(fixture, {relative: false});
  const [u, v, w] = [sub(px, p0), sub(py, p0), sub(pz, p0)];
  const within = (axis, a, b) => dot(axis, a) <= dot(axis, point) && dot(axis, point) <= dot(axis, b);
  return within(u, p0, px) && within(v, p0, py) && (only2d || within(w, p0, pz));
}

export function fixturePairwiseDist(a, b) {
  const pa = extSites(a, {allPoints: true, relative: false});
  const pb = extSites(b, {allPoints: true, relative: false});
  let best = Infinity;
  for (const p of pa) for (const q of pb) best = Math.min(best, norm(sub(p, q)));
  return best;
}

/// Projection of `point` onto segment [a, b], and its distance.
function projectToSegment(point, a, b) {
  const seg = sub(b, a);
  const len = dot(seg, seg);
  if (len === 0) return [a, 0];
  const t = Math.min(Math.max(dot(sub(point, a), seg) / len, 0), 1);
  const closest = add(a, mul(seg, t));
  return [closest, norm(sub(point, closest))];
}

/// Whether an object at a pose lies within the region spanned by p0, px, py (and pz).
export function objInRegion(obj, pos, quat, p0, px, py, pz = null) {
  const points = bboxPoints(obj, pos, quat);
  const [u, v] = [sub(px, p0), sub(py, p0)];
  const w = pz !== null ? sub(pz, p0) : null;
  for (const p of points) {
    if (!(dot(u, p0) <= dot(u, p) && dot(u, p) <= dot(u, px))) return false;
    if (!(dot(v, p0) <= dot(v, p) && dot(v, p) <= dot(v, py))) return false;
    if (w && !(dot(w, p0) <= dot(w, p) && dot(w, p) <= dot(w, pz))) return false;
  }
  return true;
}

/// Separating-axis test of two oriented bounding boxes.
export function objsIntersect(a, aPos, aQuat, b, bPos, bQuat) {
  const pa = bboxPoints(a, aPos, aQuat);
  const pb = bboxPoints(b, bPos, bQuat);
  const normals = [sub(pa[1], pa[0]), sub(pa[2], pa[0]), sub(pa[3], pa[0]), sub(pb[1], pb[0]), sub(pb[2], pb[0]), sub(pb[3], pb[0])];
  for (const n of normals) {
    const length = norm(n);
    if (length === 0) continue;
    const u = n.map(x => x / length);
    const ja = pa.map(p => dot(p, u));
    const jb = pb.map(p => dot(p, u));
    if (Math.min(...jb) > Math.max(...ja) || Math.min(...ja) > Math.max(...jb)) return false;
  }
  return true;
}

// ------------------------------------------------------------------ reset regions

function regionsFromBoxes(fixture, names, zRange) {
  const out = {};
  for (const name of names) {
    const r = fixture._regions[name];
    if (!r) continue;
    if (zRange) {
      const z = fixture.pos[2] + r.p0[2];
      if (z < zRange[0] || z > zRange[1]) continue;
    }
    out[name] = {offset: [mean([r.p0[0], r.px[0]]), mean([r.p0[1], r.py[1]]), r.p0[2]],
                 size: [r.px[0] - r.p0[0], r.py[1] - r.p0[1]], height: r.pz[2] - r.p0[2]};
  }
  return out;
}

function regionNames(fixture) {
  if (fixture.get_reset_region_names) return fixture.get_reset_region_names();
  if (isA(fixture, "Drawer")) return ["int"];
  if (isA(fixture, "Cabinet") && fixture.num_levels !== undefined) return Array.from({length: fixture.num_levels}, (_, i) => `level${i}`);
  return ["int"];
}

function openCabinetRegions(fixture, {shelf_level = null, z_range = [0.45, 1.5]} = {}) {
  const regions = [];
  for (const [key, r] of Object.entries(fixture._regions)) {
    const m = /^level(\d+)$/.exec(key);
    if (!m) continue;
    if (shelf_level === null && z_range !== null) {
      const z = fixture.pos[2] + r.p0[2];
      if (z < z_range[0] || z > z_range[1]) continue;
    }
    regions.push([Number(m[1]), key, r]);
  }
  if (!regions.length) throw new SamplingError(`No 'levelX' regions found for '${fixture.name}' within z_range ${z_range}`);
  regions.sort((a, b) => a[0] - b[0]);
  const describe = r => ({offset: [mean([r.p0[0], r.px[0]]), mean([r.p0[1], r.py[1]]), r.p0[2]],
                          size: [r.px[0] - r.p0[0], r.py[1] - r.p0[1]], height: r.pz[2] - r.p0[2]});
  if (shelf_level !== null) {
    const n = regions.length;
    const i = shelf_level >= 0 ? shelf_level : n + shelf_level;
    if (i < 0 || i >= n) throw new SamplingError(`shelf_level ${shelf_level} out of range`);
    return {[regions[i][1]]: describe(regions[i][2])};
  }
  return Object.fromEntries(regions.map(([, key, r]) => [key, describe(r)]));
}

function counterRegions(counter, kitchen, {ref = null, loc = "nn", top_size = [0.4, 0.25], ref_rot_flag = false, full_depth_region = false} = {}) {
  let tops = Object.entries(counter._get_counter_geoms()).filter(([k]) => k.startsWith("top")).map(([, v]) => v[v.length - 1])
    .filter(g => {
      const s = mul(s2a(g.get("size")), 2);
      return s[0] >= top_size[0] && s[1] >= top_size[1];
    });
  if (full_depth_region && counter.name.includes("island_group") && tops.length > 1) {
    const areas = tops.map(g => { const s = mul(s2a(g.get("size")), 2); return s[0] * s[1]; });
    const order = areas.map((a, i) => [a, i]).sort((a, b) => a[0] - b[0]).map(x => x[1]);
    if (areas[order[0]] < 0.8 * areas[order[1]]) tops = tops.filter((_, i) => i !== order[0]);
  }
  const regions = {};
  if (ref === null) {
    tops.forEach((g, i) => {
      const [pos, half] = [s2a(g.get("pos")), s2a(g.get("size"))];
      regions[`geom_${i}`] = {size: [half[0] * 2, half[1] * 2], offset: [pos[0], pos[1], counter.size[2] / 2]};
    });
    return regions;
  }
  const refFixture = getFixture(kitchen, ref);
  const info = [];  // [geom, info] pairs (arrays: see NAMED_ATTRIBUTES in fixture.js)
  for (const g of tops) {
    const p = s2a(g.get("pos"));
    const h = s2a(g.get("size"));
    const SC = 0.99;
    const at = (sx, sy) => posAfterRelOffset(counter, add(p, [sx * SC * h[0], sy * SC * h[1], 0]));
    const gi = {pos: posAfterRelOffset(counter, p), c1: at(-1, -1), c2: at(-1, 1), c3: at(1, -1), c4: at(1, 1), half: h};
    const corners = [gi.c1, gi.c2, gi.c3, gi.c4];
    const [xs, ys] = [corners.map(c => c[0]), corners.map(c => c[1])];
    const rp = refFixture.pos;
    gi.inside = rp[0] >= Math.min(...xs) && rp[0] <= Math.max(...xs) && rp[1] >= Math.min(...ys) && rp[1] <= Math.max(...ys);
    gi.dist = gi.inside ? 0 : Math.min(projectToSegment(rp, gi.c1, gi.c2)[1], projectToSegment(rp, gi.c2, gi.c4)[1],
                                        projectToSegment(rp, gi.c3, gi.c4)[1], projectToSegment(rp, gi.c1, gi.c3)[1]);
    gi.relOffset = fixtureToPointRelOffset(refFixture, gi.pos);
    info.push([g, gi]);
  }
  let containing = null;
  for (const [g, gi] of info) if (gi.inside) { containing = g; break; }
  const infoOf = g => info.find(([h]) => h === g)[1];
  let valid = [];
  if (loc === "any") {
    valid = tops;
  } else if (loc === "nn") {
    let best = null;
    for (const [g, gi] of info) if (best === null || gi.dist < infoOf(best).dist) best = g;
    valid.push(best);
  } else if (["left_right", "right", "left"].includes(loc)) {
    if (containing !== null) {
      // As RoboCasa: the last geometry visited.
      valid.push(info[info.length - 1][0]);
    } else {
      for (const [side, test] of [["left", o => o < -0.3], ["right", o => o > 0.3]]) {
        if (!(loc === "left_right" || loc === side)) continue;
        let best = null;
        for (const [g, gi] of info) {
          if (gi.inside) valid.push(g);
          else if (test(gi.relOffset[0]) && (best === null || gi.dist < infoOf(best).dist)) best = g;
        }
        if (best !== null) valid.push(best);
      }
    }
  } else {
    throw new Error(`Unknown counter region loc ${loc}`);
  }
  valid = valid.filter((g, i) => valid.indexOf(g) === i);
  let i = 0;
  for (const g of valid) {
    const p = s2a(g.get("pos"));
    const h = s2a(g.get("size"));
    const offset = [p[0], p[1], counter.size[2] / 2];
    const size = [h[0] * 2, h[1] * 2];
    if (["left", "right", "left_right"].includes(loc) && containing !== null) {
      const fixtureSize = refFixture.size;
      const fx = Math.abs(fixtureToPointRelOffset(refFixture, infoOf(g).c1, counter.rot)[0]);
      if (loc === "left" || loc === "left_right") {
        const [x1, x2] = [p[0] - h[0], p[0] - h[0] + fx - fixtureSize[0] / 2];
        if (x2 - x1 > 0.2) regions[`geom_${i++}`] = {size: [x2 - x1, size[1]], offset: [(x1 + x2) / 2, offset[1], offset[2]]};
      }
      if (loc === "right" || loc === "left_right") {
        const [x1, x2] = [p[0] - h[0] + fx + fixtureSize[0] / 2, p[0] + h[0]];
        if (x2 - x1 > 0.2) regions[`geom_${i++}`] = {size: [x2 - x1, size[1]], offset: [(x1 + x2) / 2, offset[1], offset[2]]};
      }
    } else {
      const [minX, maxX] = [p[0] - h[0], p[0] + h[0]];
      const refPos = relTransform(counter, refFixture)[0];
      if (!ref_rot_flag && minX <= refPos[0] && refPos[0] <= maxX) {
        const newSize = Math.min(refPos[0] - minX, maxX - refPos[0]) * 2;
        if (newSize >= 0.2) {
          offset[0] = refPos[0];
          size[0] = newSize;
        }
      }
      regions[`geom_${i++}`] = {size, offset};
    }
  }
  return regions;
}

/// A fixture's reset regions by name: {offset, size, height?}.
export function resetRegions(fixture, kitchen, kwargs = {}) {
  if (isA(fixture, "Counter")) return counterRegions(fixture, kitchen, kwargs);
  if (isA(fixture, "OpenCabinet")) return openCabinetRegions(fixture, kwargs);
  if (fixture.get_reset_regions_js) return fixture.get_reset_regions_js(kitchen, kwargs);
  const {reset_region_names = null, z_range = [0.45, 1.5]} = kwargs;
  return regionsFromBoxes(fixture, reset_region_names ?? regionNames(fixture), z_range);
}

/// One reset region of `fixture` large enough for `min_size`, chosen at random.
export function sampleResetRegion(fixture, kitchen, {min_size = null, ...kwargs} = {}) {
  const refRot = kwargs.ref && typeof kwargs.ref === "object" && "rot" in kwargs.ref ? kwargs.ref.rot : null;
  const dining = fixtureIsType(fixture, T.DINING_COUNTER);
  const all = dining
    ? resetRegions(fixture, kitchen, {...kwargs, ref_rot_flag: refRot !== null && Math.abs(refRot - fixture.rot) > 0.01})
    : resetRegions(fixture, kitchen, kwargs);
  const valid = [];
  for (const [name, r] of Object.entries(all)) {
    if (min_size !== null) {
      const m = Math.max(...r.size);
      if (min_size[0] > m && min_size[1] > m) continue;
      if (r.height !== undefined && min_size.length === 3 && min_size[2] > r.height) continue;
    }
    valid.push({...deepcopy(r), name});
  }
  if (!valid.length) throw new SamplingError(`Could not find suitable region to sample from for ${fixture.name}`);
  return kitchen.rng.choice(valid);
}

function counterValid(kitchen, fixture, size) {
  return Object.values(resetRegions(fixture, kitchen)).some(r => r.size[0] >= size[0] && r.size[1] >= size[1]);
}

/// A fixture by name, instance or FixtureType, optionally near `ref` (kitchen.get_fixture).
/** @param {{ref?: object | null, size?: number[], full_name_check?: boolean, return_all?: boolean, full_depth_region?: boolean}} options */
export function getFixture(kitchen, id, options = {}) {
  const {ref = null, size = [0.2, 0.2], full_name_check = false, return_all = false, full_depth_region = false} = options;
  if (id !== null && typeof id === "object") return id;
  if (typeof id === "string" && id in kitchen.fixtures) return kitchen.fixtures[id];
  const entries = Object.entries(kitchen.fixtures);
  if (ref === null) {
    let matches;
    if (typeof id === "number") matches = entries.filter(([, f]) => fixtureIsType(f, id)).map(([n]) => n);
    else matches = entries.map(([n]) => n).filter(n => (full_name_check ? n === id : n.includes(id)));
    if (id === T.COUNTER || id === T.COUNTER_NON_CORNER) matches = matches.filter(n => counterValid(kitchen, kitchen.fixtures[n], size));
    if (matches.length > 1 && full_depth_region && matches.some(n => n.includes("island"))) {
      const islands = matches.filter(n => n.includes("island"));
      if (islands.length >= 3) {
        const depths = islands.map(n => kitchen.fixtures[n].size[1]);
        const order = depths.map((d, i) => [d, i]).sort((a, b) => a[0] - b[0]).map(x => x[1]);
        if (depths[order[0]] < 0.8 * depths[order[1]]) {
          const kept = islands.filter((_, i) => i !== order[0]);
          matches = [...matches.filter(n => !islands.includes(n)), ...kept];
        }
      }
    }
    if (!matches.length) return null;
    if (return_all) return matches.map(n => kitchen.fixtures[n]);
    return kitchen.fixtures[kitchen.rng.choice(matches)];
  }
  const refFixture = getFixture(kitchen, ref);
  if (typeof id !== "number") throw new Error("get_fixture with a reference needs a FixtureType");
  const candidates = Object.values(kitchen.fixtures).filter(f =>
    fixtureIsType(f, id) && f !== refFixture && (id !== T.COUNTER || counterValid(kitchen, f, size)));
  if (return_all) return candidates;
  for (const f of candidates) if (pointInFixture(refFixture.pos, f, true)) return f;
  const dists = candidates.map(f => fixturePairwiseDist(refFixture, f));
  const least = Math.min(...dists);
  return kitchen.rng.choice(candidates.filter((_, i) => dists[i] - least < 0.1));
}

// ------------------------------------------------------------------ samplers

const rotate2d = ([x, y], rot) => [x * Math.cos(rot) - y * Math.sin(rot), x * Math.sin(rot) + y * Math.cos(rot)];
const qmulWxyz = ([w1, x1, y1, z1], [w2, x2, y2, z2]) => [
  w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
  w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2];

const isAuxPair = (a, b) => b.startsWith(a + "_auxiliary_") || a.startsWith(b + "_auxiliary_");
const bboxed = obj => isA(obj, "ProcGenFixture") || isA(obj, "MJCFObject");

/// Places objects uniformly at random in a rotated region relative to a reference pose
/// (robosuite/RoboCasa UniformRandomSampler).
export class UniformRandomSampler {
  constructor({name, mujoco_objects = [], x_range = [0, 0], y_range = [0, 0], rotation = null, rotation_axis = "z",
               ensure_object_boundary_in_range = true, ensure_valid_placement = true, ensure_valid_auxiliary_placement = null,
               reference_object = null, reference_pos = [0, 0, 0], reference_rot = 0, z_offset = 0, rng}) {
    Object.assign(this, {name, x_range, y_range, rotation, rotation_axis, ensure_object_boundary_in_range,
      ensure_valid_placement, ensure_valid_auxiliary_placement, reference_object, reference_pos, reference_rot, z_offset, rng});
    this.mujoco_objects = Array.isArray(mujoco_objects) ? mujoco_objects : [mujoco_objects];
  }

  _sample(range, objSize) {
    let [lo, hi] = range;
    if (objSize !== null) {
      const buffer = Math.min(objSize[0], objSize[1]) / 2;
      if (this.ensure_object_boundary_in_range) {
        lo += buffer;
        hi -= buffer;
      }
    }
    if (lo > hi) throw new PlacementError(`Invalid range for placement initializer: (${lo}, ${hi})`);
    return this.rng.uniform(lo, hi);
  }

  _sample_quat() {
    let angle;
    if (this.rotation === null) angle = this.rng.uniform(0, 2 * Math.PI);
    else if (Array.isArray(this.rotation)) {
      const r = Array.isArray(this.rotation[0]) ? this.rng.choice(this.rotation) : this.rotation;
      angle = this.rng.uniform(Math.min(...r), Math.max(...r));
    } else angle = this.rotation;
    const [c, s] = [Math.cos(angle / 2), Math.sin(angle / 2)];
    return {x: [c, s, 0, 0], y: [c, 0, s, 0], z: [c, 0, 0, s]}[this.rotation_axis];
  }

  sample({placed_objects = {}, reference = null, on_top = true, use_reference_quat = false} = {}) {
    placed_objects = {...placed_objects};
    let base;
    if (reference === null) base = [...this.reference_pos];
    else if (typeof reference === "string") {
      if (!(reference in placed_objects)) throw new Error(`Invalid reference ${reference}`);
      const [refPos, , refObj] = placed_objects[reference];
      base = [...refPos];
      if (on_top) base[2] += refObj.top_offset[2];
    } else base = [...reference];
    for (const obj of this.mujoco_objects) {
      if (obj.name in placed_objects) throw new Error(`Object '${obj.name}' has already been sampled!`);
      const refQuat = use_reference_quat ? placed_objects[reference][1] : matQuat(eulerMatrix([0, 0, this.reference_rot]));
      const region = [[this.x_range[0], this.y_range[0]], [this.x_range[1], this.y_range[0]], [this.x_range[0], this.y_range[1]]]
        .map(p => [...rotate2d(p, this.reference_rot), 0]).map(p => add(p, base));
      let objSize = null;
      if (bboxed(obj) && this.rotation_axis === "z") {
        const pts = bboxPoints(obj);
        objSize = [pts[1][0] - pts[0][0], pts[2][1] - pts[0][1], pts[3][2] - pts[0][2]];
      }
      let success = false;
      for (let i = 0; i < 5000; i++) {
        const [rx, ry] = [this._sample(this.x_range, objSize), this._sample(this.y_range, objSize)];
        const [ox, oy] = rotate2d([rx, ry], this.reference_rot);
        const pos = [ox + base[0], oy + base[1], this.z_offset + base[2] - (on_top ? obj.bottom_offset[2] : 0)];
        let quat = this._sample_quat();
        if (obj.init_quat) quat = qmulWxyz(quat, obj.init_quat);
        quat = qmulWxyz(refQuat, quat);
        if (this.ensure_object_boundary_in_range && !objInRegion(obj, pos, quat, region[0], region[1], region[2])) continue;
        let valid = true;
        if (this.ensure_valid_placement) {
          for (const [placedName, [p, q, other]] of Object.entries(placed_objects)) {
            if (placedName === this.reference_object) continue;
            if ((!isAuxPair(obj.name, other.name) || this.ensure_valid_auxiliary_placement) &&
                objsIntersect(obj, pos, quat, other, p, q)) {
              valid = false;
              break;
            }
          }
        }
        if (obj.name.includes("_auxiliary_") && !valid) break;
        if (valid) {
          placed_objects[obj.name] = [pos, quat, obj];
          success = true;
          break;
        }
      }
      if (!success) throw new PlacementError(`Cannot place all objects, failed for ${obj.name}`);
    }
    return placed_objects;
  }
}

export class SequentialCompositeSampler {
  constructor(name, rng) {
    this.name = name;
    this.rng = rng;
    this.samplers = [];  // [name, sampler, sample args]
    this.mujoco_objects = [];
  }

  append_sampler(sampler, sampleArgs = null) {
    for (const obj of sampler.mujoco_objects) {
      if (this.mujoco_objects.includes(obj)) throw new Error(`Object '${obj.name}' already has sampler associated with it!`);
      this.mujoco_objects.push(obj);
    }
    this.samplers.push([sampler.name, sampler, sampleArgs]);
  }

  sampler(name) {
    return this.samplers.find(([n]) => n === name)[1];
  }

  sample({placed_objects = {}, reference = null, on_top = true} = {}) {
    placed_objects = {...placed_objects};
    for (const [, sampler, sampleArgs] of this.samplers) {
      const args = {reference, on_top, ...(sampleArgs ?? {})};
      Object.assign(placed_objects, sampler.sample({placed_objects, ...args}));
    }
    const names = this.mujoco_objects.map(o => o.name);
    return Object.fromEntries(Object.entries(placed_objects).filter(([k]) => names.includes(k)));
  }
}

const AUX_BASES = ["blender", "oil_bottle", "salt_shaker", "jar"];

function hasAuxiliaryPair(cfgList, name) {
  if (typeof name !== "string") return false;
  const all = cfgList.map(c => c.name);
  const parts = name.split("_");
  if (parts.length < 3) return false;
  const [group, id] = parts.slice(-2);
  const base = parts.slice(0, -2).join("_");
  if (!AUX_BASES.includes(base)) return false;
  return all.includes(`${name}_auxiliary_${group}_${id}`);
}

/// The placement sampler of fixture or object configs (RoboCasa _get_placement_initializer).
/// Configs gain `reset_region` as a side effect, as in RoboCasa.
export function placementInitializer(kitchen, cfgList, zOffset = 0.01) {
  const composite = new SequentialCompositeSampler("SceneSampler", kitchen.rng);
  for (const cfg of cfgList) {
    const obj = cfg.type === "fixture" ? kitchen.fixtures[cfg.name] : kitchen.objects[cfg.name];
    let placement = cfg.placement ?? null;
    if (placement === null) continue;
    const fixtureId = placement.fixture ?? null;
    let referenceObject = null;
    const anchorTo = placement.anchor_to ?? null;
    delete placement.anchor_to;
    let anchorOffset = null;
    if (anchorTo !== null) {
      const anchor = cfg.type === "fixture" ? kitchen.fixtures[anchorTo] : kitchen.objects[anchorTo];
      anchorOffset = anchor.anchor_offset;
      placement = {size: [0, 0], ensure_object_boundary_in_range: false, ensure_valid_placement: true,
        sample_args: {reference: anchorTo, on_top: false, use_reference_quat: true},
        offset: [anchorOffset[0], anchorOffset[1], anchorOffset[2] + 0.001], rotation: 0, ...placement};
    }
    let rotation = placement.rotation ?? [-Math.PI / 4, Math.PI / 4];
    if (obj.mirror_placement) rotation = [-rotation[1], -rotation[0]];
    let auxX = 0;
    if (hasAuxiliaryPair(cfgList, cfg.name) && obj.anchor_offset) auxX = obj.anchor_offset[0];
    const ensureRange = placement.ensure_object_boundary_in_range ?? true;
    const ensureValid = placement.ensure_valid_placement ?? true;
    const rotationAxis = placement.rotation_axis ?? "z";
    const kwargs = {name: `${cfg.name}_Sampler`, mujoco_objects: obj, rng: kitchen.rng,
      ensure_object_boundary_in_range: ensureRange, ensure_valid_placement: ensureValid,
      ensure_valid_auxiliary_placement: placement.ensure_valid_auxiliary_placement ?? null,
      rotation_axis: rotationAxis, rotation};
    let xRange, yRange, refPos, refRot, thisZ;
    if (anchorTo !== null) {
      const size = placement.size;
      xRange = [-size[0] / 2 + anchorOffset[0], size[0] / 2 + anchorOffset[0]];
      yRange = [-size[1] / 2 + anchorOffset[1], size[1] / 2 + anchorOffset[1]];
      refPos = [0, 0, 0];
      refRot = composite.sampler(`${anchorTo}_Sampler`).reference_rot;
      thisZ = anchorOffset[2];
    } else if (fixtureId === null) {
      const size = placement.size ?? [0, 0];
      [xRange, yRange] = [[-size[0] / 2, size[0] / 2], [-size[1] / 2, size[1] / 2]];
      [refPos, refRot, thisZ] = [[0, 0, 0], 0, zOffset];
    } else {
      const fixture = getFixture(kitchen, fixtureId, {ref: placement.ref ?? null, full_name_check: cfg.type === "fixture"});
      const reuse = placement.reuse_region_from ?? null;
      const regionKwargs = {...(placement.sample_region_kwargs ?? {})};
      if (typeof regionKwargs.ref === "string") regionKwargs.ref = getFixture(kitchen, regionKwargs.ref);
      const refFixture = regionKwargs.ref ?? null;
      if (fixtureIsType(fixture, T.DINING_COUNTER) && fixtureIsType(refFixture, T.STOOL) &&
          Math.abs(Math.abs(refFixture.rot) - Math.abs(fixture.rot)) > 0.01) {
        throw new PlacementError("Dining counter placements relative to rotated stools are not supported");
      }
      let region;
      if (cfg.reset_region) {
        region = cfg.reset_region;
      } else {
        if (ensureRange && ensureValid && rotationAxis === "z") regionKwargs.min_size = obj.size;
        try {
          if (reuse === null) region = sampleResetRegion(fixture, kitchen, regionKwargs);
          else region = cfgList.find(c => c.name === reuse)?.reset_region;
          if (!region) throw new SamplingError("Could not find reset region to reuse");
        } catch (error) {
          if (error instanceof SamplingError) throw new PlacementError("Cannot initialize placement.");
          throw error;
        }
        referenceObject = fixture.name;
      }
      cfg.reset_region = region;
      const margin = placement.margin ?? (isAny(fixture, ["Toaster", "Blender"]) ? 0 : 0.04);
      const outer = [region.size[0] - margin, region.size[1] - margin];
      if (!(outer[0] > 0 && outer[1] > 0)) throw new PlacementError(`Region of ${fixture.name} is too small`);
      let target = placement.size ?? null;
      const offset = placement.offset ?? [0, 0];
      let [ix, iy] = placement.pos ?? [null, null];
      let inner = outer;
      if (target !== null) {
        target = [...target];
        for (const d of [0, 1]) {
          if (target[d] === "obj") target[d] = obj.size[d] + 0.005 + (d === 0 ? auxX : 0);
          if (target[d] === "obj.x") target[d] = obj.size[0] + 0.005 + auxX;
          if (target[d] === "obj.y") target[d] = obj.size[1] + 0.005;
        }
        inner = [Math.min(outer[0], target[0]), Math.min(outer[1], target[1])];
      }
      const toRef = axis => {
        const half = outer[axis] / 2 - inner[axis] / 2;
        if (half === 0) return 0;
        const r = getFixture(kitchen, regionKwargs.ref);
        const rel = sub(relTransform(fixture, r)[0], region.offset);
        return Math.min(Math.max(rel[axis] / half, -1), 1);
      };
      ix = ix === "ref" ? toRef(0) : ix ?? 0;
      iy = iy === "ref" ? toRef(1) : iy ?? 0;
      const intra = [(outer[0] / 2 - inner[0] / 2) * ix + offset[0], (outer[1] / 2 - inner[1] / 2) * iy + offset[1]];
      refPos = add(fixture.pos, [0, 0, region.offset[2]]);
      refRot = fixture.rot;
      xRange = [-inner[0] / 2 + region.offset[0] + intra[0], inner[0] / 2 + region.offset[0] + intra[0]];
      yRange = [-inner[1] / 2 + region.offset[1] + intra[1], inner[1] / 2 + region.offset[1] + intra[1]];
      thisZ = offset.length === 3 ? offset[2] : zOffset;
    }
    if (hasAuxiliaryPair(cfgList, cfg.name)) xRange = [xRange[0], (xRange[0] + xRange[1]) / 2];
    composite.append_sampler(new UniformRandomSampler({reference_object: referenceObject, reference_pos: refPos,
      reference_rot: refRot, z_offset: thisZ, x_range: xRange, y_range: yRange, ...kwargs}), placement.sample_args ?? null);
  }
  return composite;
}

// ------------------------------------------------------------------ robot base

function islandCounterNames(kitchen) {
  const names = [];
  for (const [key, group] of Object.entries(kitchen.layout)) {
    if (!key.startsWith("island_group")) continue;
    for (const value of Object.values(group)) {
      if (!Array.isArray(value)) continue;
      for (const f of value) if (f && f.type === "counter" && "name" in f) names.push(`${f.name}_${key}`);
    }
  }
  return names;
}

function combinedCounterCorners(kitchen, names) {
  const fixtures = names.map(n => getFixture(kitchen, n));
  const all = fixtures.flatMap(f => extSites(f, {relative: false}));
  const [a0, ax, ay] = extSites(fixtures[0], {relative: false});
  const unit = v => { const n = norm(v) || 1; return v.map(x => x / n); };
  const u = unit(sub(ax, a0).slice(0, 2));
  const v = unit(sub(ay, a0).slice(0, 2));
  const rel = all.map(p => [p[0] - a0[0], p[1] - a0[1]]);
  const pu = rel.map(r => dot(r, u));
  const pv = rel.map(r => dot(r, v));
  const [minU, maxU, minV, maxV] = [Math.min(...pu), Math.max(...pu), Math.min(...pv), Math.max(...pv)];
  const zs = all.map(p => p[2]);
  const [zMin, zMax] = [Math.min(...zs), Math.max(...zs)];
  const at = (cu, cv, z) => [a0[0] + u[0] * cu + v[0] * cv, a0[1] + u[1] * cu + v[1] * cv, z];
  return [at(minU, minV, zMin), at(maxU, minV, zMin), at(minU, maxV, zMin), at(minU, minV, zMax)];
}

function stoolRotations(kitchen) {
  const rots = [];
  for (const list of [kitchen.layout.floor_accessories, kitchen.layout.room?.floor_accessories]) {
    for (const a of list ?? []) if (a.type === "stool" && "z_rot" in a && !rots.includes(a.z_rot)) rots.push(a.z_rot);
  }
  return rots.sort((a, b) => a - b);
}

function categorizeStoolRotations(rotations, groundRot = null) {
  const vectors = {1: [0, -1], 2: [1, 0], [-1]: [0, 1], [-2]: [-1, 0]};
  return rotations.map(rotation => {
    const yaw = groundRot !== null ? rotation - groundRot : rotation;
    const vec = rotate2d([0, 1], yaw);
    let best = null;
    let similarity = -Infinity;
    for (const k of [1, 2, -1, -2]) {
      const s = dot(vec, vectors[k]);
      if (s > similarity) [best, similarity] = [k, s];
    }
    return best;
  });
}

const ONE_ACCESSIBLE_LAYOUTS = [11, 27, 35, 49, 60];

/// The robot base anchor (position, euler) facing `ref` from its ground fixture, for
/// tasks that manipulate drawers (RoboCasa compute_robot_base_placement_pose).
/** @param {number[] | null} offset */
export function robotBasePlacement(kitchen, ref, offset = null) {
  let ground = null;
  if (!fixtureIsType(ref, T.DINING_COUNTER)) {
    for (const f of Object.values(kitchen.fixtures)) {
      if (!isAny(f, ["Counter", "Stove", "Stovetop", "HousingCabinet", "Fridge"])) continue;
      if (pointInFixture(ref.pos, f, true)) {
        ground = f;
        break;
      }
    }
  }
  ground = ground ?? ref;
  const groundToRef = relTransform(ground, ref)[0];
  let face = 1;
  const facing = useIsland => {
    let names = islandCounterNames(kitchen);
    let sites;
    if (names.length > 1) {
      if (names.includes(ground.name)) names = [ground.name, ...names.filter(n => n !== ground.name)];
      sites = combinedCounterCorners(kitchen, names);
    } else {
      sites = extSites(ground, {relative: false});
    }
    const yaw = ground.rot + Math.PI / 2;
    const r = sites.map(s => rotate2d(s.slice(0, 2), yaw));
    const p = rotate2d(ref.pos.slice(0, 2), yaw);
    const d = [Math.abs(p[0] - r[0][0]), Math.abs(p[0] - r[2][0]), Math.abs(p[1] - r[1][1]), Math.abs(p[1] - r[0][1])];
    if (useIsland) return [1, -1, 2, -2][d.indexOf(Math.min(...d))];
    return d[0] < d[1] ? 1 : -1;
  };
  const dining = fixtureIsType(ground, T.DINING_COUNTER);
  if (fixtureIsType(ground, T.ISLAND) || dining) face = facing(fixtureIsType(ground, T.ISLAND));
  if (dining && !fixtureIsType(ground, T.ISLAND) && ONE_ACCESSIBLE_LAYOUTS.includes(kitchen.layoutId)) {
    face = categorizeStoolRotations(stoolRotations(kitchen), ground.rot)[0];
  }
  const sites = extSites(ground, {relative: true});
  const off = [groundToRef[0], 0, 0];
  if (face === 1) off[1] = sites[0][1] - 0.2;
  else if (face === -1) off[1] = sites[2][1] + 0.2;
  else if (face === 2) off[0] = sites[1][0] + 0.2;
  else if (face === -2) off[0] = sites[0][0] - 0.2;
  if (offset !== null) {
    const [ox, oy] = offset;
    const [rx, ry] = {1: [ox, oy], [-1]: [-ox, -oy], 2: [oy, ox], [-2]: [-oy, -ox]}[face];
    off[0] += rx;
    off[1] += ry;
  }
  if (isAny(ground, ["HousingCabinet", "Fridge"]) || ground.name.includes("stack")) off[1] += face * -0.1;
  const pos = [...posAfterRelOffset(ground, off).slice(0, 2), 0];
  const ori = [0, 0, ground.rot + Math.PI / 2];
  if (face === -1) ori[2] += Math.PI;
  else if (face === -2) ori[2] = ground.rot;
  else if (face === 2) ori[2] = ground.rot + Math.PI;
  return [pos, ori];
}
