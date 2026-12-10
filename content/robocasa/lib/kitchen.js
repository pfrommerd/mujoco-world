// A RoboCasa kitchen: its fixtures from a layout and style, merged into one MJCF
// document with robosuite's base options (RoboCasa KitchenArena + ManipulationTask).
import {Element, subElement} from "./et.js";
import {xml} from "./assets.js";
import {expandLayout, loadLayout, loadStyle} from "./layout.js";
import {assembleFixtures} from "./scene.js";

/// The fixtures of kitchen `layout` (1-60) in `style` (1-60), by name.
export function kitchenFixtures({layout, style, rng = null, enable = null, updates = null, clutterMode = 0, strict = true}) {
  const plan = expandLayout(loadLayout(layout), {enable, updates, clutterMode});
  return assembleFixtures(plan, loadStyle(style), rng, {strict});
}

/// An MJCF document (mutable tree): robosuite's base options, the empty kitchen
/// arena, then models (objects with `asset` and `get_obj()`), their assets merged
/// by first name and their bodies in the world.
export function kitchenDocument(models, {name = "robocasa"} = {}) {
  const root = new Element("mujoco", {model: name});
  subElement(root, "compiler", {angle: "radian", inertiagrouprange: "0 0", autolimits: "true"});
  const option = subElement(root, "option", {impratio: "20", cone: "elliptic", density: "1.2", viscosity: "0.00002", timestep: "0.002"});
  subElement(option, "flag", {multiccd: "enable"});
  const asset = subElement(root, "asset");
  const visual = subElement(root, "visual");
  subElement(visual, "map", {znear: "0.001"});
  const worldbody = subElement(root, "worldbody");
  const arena = xml("arenas/empty_kitchen_arena.xml");
  const assetKey = element => JSON.stringify([element.tag, element.get("name")]);
  for (const a of arena.find("asset").children) asset.append(a);
  const seen = new Set(asset.children.map(assetKey));
  for (const b of arena.find("worldbody").children) worldbody.append(b);
  for (const model of models) {
    for (const a of model.asset.children) {
      const key = assetKey(a);
      if (seen.has(key)) continue;
      seen.add(key);
      asset.append(a.clone());
    }
    worldbody.append(model.get_obj());
  }
  qualifyNames(root, asset, worldbody);
  return root;
}

// Source MJCF can reuse a name across object types (for example a texture and
// its material). Qualify these names once the fixture builders have finished.
function qualifyNames(root, asset, worldbody) {
  const renamed = new Map();
  for (const node of [...asset.children, ...worldbody.iter("geom"), ...worldbody.iter("site")]) {
    const name = node.get("name");
    if (name === null) continue;
    const qualified = `${node.tag}:${encodeURIComponent(name)}`;
    renamed.set(`${node.tag}:${name}`, qualified);
    node.set("name", qualified);
  }
  const fields = {
    texture: "texture", material: "material", mesh: "mesh", hfield: "hfield", skin: "skin",
    geom: "geom", geom1: "geom", geom2: "geom", site: "site", site1: "site", site2: "site",
    sidesite: "site", refsite: "site", slidersite: "site", cranksite: "site",
  };
  for (const node of root.iter()) {
    for (const [field, value] of Object.entries(node.attrib)) {
      const kind = field === "objname" ? node.get("objtype") :
        field === "refname" ? node.get("reftype") : fields[field];
      if (!kind) continue;
      const name = renamed.get(`${kind}:${value}`);
      if (name !== undefined) node.set(field, name);
    }
  }
}
