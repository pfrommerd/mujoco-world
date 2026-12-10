// Kitchen layouts and styles: expansion of authored layout groups and style
// resolution against the fixture registries (RoboCasa scene_builder/scene_utils).
import {config} from "./assets.js";
import {deepcopy, isPlainObject} from "./util.js";

export const ATTACH_ARGS = ["interior_obj", "stack_on", "attach_to"];
export const AXES_KEYWORDS = {0: ["left", "right"], 1: ["front", "back"], 2: ["bottom", "top"]};
export const FIXTURE_TYPES = new Set(`hinge_cabinet single_cabinet open_cabinet panel_cabinet
housing_cabinet drawer counter stove stove_wide stovetop oven microwave hood sink
fridge_french_door fridge_side_by_side fridge_bottom_freezer dishwasher wall floor
box accessory paper_towel candle turmeric cinnamon paprika flower_vase utensil_set
plant knife_block soap_dispenser fruit_bowl oil_bottle vinegar_bottle salt_shaker
pepper_shaker tiered_basket digital_scale glass_cup jar jar_lid dish_rack stool
utensil_holder coffee_machine toaster toaster_oven blender blender_lid stand_mixer
utensil_rack electric_kettle wall_accessory window window_proc`.split(/\s+/));
export const BASE_TO_AUXILIARY = {blender: "blender_lid", oil_bottle: "vinegar_bottle",
  salt_shaker: "pepper_shaker", jar: "jar_lid"};
const SIDES = ["left", "right", "front", "back", "bottom", "top"];

const pad = n => String(n).padStart(3, "0");

/// The layout or style YAML path of an id (1-60).
export function scenePath(kind, id) {
  if (!Number.isInteger(id) || id < 1 || id > 60) throw new Error(`${kind} ids are 1-60, got ${id}`);
  const folder = id <= 10 ? "test" : "train";
  return `scenes/kitchen_${kind}s/${folder}/${kind}${pad(id)}.yaml`;
}

export const loadLayout = id => config(scenePath("layout", id));
export const loadStyle = id => config(scenePath("style", id));

function* children(cfg) {
  for (const value of Object.values(cfg)) {
    if (isPlainObject(value)) yield value;
    else if (Array.isArray(value)) yield* value.filter(isPlainObject);
  }
}

function enableFixtures(cfg, names) {
  for (const child of children(cfg)) {
    if ("name" in child && names.includes(child.name)) child.enable = true;
    enableFixtures(child, names);
  }
}

function updateFixtures(cfg, updates) {
  for (const child of children(cfg)) {
    if ("name" in child && child.name in updates) Object.assign(child, deepcopy(updates[child.name]));
    updateFixtures(child, updates);
  }
}

function disableClutter(cfg) {
  for (const child of children(cfg)) {
    if (child.is_clutter) child.enable = false;
    disableClutter(child);
  }
}

export function checkSyntax(fixture) {
  const kind = fixture.type;
  if (kind !== "stack" && !FIXTURE_TYPES.has(kind)) throw new Error(`Invalid value for fixture type: "${kind}".`);
  if ("config_name" in fixture && "default_config_name" in fixture) {
    throw new Error('Cannot specify both "config_name" and "default_config_name"');
  }
  if ("align_to" in fixture || "side" in fixture || "alignment" in fixture) {
    if (!("align_to" in fixture && "side" in fixture)) throw new Error('Both or neither of "align_to" and "side" need to be specified.');
    if ("pos" in fixture) throw new Error("Cannot specify both relative and absolute positions.");
    if ("alignment" in fixture) {
      for (const keywords of Object.values(AXES_KEYWORDS)) {
        if (keywords.includes(fixture.side) && keywords.some(k => fixture.alignment.includes(k))) {
          throw new Error(`Cannot set alignment to "${fixture.alignment}" when aligning to the "${fixture.side}" side`);
        }
      }
    }
    if (!SIDES.includes(fixture.side)) throw new Error(`"${fixture.side}" is not a valid side for alignment`);
  }
}

/// The fixture configs of a layout, in creation order, with names suffixed by
/// their group, auxiliary fixtures appended, and group transforms attached.
/// Returns {fixtures, auxiliary} (base name → auxiliary name).
export function expandLayout(layout, {enable = null, updates = null, clutterMode = 0} = {}) {
  layout = deepcopy(layout);
  if (enable !== null) enableFixtures(layout, enable);
  if (updates !== null) updateFixtures(layout, updates);
  if (clutterMode === 0) disableClutter(layout);
  else if (clutterMode !== 1) throw new Error("Invalid clutter mode. Must be 0 or 1.");
  const arena = [];
  const auxiliary = {};
  for (const [groupName, group] of Object.entries(layout)) {
    const groupFixtures = [];
    for (const [key, list] of Object.entries(group)) {
      if (["group_origin", "group_z_rot", "group_pos"].includes(key)) continue;
      if (!Array.isArray(list)) throw new Error(`"${key}" is not a valid argument for groups`);
      // Auxiliary configs appended during this loop are visited too.
      for (let i = 0; i < list.length; i++) {
        const cfg = list[i];
        cfg.name += "_" + groupName;
        for (const arg of [...ATTACH_ARGS, "align_to", "stack_fixtures", "size"]) {
          if (!(arg in cfg)) continue;
          const value = cfg[arg];
          if (Array.isArray(value)) value.forEach((item, j) => { if (typeof item === "string") value[j] += "_" + groupName; });
          else if (typeof value === "string") cfg[arg] += "_" + groupName;
        }
        if (cfg.type in BASE_TO_AUXILIARY && cfg.enable !== false) {
          const aux = cfg.aux_fixture_config;
          delete cfg.aux_fixture_config;
          if (aux === undefined || aux === null || aux.enable === false) continue;
          aux.name = cfg.name + "_auxiliary";
          aux.type = BASE_TO_AUXILIARY[cfg.type];
          auxiliary[cfg.name] = aux.name + "_" + groupName;
          if (aux.placement === "parent_region") {
            aux.placement = deepcopy(cfg.placement);
            aux.placement.sample_region_kwargs = {ref: cfg.name};
            aux.placement.reuse_region_from = cfg.name;
            aux.placement.ensure_valid_auxiliary_placement = true;
          } else if (aux.placement === "anchor") {
            aux.placement = {anchor_to: cfg.name};
          } else {
            throw new Error(`Invalid value for auxiliary fixture placement: "${aux.placement}".`);
          }
          Object.assign(aux.placement, aux.auxiliary_placement_args ?? {});
          delete aux.auxiliary_placement_args;
          list.push(aux);
        }
      }
      groupFixtures.push(...list);
    }
    if ("group_origin" in group) {
      for (const cfg of groupFixtures) {
        if (cfg.type === "wall" || cfg.type === "floor") continue;
        for (const key of ["group_origin", "group_pos", "group_z_rot"]) cfg[key] = group[key];
      }
    }
    arena.push(...groupFixtures);
  }
  return {fixtures: arena, auxiliary};
}

export const registryType = kind => (["cabinet", "drawer", "box"].some(k => kind.includes(k)) ? "cabinet" : kind);

const registries = new Map();
function registry(kind) {
  if (!registries.has(kind)) registries.set(kind, config(`fixtures/fixture_registry/${kind}.yaml`));
  return registries.get(kind);
}

/// A fixture's registry configuration under `style`; consumes the fixture's
/// config_name/default_config_name as the source does.
export function resolveStyle(style, fixtureConfig) {
  const kind = registryType(fixtureConfig.type);
  const fixtureStyle = style[kind] ?? "default";
  const table = registry(kind);
  let ids;
  if (isPlainObject(fixtureStyle) && !("config_name" in fixtureConfig)) {
    if ("default_config_name" in fixtureConfig) {
      ids = fixtureStyle[fixtureConfig.default_config_name] ?? fixtureStyle.default;
      delete fixtureConfig.default_config_name;
    } else {
      ids = fixtureStyle.default;
    }
  } else if ("default_config_name" in fixtureConfig) {
    throw new Error('Specified "default_config_name" but no default config found');
  } else if ("config_name" in fixtureConfig) {
    ids = fixtureConfig.config_name;
    delete fixtureConfig.config_name;
  } else {
    ids = fixtureStyle;
  }
  if (!Array.isArray(ids)) ids = [ids];
  const result = deepcopy(table.default);
  for (const id of ids) {
    if (!(id in table)) throw new Error(`Did not find style that matches "${id}" for fixture type "${kind}"`);
    Object.assign(result, deepcopy(table[id]));
  }
  return result;
}
