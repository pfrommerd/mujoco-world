// RoboCasa's kitchen model generation (Kitchen._load_model): fixtures from a layout and
// style, fixture placements, the task's fixture references, objects and their
// placements, rebuilding the kitchen when a placement fails.
import {kitchenFixtures} from "./kitchen.js";
import {loadLayout} from "./layout.js";
import {matEuler, quatMatrix} from "./math.js";
import {PlacementError, SamplingError, placementInitializer} from "./placement.js";
import {createObject} from "./objects.js";
import {deepcopy} from "./util.js";

const AUXILIARY = {blender: "blender_lid", oil_bottle: "vinegar_bottle", salt_shaker: "pepper_shaker", jar: "jar_lid"};
const retryable = error => error instanceof PlacementError || error instanceof SamplingError;

// Runs `f`, prefixing unexpected errors with `label` (the sandbox gives no stack traces).
function within(label, f) {
  try {
    return f();
  } catch (error) {
    if (!retryable(error)) error.message = `${label}: ${error.message}`;
    throw error;
  }
}

// Base/auxiliary fixture name pairs (by RoboCasa's name prefix matching).
function auxiliaryPairs(names) {
  const pairs = {};
  const pair = key => (pairs[key] = pairs[key] ?? {});
  for (const name of names) {
    let matched = false;
    for (const base of Object.keys(AUXILIARY)) {
      if (name.startsWith(base) && !name.includes("_auxiliary")) {
        pair(name).base = name;
        matched = true;
      } else if (name.startsWith(base) && name.includes("_auxiliary")) {
        pair(name.split("_auxiliary_")[0]).aux = name;
        matched = true;
      }
    }
    if (!matched) {
      for (const aux of Object.values(AUXILIARY)) if (name.startsWith(aux)) pair(name.split("_auxiliary_")[0]).aux = name;
    }
  }
  return Object.values(pairs).filter(p => p.base && p.aux);
}

const fixtureConfig = (name, fixture) => ({name, type: "fixture", placement: deepcopy(fixture._placement ?? null)});

/// Samples placements of the fixtures that have one (auxiliary pairs together).
function placeFixtures(kitchen) {
  const placements = {};
  const fixtures = kitchen.fixtures;
  const pairs = auxiliaryPairs(Object.keys(fixtures));
  const paired = pairs.flatMap(p => [p.base, p.aux]);
  const attempt = (names, tries) => {
    const configs = names.map(n => fixtureConfig(n, fixtures[n]));
    const sampler = within(`placing ${names}`, () => placementInitializer(kitchen, configs, 0.003));
    for (let i = 0; i < tries; i++) {
      try {
        Object.assign(placements, within(`placing ${names}`, () => sampler.sample({placed_objects: placements})));
        return;
      } catch (error) {
        if (!retryable(error)) throw error;
        for (const n of names) delete placements[n];
      }
    }
    throw new PlacementError(`Could not place ${names}`);
  };
  for (const p of pairs) attempt([p.base, p.aux], 6);
  for (const name of Object.keys(fixtures)) if (!paired.includes(name)) attempt([name], 3);
  for (const [pos, quat, fixture] of Object.values(placements)) {
    fixture.set_pos(pos);
    fixture.set_euler(matEuler(quatMatrix(quat)));
  }
  return placements;
}

/// A kitchen for a task. `task` provides `references(kitchen)` (fixture references,
/// true on success) and `objects(kitchen)` (object configs). Returns the kitchen
/// {fixtures, rng, layoutId, layout, objects, objectCfgs, fixturePlacements,
/// objectPlacements, attempts}.
export function buildKitchen({layout, style, rng, task, maxAttempts = 50}) {
  let lastError = null;
  for (let attempt = 1; attempt < maxAttempts; attempt++) {
    const {fixtures, configs} = kitchenFixtures({layout, style, rng});
    const kitchen = {fixtures, configs, rng, layoutId: layout, layout: loadLayout(layout), objects: {}, objectCfgs: null};
    try {
      kitchen.fixturePlacements = placeFixtures(kitchen);
      if (!within("task references", () => task.references(kitchen))) {
        throw new PlacementError("Task fixture references could not be placed");
      }
      const cfgs = within("task objects", () => task.objects(kitchen));
      for (const cfg of cfgs) {
        cfg.type = "object";
        const {model, info} = within(`creating ${cfg.name}`, () => createObject(cfg, rng));
        cfg.info = info;
        kitchen.objects[model.name] = model;
      }
      kitchen.objectCfgs = cfgs;
      kitchen.objectPlacements = within("placing objects", () =>
        placementInitializer(kitchen, cfgs, 0.01).sample({placed_objects: kitchen.fixturePlacements}));
      kitchen.attempts = attempt;
      return kitchen;
    } catch (error) {
      if (!retryable(error)) throw new Error(`kitchen ${layout}/${style} attempt ${attempt}: ${error.message}`);
      lastError = error;
    }
  }
  throw new Error(`Could not build kitchen ${layout}/${style} in ${maxAttempts} attempts: ${lastError?.message}`);
}
