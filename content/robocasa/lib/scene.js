// Kitchen fixture assembly from a layout and style (RoboCasa scene_builder.create_fixtures
// and fixture_stack.FixtureStack).
import {a2s, s2a} from "./et.js";
import {checkSyntax, AXES_KEYWORDS, ATTACH_ARGS, resolveStyle} from "./layout.js";
import {deepcopy, isPlainObject} from "./util.js";
import {matmul, rotZ} from "./math.js";
import {FIXTURES, INTERIOR, STACKABLE, Wall, Floor} from "./fixtures/index.js";

const IGNORE_ARGS = ["name", "align_to", "side", "alignment", "type", "center", "offset", "group_origin",
  "group_pos", "group_z_rot", "stack_height", "stack_fixtures", "z_rot"];

/// A fixture from its resolved config (`type` a fixture class); positions are set later.
export function initializeFixture(cfg, current, rng = null) {
  cfg = deepcopy(cfg);
  const {name, type: Class} = cfg;
  if ("enable" in cfg) {
    if (cfg.enable !== true) throw new Error(`${name}: enable must be true here`);
    delete cfg.enable;
  }
  if (cfg.stack_height !== undefined && cfg.stack_height !== null) {
    let height = 0;
    for (const f of cfg.stack_fixtures) height += current[f].size[2];
    cfg.size[2] = cfg.stack_height - height;
  }
  for (const field of IGNORE_ARGS) delete cfg[field];
  if (!("pos" in cfg)) cfg.pos = [0, 0, 0];
  for (const k of ATTACH_ARGS) if (k in cfg) cfg[k] = current[cfg[k]];
  cfg.rng = rng;
  return new Class({name, ...cfg});
}

/// Position of `fixture` next to `prev` on config.side, aligned by config.alignment.
export function relativePosition(fixture, cfg, prev) {
  const side = cfg.side.toLowerCase();
  const alignment = (cfg.alignment ?? "center").toLowerCase();
  const size = fixture.size;
  const prevPos = prev.pos.map((x, i) => x + prev.origin_offset[i]);
  const prevSize = prev.size;
  let pos = null;
  for (const [axis, keywords] of Object.entries(AXES_KEYWORDS)) {
    if (!keywords.includes(side)) continue;
    pos = [...prevPos];
    if (side === keywords[1]) pos[axis] = prevPos[axis] + prevSize[axis] / 2 + size[axis] / 2;
    else pos[axis] = prevPos[axis] - prevSize[axis] / 2 - size[axis] / 2;
  }
  for (const [axis, keywords] of Object.entries(AXES_KEYWORDS)) {
    if (alignment.includes(keywords[0])) pos[axis] = prevPos[axis] - prevSize[axis] / 2 + size[axis] / 2;
    else if (alignment.includes(keywords[1])) pos[axis] = prevPos[axis] + prevSize[axis] / 2 - size[axis] / 2;
  }
  if ("offset" in cfg) pos = pos.map((x, i) => x + cfg.offset[i]);
  return pos.map((x, i) => x - fixture.origin_offset[i]);
}

/// Stacked fixtures (a base box, then levels of cabinets/drawers, one or two per level).
class FixtureStack {
  constructor(cfg, fixtures, configs, style, {baseHeight = 0.05, baseOverhang = 0.07, rng = null} = {}) {
    if (!cfg.size || cfg.size.includes(null)) throw new Error(`Size for stacks must be specified explicitly: ${cfg.name}`);
    if (!cfg.levels || !cfg.percentages) throw new Error('Both "levels" and "percentages" must be specified for fixture stack');
    if (cfg.levels.length !== cfg.percentages.length) throw new Error('"levels" and "percentages" must have the same length');
    for (const level of cfg.levels) if (Array.isArray(level) && level.length !== 2) throw new Error("At most 2 fixtures per stack level");
    this.config = cfg;
    this.origin_offset = [0, 0, 0];
    this.size = cfg.size;
    this.pos = "pos" in cfg ? cfg.pos : relativePosition(this, cfg, fixtures[cfg.align_to]);
    const [widthStack, depth, heightStack] = this.size;
    const [xStack, y, zStack] = this.pos;
    let zCurrent = zStack - heightStack / 2;
    let count = 0;
    const zRot = cfg.z_rot ?? 0;
    // The base box.
    const baseName = cfg.name + "_base";
    const base = resolveStyle(style, {type: "box"});
    const offset = zRot !== 0 ? matmul(rotZ(zRot), [0, baseOverhang / 2, 0]) : [0, baseOverhang / 2, 0];
    base.pos = [xStack + offset[0], y + offset[1], zStack - heightStack / 2 - baseHeight / 2];
    base.size = [widthStack, depth - baseOverhang, baseHeight];
    base.name = baseName;
    base.type = STACKABLE.box;
    for (const k of ["group_origin", "group_pos", "group_z_rot"]) if (k in cfg) base[k] = cfg[k];
    if (zRot !== 0) base.z_rot = zRot;
    fixtures[baseName] = initializeFixture(base, fixtures, rng);
    configs[baseName] = base;
    cfg.levels.forEach((level, i) => {
      const parts = Array.isArray(level)
        ? [[level[0], xStack - widthStack / 4, widthStack / 2], [level[1], xStack + widthStack / 4, widthStack / 2]]
        : [[level, xStack, widthStack]];
      const height = heightStack * cfg.percentages[i];
      for (const [kind, x, width] of parts) {
        if (!(kind in STACKABLE)) throw new Error(`"${kind}" is not a stackable fixture type`);
        const f = resolveStyle(style, {type: kind});
        f.pos = [x, y, zCurrent + height / 2];
        f.size = [width, depth, height];
        if (kind.includes("cabinet")) {
          f.panel_config = f.panel_config ?? {};
          f.panel_config.handle_vpos = "top";
        }
        count += 1;
        const fname = `${cfg.name}_${count}`;
        f.name = fname;
        f.type = STACKABLE[kind];
        // Layouts write `configs: none` (a string, never matching) for no configs.
        if (isPlainObject(cfg.configs)) {
          const key = kind in cfg.configs ? kind : `${kind}_${i + 1}` in cfg.configs ? `${kind}_${i + 1}` : null;
          if (key !== null) Object.assign(f, deepcopy(cfg.configs[key]));
        }
        for (const k of ["group_origin", "group_pos", "group_z_rot"]) if (k in cfg) f[k] = cfg[k];
        if (zRot !== 0) f.z_rot = (f.z_rot ?? 0) + zRot;
        fixtures[fname] = initializeFixture(f, fixtures, rng);
        configs[fname] = f;
      }
      zCurrent += height;
    });
  }
}

const rotate = (fixture, angle) => {
  const previous = fixture._obj.get("euler");
  const rotation = previous === null ? [0, 0, angle] : s2a(previous);
  if (previous !== null) rotation[2] += angle;
  fixture._obj.set("euler", a2s(rotation));
};

const isWall = f => f instanceof Wall || f instanceof Floor;

/// The fixtures of an expanded layout under `style`, by name.
/// With `strict` false (development), fixtures that fail to build are skipped.
export function assembleFixtures(plan, style, rng = null, {strict = true} = {}) {
  const arena = deepcopy(plan.fixtures);
  const fixtures = {};
  const configs = {};
  const composites = [];
  for (let cfg of arena) {
    checkSyntax(cfg);
    if (cfg.enable === false) continue;
    const name = cfg.name;
    if (!strict) {
      try {
        buildOne();
      } catch (error) {
        if (error instanceof SyntaxError || error instanceof ReferenceError) throw error;
      }
      continue;
    }
    buildOne();
    function buildOne() {
    if (cfg.type === "stack") {
      fixtures[name] = new FixtureStack(cfg, fixtures, configs, style, {rng});
      configs[name] = cfg;
      composites.push(name);
      return;
    }
    const kind = cfg.type;
    const resolved = resolveStyle(style, cfg);
    Object.assign(resolved, cfg);
    cfg = resolved;
    if (!(kind in FIXTURES)) throw new Error(`Fixture type ${kind} is not implemented`);
    cfg.type = FIXTURES[kind];
    if (Array.isArray(cfg.size)) cfg.size.forEach((v, i) => { if (typeof v === "string") cfg.size[i] = fixtures[v].size[i]; });
    const fixture = initializeFixture(cfg, fixtures, rng);
    fixtures[name] = fixture;
    configs[name] = cfg;
    if (!INTERIOR.has(cfg.type)) {
      let pos;
      if ("align_to" in cfg) {
        pos = relativePosition(fixture, cfg, fixtures[cfg.align_to]);
      } else if ("stack_on" in cfg) {
        const on = fixtures[cfg.stack_on];
        const center = on.center;
        pos = cfg.pos;
        if (pos[0] === null) pos[0] = on.pos[0] + center[0];
        if (pos[1] === null) pos[1] = on.pos[1] + center[1];
        pos[2] = on.pos[2] + on.size[2] / 2 + fixture.size[2] / 2 + center[2];
      } else {
        pos = cfg.pos ?? null;
      }
      if (pos !== null && !isWall(fixture)) fixture.set_pos(pos);
    }
    }
  }
  for (const name of composites) delete fixtures[name];
  for (const [name, fixture] of Object.entries(fixtures)) {
    const cfg = configs[name];
    if (!("group_origin" in cfg) || isWall(fixture)) continue;
    const [origin, pos, angle] = [cfg.group_origin, cfg.group_pos, cfg.group_z_rot];
    const [dx, dy] = [fixture.pos[0] - origin[0], fixture.pos[1] - origin[1]];
    const x = origin[0] + dx * Math.cos(angle) - dy * Math.sin(angle);
    const y = origin[1] + dx * Math.sin(angle) + dy * Math.cos(angle);
    fixture._obj.set("pos", a2s([x + pos[0] - origin[0], y + pos[1] - origin[1], fixture.pos[2]]));
    rotate(fixture, angle);
  }
  for (const [name, fixture] of Object.entries(fixtures)) {
    const cfg = configs[name];
    if ("z_rot" in cfg && !isWall(fixture)) rotate(fixture, cfg.z_rot);
  }
  for (const [base, aux] of Object.entries(plan.auxiliary)) {
    if (!(base in fixtures)) throw new Error(`Base fixture ${base} not found`);
    if (!(aux in fixtures)) throw new Error(`Auxiliary fixture ${aux} not found`);
    fixtures[base].add_auxiliary_fixture?.(fixtures[aux]);
  }
  return {fixtures, configs};
}
