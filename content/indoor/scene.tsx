// Scene generation: a pure function of (compile seed, parameters) that produces a
// SceneSpec and renders it. Each stage draws from its own random stream, so one axis
// can be varied alone (same floorplan with new materials, same kitchen with a new task).
import {Rand} from "./lib/rand.ts";
import {Look, lighting, LightSpec} from "./look/materials.tsx";
import {makeProgram, Program, RoomType} from "./plan/program.ts";
import {Floorplan, makeFloorplan} from "./plan/floorplan.ts";
import {buildArch, Arch} from "./arch/arch.tsx";
import {furnish, Furnishing, hostUse} from "./place/furnish.ts";
import {Fixture} from "./lib/fixture.ts";
import {Obj} from "./objects/object.ts";
import {roomOf} from "./fixtures/index.ts";
import * as assets from "./lib/assets.tsx";
import {r4} from "./lib/math.ts";

export type SceneOptions = {
  house: string;
  style: string;
  /// Fixture kinds the task needs, and room types it needs.
  fixtures: string[];
  /// Mixed into every stage's stream (the task id), so tasks sharing a seed get different homes.
  salt?: string;
  rooms: RoomType[];
  images?: boolean;
};

export type Scene = {
  look: Look;
  program: Program;
  plan: Floorplan;
  arch: Arch;
  furnishing: Furnishing;
  fixtures: Fixture[];
  objects: Obj[];
  lights: LightSpec[];
  /// Extra worldbody content (robots) and sections.
  extra: unknown[];
  equality: unknown[];
};

export function generate(options: SceneOptions, attempt = 0): Scene {
  assets.reset();
  hostUse.clear();
  const tag = (options.salt ? `/${options.salt}` : "") + (attempt ? `/retry${attempt}` : "");
  const look = new Look(Rand.stage("look" + tag), {style: options.style, images: options.images});
  const wanted = [...options.rooms, ...options.fixtures.map(roomOf)];
  const neededRooms = wanted.filter((x, i) => wanted.indexOf(x) === i);
  const program = makeProgram(Rand.stage("program" + tag), options.house, neededRooms);
  const plan = makeFloorplan(program, Rand.stage("plan" + tag));
  const arch = buildArch(plan, look, Rand.stage("arch" + tag));
  // Required fixtures go into the first room of their type (or the only room).
  const required: Record<string, string[]> = {};
  for (const kind of options.fixtures) {
    if (["door", "window", "light_switch"].includes(kind)) continue;
    const type = roomOf(kind);
    const room = plan.rooms.find(r => r.type === type) ?? plan.rooms[0];
    (required[room.id] ??= []).push(kind);
  }
  const furnishing = furnish(plan.rooms, required, look, Rand.stage("furnish" + tag));
  const fixtures = [...arch.fixtures, ...furnishing.fixtures];
  const rooms = plan.rooms.map(r => ({center: [(r.inner[0] + r.inner[2]) / 2, (r.inner[1] + r.inner[3]) / 2], height: r.height, area: (r.inner[2] - r.inner[0]) * (r.inner[3] - r.inner[1])}));
  const lights = lighting(Rand.stage("lights" + tag), rooms);
  const equality: unknown[] = [];
  for (const f of fixtures) {
    const couple = f.params.couple as [string, string, number] | undefined;
    if (couple) equality.push(<joint joint1={couple[0]} joint2={couple[1]} polycoef={[0, couple[2], 0, 0, 0]} solref={[0.02, 1]}/>);
  }
  return {look, program, plan, arch, furnishing, fixtures, objects: [], lights, extra: [], equality};
}

/// A JSON summary of the scene, embedded in the model as custom text.
export function describe(scene: Scene, extra: Record<string, unknown> = {}) {
  return {
    version: 1,
    archetype: scene.program.archetype,
    openPlan: scene.program.openPlan,
    style: scene.look.summary(),
    footprint: scene.plan.footprint.map(r4),
    rooms: scene.plan.rooms.map(r => ({id: r.id, type: r.type, inner: r.inner.map(r4), height: r4(r.height)})),
    doors: scene.arch.fixtures.filter(f => f.kind === "door").length,
    windows: scene.arch.fixtures.filter(f => f.kind === "window").length,
    fixtures: scene.fixtures.map(f => f.describe()),
    objects: scene.objects.map(o => o.describe()),
    missing: scene.furnishing.missing,
    ...extra,
  };
}

export function render(scene: Scene, model: string, info: Record<string, unknown>, sections: {actuator?: unknown[]; contact?: unknown[]; extension?: unknown[]} = {}) {
  const [x0, y0, x1, y1] = scene.plan.footprint;
  // Resolve every material before the asset section renders.
  const ground = scene.look.role("floor", "exterior");
  const body = [
    ...scene.arch.static.geoms.map(g => <geom {...g.attrs}/>),
    ...scene.fixtures.map(f => f.render()),
    ...scene.objects.map(o => o.render()),
  ];
  return (
    <mujoco model={model}>
      <compiler angle="radian" autolimits="true"/>
      <option timestep={0.002} integrator="implicitfast" iterations={30} ls_iterations={10} noslip_iterations={0}/>
      <size memory="512M"/>
      <visual>
        <headlight ambient={[0.25, 0.25, 0.25]} diffuse={[0.35, 0.35, 0.35]} specular={[0.05, 0.05, 0.05]}/>
        <quality shadowsize={2048}/>
        <map znear={0.01} zfar={60}/>
        <global offwidth={1280} offheight={960}/>
      </visual>
      <default>
        <geom friction={[0.9, 0.01, 0.001]} solref={[0.01, 1]} solimp={[0.95, 0.99, 0.001]} condim={3}/>
        <joint armature={0.01}/>
      </default>
      <custom><text name="indoor.scene" data={JSON.stringify(info)}/></custom>
      <asset>
        {scene.look.render()}
        {assets.render()}
      </asset>
      <worldbody>
        {scene.lights.map(l => <light pos={l.pos} dir={l.dir} diffuse={l.diffuse} directional={l.directional ? "true" : "false"} castshadow={l.castshadow ? "true" : "false"}/>)}
        <geom name="ground" type="plane" pos={[(x0 + x1) / 2, (y0 + y1) / 2, -0.02]} size={[(x1 - x0) / 2 + 3, (y1 - y0) / 2 + 3, 0.1]}
              material={ground}/>
        {body}
        {scene.extra}
      </worldbody>
      {scene.equality.length ? <equality>{scene.equality}</equality> : null}
      <contact>
        {scene.fixtures.flatMap(f => f.excludes()).map(([a, c]) => <exclude body1={a} body2={c}/>)}
        {sections.contact ?? []}
      </contact>
    </mujoco>
  );
}
