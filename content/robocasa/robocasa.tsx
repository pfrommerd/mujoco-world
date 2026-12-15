// RoboCasa kitchen tasks (Nasiriany et al. 2024): procedurally generated kitchens from
// RoboCasa's layouts and styles with the PandaOmron. OpenDrawer and CloseDrawer
// (ManipulateDrawer): open or close a top drawer, next to which the robot spawns.
import {rng, task, e, update} from "mjcf";
import {Generator} from "./lib/random.js";
import {buildKitchen} from "./lib/build.js";
import {kitchenDocument} from "./lib/kitchen.js";
import {toMJCF, a2s} from "./lib/et.js";
import {eulerMatrix, matmul, matQuat, add} from "./lib/math.js";
import {FixtureType as T, extSites, getFixture, isA, pointInFixture, robotBasePlacement} from "./lib/placement.js";
import PandaOmron, {observeRobot, PREFIX, KITCHEN_HOME} from "./robot.tsx";
import {targetHome} from "@robots/panda";
import {standardGroups} from "@robots/groups.ts";

export const parameters = {
  task: {type: "string", default: "OpenDrawer"},
  // Kitchen layout and style (1-60 each; 1-10 are RoboCasa's test kitchens).
  layout: {type: "number", default: 20},
  style: {type: "number", default: 1},
};

type PlacementFixture = {
  name: string;
  width: number;
  size: number[];
};
type KitchenObject = {
  name: string;
  get_obj(): {get(name: string): string; set(name: string, value: string): void};
};
type Kitchen = {
  rng: Generator;
  fixtures: Record<string, PlacementFixture>;
  drawer: PlacementFixture;
  anchor: {pos: number[]; ori: number[]; side: string};
  objects: Record<string, KitchenObject>;
  objectPlacements: Record<string, [number[], number[], KitchenObject]>;
};
type ObjectConfig = {
  name: string;
  obj_groups: string | string[];
  graspable?: boolean;
  max_size?: (number | null)[];
  placement: {
    fixture: PlacementFixture;
    size: number[];
    pos: (number | null)[];
    offset?: number[];
    sample_region_kwargs?: {ref: PlacementFixture};
  };
};

const BLOCKING = ["Counter", "Stove", "Stovetop", "HousingCabinet", "SingleCabinet", "HingeCabinet", "Fridge"];

// Whether a floor point is inside a counter, cabinet, appliance or wall (not a floor).
function hitsFixture(kitchen: Kitchen, point: number[]) {
  return Object.values(kitchen.fixtures).some(f =>
    (BLOCKING.some(c => isA(f, c)) || (isA(f, "Wall") && !isA(f, "Floor"))) && pointInFixture(point, f, true));
}

const insideScene = (kitchen: Kitchen, point: number[]) =>
  Object.values(kitchen.fixtures).some(f => isA(f, "Floor") && pointInFixture(point, f, true));

/// Robot anchors beside the drawer (left or right of it) whose surroundings are free;
/// chooses one at random. RoboCasa ManipulateDrawer._place_robot.
function placeRobot(kitchen: Kitchen) {
  const drawer = kitchen.drawer;
  const x = drawer.width / 2 + 0.2;
  const options = [];
  for (const [sign, side] of [[-1, "right"], [1, "left"]] as const) {
    const [pos, ori] = robotBasePlacement(kitchen, drawer, [sign * x, -0.1]);
    const [test] = robotBasePlacement(kitchen, drawer, [sign * (x + 0.23), -0.1]);
    if (!hitsFixture(kitchen, test) && insideScene(kitchen, test)) options.push({pos, ori, side});
  }
  if (!options.length) return false;
  kitchen.anchor = kitchen.rng.choice(options);
  return true;
}

// The robot's footprint (the Omron base box) at a base pose.
function footprint(pos: number[], yaw: number) {
  const r = eulerMatrix([0, 0, yaw]);
  return [[-0.55, -0.25], [0.15, -0.25], [-0.55, 0.25], [0.15, 0.25]].map(([u, v]) => add(pos, matmul(r, [u, v, 0])));
}

/// The base pose: the anchor with a random offset (up to `deviation` in x/y of the
/// robot's frame), avoiding fixtures (RoboCasa set_robot_base at reset).
function spawn(kitchen: Kitchen, deviation = [0.05, 0.05]) {
  const {pos, ori} = kitchen.anchor;
  for (let attempt = 0; attempt < 50; attempt++) {
    const local = [kitchen.rng.uniform(-deviation[0], deviation[0]), kitchen.rng.uniform(-deviation[1], deviation[1]), 0];
    const p = add(pos, matmul(eulerMatrix([0, 0, ori[2] + Math.PI / 2]), local.map(x => -x)));
    if (!footprint(p, ori[2]).some(q => hitsFixture(kitchen, q))) return [p, ori];
  }
  return [pos, ori];
}

function drawerTask(behavior: "open" | "close") {
  return {
    references(kitchen: Kitchen) {
      for (let i = 0; i < 7; i++) {
        kitchen.drawer = getFixture(kitchen, T.TOP_DRAWER);
        if (kitchen.drawer && placeRobot(kitchen)) return true;
      }
      return false;
    },
    // A tool or utensil in the drawer, and one to three distractors on the counter.
    objects(kitchen: Kitchen) {
      const drawer = kitchen.drawer;
      const cfgs: ObjectConfig[] = [{name: "drawer_obj", obj_groups: ["tool", "utensil"], graspable: true, max_size: [null, null, 0.1],
                     placement: {fixture: drawer, size: [0.3, 0.3], pos: [null, -0.75]}}];
      const count = kitchen.rng.integers(1, 4);
      for (let i = 0; i < count; i++) {
        cfgs.push({name: `distr_counter_${i + 1}`, obj_groups: "all",
                   placement: {fixture: getFixture(kitchen, T.COUNTER, {ref: drawer}), sample_region_kwargs: {ref: drawer},
                               size: [1.0, 0.5], pos: [null, -1.0], offset: [0, 0.1]}});
      }
      return cfgs;
    },
    behavior,
  };
}

const TASKS = {OpenDrawer: drawerTask("open"), CloseDrawer: drawerTask("close")};

type RoboCasaProps = {task: string; layout: number; style: number};

export default function RoboCasa({props: {task: name, layout, style}}: {props: RoboCasaProps}) {
  if (!Object.hasOwn(TASKS, name)) throw new Error(`Unknown RoboCasa task ${name}; choose from ${Object.keys(TASKS)}`);
  if (![layout, style].every(value => Number.isInteger(value) && value >= 1 && value <= 60)) throw new Error("layout and style are integers 1-60");
  const spec = TASKS[name as keyof typeof TASKS];
  const kitchen = buildKitchen({layout, style, rng: new Generator(rng.fork("kitchen")), task: spec}) as unknown as Kitchen;
  // The drawer task re-chooses its side once the kitchen is complete.
  placeRobot(kitchen);
  const [basePos, baseOri] = spawn(kitchen);

  // Objects start at their sampled poses.
  for (const [pos, quat, obj] of Object.values(kitchen.objectPlacements)) {
    obj.get_obj().set("pos", a2s(pos));
    obj.get_obj().set("quat", a2s(quat));
  }
  // robosuite conventions: visual geoms in group 1, collision geoms in group 0.
  const document = standardGroups(toMJCF(kitchenDocument([...Object.values(kitchen.fixtures), ...Object.values(kitchen.objects)],
                                                         {name: `robocasa_${name}_${layout}_${style}`})), [1]);

  // The drawer: closed for opening, 27-30% open for closing; success at 95% / 5%.
  const drawer = kitchen.drawer;
  const joint = `${drawer.name}_slidejoint`;
  const travel = drawer.size[1] * 0.55;
  const opened = e.div(e.neg(e.qpos(joint)), travel);
  if (spec.behavior === "open") {
    task.initial(joint, 0);
    task.success(e.ge(opened, 0.95));
    task.target(joint, -travel);
  } else {
    task.initial(joint, e.mul(-travel, e.uniform(0.27, 0.3)));
    task.success(e.le(opened, 0.05));
    task.target(joint, 0);
  }
  targetHome(PREFIX, KITCHEN_HOME);
  observeRobot();
  task.observe("drawer_state", [opened]);
  for (const obj of Object.values(kitchen.objects)) {
    task.observe(`${obj.name}_pos`, e.pos("body", obj.get_obj().get("name")));
    task.observe(`${obj.name}_quat`, e.index(e.quat("body", obj.get_obj().get("name")), [1, 2, 3, 0]));
  }
  task.settle(250);  // Physics steps used by RoboCasa's reset.
  task.horizon(12500);  // Physics steps in the original 25-second episode.
  task.camera(`${PREFIX}agentview_center`);
  task.image(128, 128);
  task.controller("arm");

  const quat = matQuat(eulerMatrix(baseOri));
  return (
    <mujoco model={document.attributes.model}>
      {document.children.map((section: {tag: string; children: unknown[]}) => section.tag === "option" ?
        update(section, "option", undefined, {iterations: 100, tolerance: 1e-8, ls_iterations: 50}) :
        section.tag !== "worldbody" ? section :
        <worldbody>
          {section.children}
          <body name={`${PREFIX}mount`} pos={basePos} quat={quat}>
            <PandaOmron/>
          </body>
        </worldbody>)}
    </mujoco>
  );
}
