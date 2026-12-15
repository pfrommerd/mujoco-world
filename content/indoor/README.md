# Indoor manipulation benchmark (`@indoor`)

Procedurally generated homes and offices with 300 manipulation tasks and any
supported robot. The design is in [CONTENT_PLAN.md](../../CONTENT_PLAN.md); this file
covers how to use and extend it.

```python
import mujoco
from mujoco_world import AssetRepository

mujoco.mj_loadPluginLibrary("build/plugins/libmujoco_world_plugins.so")  # controllers
bundle = AssetRepository.discover().load("@indoor/indoor")   # transform once
world = bundle.compile(seed=17, parameters={"task": "K055", "robot": "mobile_panda"})
task = world.task
data = task.reset(seed=0)            # episode randomisation
print(task.instructions[0])          # e.g. "load the plate into the lower rack"
obs, reward, terminated, truncated, info = task.step(data, data.ctrl[task._action_indices])
print(info["subgoals"], info["success"])
```

Or as a Gymnasium-style environment with a compiled-world cache:

```python
from mujoco_world.env import make

env = make("@indoor/indoor", seed=17, parameters={"task": "K055", "robot": "ur5e"},
           cache="build/indoor/cache", action_mode="delta", observation="both")
obs, info = env.reset(seed=0)
```

## Parameters

| Parameter | Values |
| --- | --- |
| `task` | Task id (`K001`–`W300`) or name (`load_plate_dishwasher`). |
| `robot` | `panda`, `ur5e`, `kinova3`, `iiwa`, `sawyer`, `xarm7`, `jaco` (fixed arms); `mobile_panda`, `mobile_ur5e`, `mobile_kinova3`, `tiago` (mobile); `bimanual_panda`, `bimanual_ur5e`, `baxter` (bimanual); `gr1` (humanoid upper body); `procedural_arm`, `procedural_mobile`, `procedural_bimanual` (asset-free). |
| `house` | `any`, `studio`, `apartment1`–`apartment3`, `house`, `office_suite`, `loft`, or `room:<type>` for a single room (`room:kitchen`, `room:office`, ...). |
| `style` | `any`, `modern`, `farmhouse`, `industrial`, `midcentury`, `scandinavian`, `rental`, `traditional`, `coastal`, `bold`. |
| `clutter` | `0`–`3` distractor density. |
| `assets` | `full` (SimReady, RoboCasa meshes and image textures when installed) or `procedural` (primitives and builtin textures only). |

The **compile seed** picks the world: floorplan, furniture, materials, lighting, object
identities, task binding and robot station. The **reset seed** picks the episode: object
jitter, articulation noise and arm noise.

## What a world contains

* **Floorplan**: an archetype gives a room program; a squarified treemap slices the
  footprint, doors follow a maximum-affinity spanning tree, open-plan homes merge the
  kitchen, dining and living rooms, windows go on exterior walls. Doors, sash windows and
  light switches are articulated fixtures.
* **Furnishing**: kitchens are packed as wall runs (single, galley, L, U, island) from
  a module grammar with wall cabinets and a hood above; other rooms place a recipe
  against walls, free-standing, wall-mounted or on host surfaces.
* **Fixtures** (`fixtures/`): about 80 parametric kinds with affordances: cabinets,
  drawer stacks, pantries, sinks with lever or two-handle faucets, dishwashers with racks,
  a utensil basket and a detergent flap, ranges with burners, knobs and an oven rack,
  four fridge layouts with crispers and door bins, microwaves, hoods, countertop
  appliances, filing cabinets with hanging rails and a lock, desks, printers, wardrobes,
  dressers, vanities, toilets, washers, dryers and more.
* **Objects** (`objects/`): about 150 procedural categories (including articulated
  laptops, lidded boxes and suitcases, and concave dishes that really contain things),
  RoboCasa's Objaverse and Lightwheel meshes, and converted NVIDIA SimReady assets.
* **Appearance** (`look/`): ten house styles assign material families and colour ranges
  to roles; rooms override some roles; up to eight lights.
* **Robot**: placed at a free station in front of the task's anchor fixture, outside
  the floor area its doors and drawers sweep, with the pedestal height (fixed arms) or
  torso height (mobile bases) chosen to reach the task.

The model's `indoor.scene` custom text holds a JSON summary of the scene (rooms,
fixtures with their affordances, objects and their sources, the task binding).

## Tasks

Tasks are declared in `tasks/*.ts` with roles (queries over the scene), initial
conditions and a goal:

```ts
defineTask({
  id: "K055", name: "load_plate_lower_rack", family: "kitchen/dishes",
  roles: {dw: anchor("dishwasher"), door: art("dw", "door"), lower: reg("dw", "rack", "lower"),
          lowerArt: art("dw", "rack_lower"), item: obj("plate"),
          counter: reg("*", "counter", {near: "dw", kind: "surface"})},
  init: [open("door", 1), open("lowerArt", 1), on("item", "counter")],
  goal: inside("item", "lower"),
  instructions: ["put the plate in the dishwasher", "load the plate into the lower rack"],
});
```

Predicates: `inside`, `on`, `open`, `closed`, `turnedOn`, `turnedOff`, `pressed`
(latched, optionally while a condition holds), `setTo`, `upright`, `lifted`, `near`,
`stacked`, `leftOf`, `ordered`, `wiped` (coverage of a grid swept by a tool), `inRoom`,
`touching`, `moved`, combined with `all`, `any`, `count` and `seq` (ordered, latched).
A goal's top-level conjuncts become named sub-goals (`info["subgoals"]`); the reward is
the fraction achieved. Goals with targets for every predicate also set planning targets
(`task.target_qpos`) for the goal state, which validation uses.

Task metadata (`task.metadata`) records the id, family, tier, reach class, provenance,
robot, scene summary, reachability and the bound role names (bodies, joints, sites).

## Validation and the manifest

```bash
uv run --package mujoco-world python content/indoor/tools/benchmark.py catalog
uv run --package mujoco-world python content/indoor/tools/benchmark.py validate \
    --tasks all --robots panda,mobile_panda --seeds 0:20
uv run --package mujoco-world python content/indoor/tools/benchmark.py report
uv run --package mujoco-world python content/indoor/tools/benchmark.py manifest
```

Each world is checked for binding, static stability, success false at reset, a goal
state that succeeds after settling, reach from the robot's station and (sampled)
determinism. The manifest (`build/indoor/benchmark.json`) lists the valid
(task, robot, seed) worlds, the task–robot compatibility matrix and the splits: seeds,
unseen styles and unseen layouts. Validity varies by robot class: fixed arms cannot
reach everything a mobile base can, and two-arm tasks need two arms. Pairs that cannot
work are errors naming them incompatible, not worlds: a two-arm task on one arm, and a
room- or house-scale task on a fixed base. A fixed arm that cannot reach a station task
from anywhere in a particular home also gets an error ("out of reach for ... in this
home", with the target and the shortfall) rather than a world that cannot be solved; the
validator reports these as `unreachable`, apart from invalid worlds.

Generation is built to produce valid worlds directly, without rejection sampling over
whole worlds:

* **Robot-aware station and choices.** Each robot carries its measured working reach and
  home-pose arm box. The station is scored against the task's handles and regions;
  fixed arms then re-pick single-choice roles (which drawer, which counter) among those
  in reach, and setup objects are placed within reach; when no surface in reach has
  room, a small staging table is set beside the arm. The pedestal (fixed) or torso
  (mobile) height clears the furniture and objects under the arm's home pose (Panda arms
  use Franka's ready pose, hand high), and the robot stands clear of every door, drawer
  and rack the task swings.
* **Clearance and support.** Every object pose (start and goal) is checked against the
  fixtures' collision boxes, the room's walls and, for lids and doors that start open,
  the object's own moving parts; an object wider than its region must rest on fixture
  geometry under its corners.
* **Fitting instances.** Fixtures and objects are bound only if they have what the roles
  need; lids are built to cover their pot, nested cups and bowls to fit their host, and
  containers the task fills are hollow procedural ones. Skinned furniture collides as a
  slab and legs; objects roll and twist with friction.

Binding still retries (a few percent of worlds) when a home lacks a required room or
fixture.

Validation runs `--workers` processes (default up to 8, about 2 GB each) in batches of
fresh pools (`--recycle` jobs per worker), since MuJoCo models and the bundle's file
cache grow with the number of distinct worlds a process builds; `--resume` skips
results already written. `MUJOCO_WORLD_FILE_CACHE_MB` bounds the large-file cache.

## Evaluation

```bash
uv run --package mujoco-world python content/indoor/tools/evaluate.py \
    --policy my_module:make_policy --split test_unseen_style
```

A policy is `module:factory`, where `factory(env)` returns `policy(observation, info) ->
action` for a `TaskEnv` (`--action-mode delta` by default); `noop` and `random` are
built in. The runner loads each manifest world through the compiled-world cache, runs
it for the task's horizon or until success, and reports success rate, sub-goal
completion fraction and steps to success overall and per tier, family, split and
robot class (`build/indoor/evaluation.json`).

## Provenance

```bash
uv run --package mujoco-world python content/indoor/tools/provenance.py
```

Tallies the leading verbs and the benchmark's object and fixture nouns across DROID's
~50k teleoperation task annotations and BEHAVIOR's activity list, and scores every task
by the annotations that pair one of its verbs with one of its nouns. Every task has
support; the weakest (stove knobs, hood buttons, power strips) are the first
candidates for replacement within the fixed per-room counts. Each task also lists its
motivating sources in `provenance`.

## Assets

Everything works without downloads (`assets: "procedural"`, procedural robots).
For full fidelity:

```bash
uv run --package mujoco-world python content/fetch.py            # RoboCasa, robosuite robots
uv run --no-project --with usd-core --with trimesh --with coacd --with pillow \
    --with scipy --with networkx --with fast-simplification python -I content/indoor/tools/simready.py
uv run --package mujoco-world python content/indoor/tools/index_assets.py
uv run --no-project --with pillow --with numpy python -I content/indoor/tools/pbr.py
```

`pbr.py` installs optional CC0 Poly Haven maps and skyboxes. Large surfaces use
installed maps when available; missing maps fall back without blocking generation.
Commercial kitchens use steel finishes, workshops and stockrooms use utility
floors, and retail and clinic rooms use tile. These finishes are also available
under the procedural asset policy, without image maps or a skybox.

`simready.py` scrapes NVIDIA's public SimReady index, keeps classes that map to
benchmark categories or furniture, converts USD to OBJ (metres, z up, bottom-centre
origin), extracts the diffuse texture and computes a convex decomposition with CoACD.
Visual meshes are welded (shared position and UV) and decimated to 30k faces (losing
UVs, then shown in the texture's mean colour); `--visual-only` rewrites visuals and
keeps existing collision parts.
Converted assets live in `assets/simready/` (gitignored) with a `record.json` each;
`index_assets.py` writes `data/simready.ts` and `data/textures.ts`. SimReady content is
NVIDIA's, under the NVIDIA Omniverse licence.

## Layout

```
indoor.tsx        entry point          catalog.tsx   task catalog as data
scene.tsx         generation + render  smoke.tsx     a house with no task
robot_smoke.tsx   one robot on a floor (embodiment preview)
lib/              rng, math, parts, fixtures, assets
plan/             program, floorplan   arch/         walls, doors, windows, switches
fixtures/         fixture kinds        objects/      procedural, catalog, SimReady
look/             materials, lighting  place/        layout, furnishing
tasks/            DSL, binding, compilation, 12 task families
tools/            benchmark.py, evaluate.py, provenance.py, simready.py, index_assets.py
```

Robots live in `@robots/embodiment` (`content/robots/embodiment.tsx`).
