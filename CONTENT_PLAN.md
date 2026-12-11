# Indoor manipulation benchmark: content plan

Working name: **`@indoor`** (`content/indoor/`). A procedurally generated whole-home + office manipulation suite: 300 tasks, thousands of distinct houses, any supported robot.

## 1. Context

**What exists today**

- `content/robocasa/` is a ~4.7k-line JS port of RoboCasa's kitchen generator: 60 hand-written layouts × 60 styles, procedural cabinets/drawers, mesh appliances, object catalog (81 Objaverse + 69 Lightwheel categories), placement samplers. It exposes only `OpenDrawer`/`CloseDrawer`, has no appliance state logic, and builds fixtures as imperative classes over a mutable XML tree rather than as TSX components.
- Robots: only `content/robots/panda.tsx` and `content/robocasa/robot.tsx` (PandaOmron). Assets for UR5e, Kinova3, xArm7, IIWA, Sawyer, Jaco, Baxter, Tiago, Spot, GR1 and Robotiq grippers are already fetched but unwired. Tasks hard-code `@robots/panda`.
- Task DSL (`crates/mujoco-world/src/task.js`, interpreted by `python/mujoco_world/task.py`): `task.initial/observe/state/reward/success/terminate/separate`, expression ops over `qpos`, `pos`, `quat`. No `or`/`max`, no contact-list access, no region or relational predicates, no language instructions.
- Two seeds: the **compile seed** drives world construction (`rng.fork(label)` streams); the **reset seed** drives only `e.uniform/normal/choice` draws written into joint state.
- The Python path runs on upstream MuJoCo 4.0.1, so every MJCF feature is available. The Rust/WASM engine (web viewer) rejects textures, weld equalities and most actuators, and has O(G²) broadphase; it cannot run these scenes.

**What we want**

A benchmark where scene, task and robot are three independent, pluggable axes:

- **Scenes**: generated floorplans (1–8 rooms), furniture, articulated fixtures, clutter, materials, lighting. Thousands of structurally different houses, not re-skins of 60 layouts.
- **Tasks**: 300 tasks grounded in what people and teleoperated robots actually do indoors, each defined once and instantiable in any scene that can host it.
- **Robots**: fixed arms, mobile manipulators, bimanual and humanoid upper bodies, selected by a parameter.

**Decisions already made**

| Question | Decision |
|---|---|
| Relationship to the RoboCasa port | New native TSX-component generator. Reuse RoboCasa's meshes, textures and object catalog; do not inherit its layouts or class structure. |
| Room scope | Whole home + office; kitchen/dining is half of the task list. |
| Assets | Hybrid: rooms and articulated fixtures are procedural; props and static furniture come from SimReady assets wherever one exists, then the existing Objaverse/Lightwheel catalogs, then procedural primitives. |
| Scope | Evaluation only. No demonstration generation, scripted policies or motion planning for now. |
| Cloth and liquids | Not in v1: no deformable or fluid simulation. Everything is rigid or articulated. |
| Robots in v1 | Fixed-base arms, mobile manipulators, bimanual/humanoid. |
| Physics path | Upstream MuJoCo via Python. |
| Web viewer | Left as-is: no Rust-engine or viewer work for this benchmark. Scenes are not required to load in it. |
| Task split | 150 kitchen/dining, 40 office, 30 living, 25 bedroom, 20 bathroom, 20 laundry, 15 whole-house. Fixed. |

## 2. Sources of inspiration

Task and scene statistics are drawn from, in order of weight:

- **Real teleoperation data**: DROID, Bridge V2, Open X-Embodiment language annotations — the verb/object distribution of what robots are actually asked to do (open/close, put-in, take-out, wipe, stack, turn on).
- **Human activity annotations**: EPIC-KITCHENS and Ego4D verb–noun pairs for kitchen activity; BEHAVIOR-1K's survey-derived household activity list for what people want robots to do.
- **Simulation suites**: RoboCasa (atomic + composite kitchen tasks), LIBERO, ALFRED, ManiSkill-HAB and HomeRobot OVMM (multi-room rearrangement), Franka Kitchen.
- **Scene generators**: ProcTHOR (room-spec → floorplan → furnishing), Infinigen Indoors (constraint-based arrangement), Holodeck.

Before the task list is frozen, a one-off script tallies verb–object–receptacle triples from the DROID and Bridge annotation files and the BEHAVIOR-1K activity list, and each of the 300 tasks records which source(s) motivated it (`provenance` field). Tasks with no real-world support are cut.

## 3. Architecture

Everything is a pure function of `(compile seed, parameters)` that produces a **SceneSpec** (plain JSON), which TSX components then render to MJCF. The spec is the seam that makes stages pluggable, testable and cacheable.

```
parameters + seed
   │
   ├─ 1 program      house type, room list, target areas, style        rng.fork("program")
   ├─ 2 floorplan    room rectangles, walls, doors, windows            rng.fork("plan")
   ├─ 3 task binding task roles → required fixtures / objects / state  (deterministic)
   ├─ 4 furnishing   fixtures and furniture per room                   rng.fork("furnish/<room>")
   ├─ 5 objects      task objects, then distractor clutter             rng.fork("objects/<room>")
   ├─ 6 appearance   materials, textures, lighting                     rng.fork("look")
   ├─ 7 robot        embodiment, station/base pose                     rng.fork("robot")
   └─ 8 validate     reject + retry with rng.fork("retry/<n>")
   ▼
SceneSpec (JSON) ──► <House spec/> ──► MJCF + task program
```

One fork per stage means a held-out axis can be varied alone: same floorplan with new materials, same kitchen with a different task.

### 3.1 Package layout

```
content/indoor/
  indoor.tsx            entry point; parameters: task, robot, house, style, difficulty, clutter
  spec/                 SceneSpec types and builders
  plan/                 program.ts, floorplan.ts, openings.ts
  arch/                 Room, Wall, Door, Window, LightSwitch components
  fixtures/             one file per fixture family (cabinet, drawer_stack, dishwasher, ...)
  furniture/            non-articulated: tables, sofas, beds, shelves
  objects/              catalog.ts (mesh categories + tags), procedural/ (plate, bowl, box, ...)
  look/                 materials.ts, palettes.ts, lighting.ts
  place/                regions, samplers, clearance and reachability checks
  predicates/           inside, on, open, upright, ... built on `e`
  tasks/                one file per family; registry.ts; instructions
  benchmark/            manifest generator, splits
content/robots/         embodiment components + shared interface
```

Mounted in `sources.toml` as `@indoor`.

### 3.2 The affordance interface

Every fixture, furniture piece and object is a scoped TSX component that returns geometry **and** a typed affordance record. Tasks, placement and predicates only ever talk to affordances, never to geom names.

| Affordance | Meaning | Used by |
|---|---|---|
| `surfaces[]` | Oriented box regions things can rest on (countertop, shelf, rack) | placement, `on()` |
| `containers[]` | Interior volumes, with the articulation that gates access | placement, `inside()` |
| `articulations[]` | Joint ref, range, closed/open values, kind (hinge door, drawer, knob, button, lever, lid) | `open()`, `closed()`, `setTo()`, init state |
| `handles[]` | Grasp sites with approach direction | reachability checks |
| `controls[]` | Knobs/buttons/switches and the fixture state they drive | `on_state()` |
| `footprint`, `clearance` | Floor rectangle and the free zone needed in front (door swing, drawer travel, robot standing area) | furnishing solver |
| `tags` | `kitchen`, `storage`, `cold`, `wet`, `heat`, … | task role queries |

Regions are emitted as named MJCF sites with explicit half-extents, so predicates and placement work from the compiled model alone. Fixture collision is built from boxes/cylinders (no reliance on mesh hulls), with optional visual meshes on top.

### 3.3 Floorplans

- **Program**: sample a house archetype (studio, 1–3 bed apartment, house, small office suite, open-plan loft) → room list with area ranges and an adjacency graph (kitchen↔dining, bedroom↔hall, bath off hall or bedroom).
- **Geometry**: recursive rectangular subdivision of a sampled footprint (rectangles and L-shapes), matching rooms to cells by area and adjacency, with open-plan merges (kitchen+dining+living) at a sampled rate.
- **Openings**: doors on shared walls following the adjacency graph, guaranteeing connectivity; door type (hinged lever, hinged knob, sliding, open archway); windows on exterior walls.
- Single-room mode (`house: "room:kitchen"`) for fixed-arm tasks and fast iteration.

### 3.4 Furnishing

Constraint-based, per room type:

- **Wall runs** (kitchens, offices, laundry): a 1-D packing solver fills each wall segment with modules from a grammar — base cabinet | drawer stack | sink base | dishwasher | range | fridge | tall pantry — with wall cabinets and hood stacked above, corner handling, and kitchen shapes (galley, L, U, single-wall, island, peninsula) emerging from which walls get runs.
- **Anchored groups** (living, bedroom, dining): bed against a wall with nightstands, sofa facing TV stand with coffee table between, table with N chairs.
- **Hard constraints**: no overlap, door swing and drawer travel clear, a navigable path from every door to every fixture, required fixtures from task binding present.
- **Soft preferences**: work-triangle distances, window above sink, fridge at run end.

### 3.5 Fixture catalog (all parametric in size, style, handle type, hinge side)

| Room | Fixtures |
|---|---|
| Kitchen | base cabinet (single/double door), drawer stack, wall cabinet, corner unit, tall pantry, counter, island, sink + faucet (single lever, two-handle), dishwasher (drop door, two sliding racks, utensil basket, detergent flap), fridge (top-freezer, bottom-freezer drawer, french door, side-by-side; shelves, door bins, crisper), range/oven (drop door, racks, knobs), cooktop, microwave (side door, buttons), hood, toaster, toaster oven, coffee machine, kettle + base, blender, stand mixer, trash (pedal, swing lid, pull-out), dish rack, spice rack, knife block, bread box, paper-towel holder |
| Dining | table, chairs, sideboard, placemats |
| Office | filing cabinet (2–4 drawer vertical, lateral, hanging rails), desk with pedestal drawers, bookshelf, supply cabinet, printer with paper tray, monitor, laptop, desk lamp, mail sorter, whiteboard, bins |
| Living | sofa, coffee table, TV stand with doors/drawers, shelving, floor lamp, storage ottoman, toy bins, magazine rack |
| Bedroom | bed, nightstand, dresser, wardrobe (hinged and sliding doors, rod, shelves), hamper, suitcase, under-bed bin |
| Bathroom | vanity, medicine cabinet, toilet (lid, seat, lever), shower caddy, towel shelf, pedal bin |
| Laundry | front-load washer, top-load washer, dryer (lint tray), detergent drawer, dials, utility shelf, ironing board, wall tool holder |
| Architecture | hinged doors (lever/knob), sliding doors, windows, wall light switches |

Appliance state (burner on, faucet running, microwave started) is latched logical state: tracked with `task.state` driven by control articulations, not simulated physically and with no visible feedback (no indicator lights, glowing burners or water).

### 3.6 Objects

- **Catalog**: one index over SimReady assets, the existing Objaverse/Lightwheel categories and new procedural families, each with tags (`graspable`, `dish`, `food`, `cold`, `stackable`, `container`, `stationery`, `toy`, …), size bounds and stable resting poses.
- **Procedural families**: plate, bowl, cup, mug, glass, pot, pan, lid, tray, utensils, bottle, can, jar, box, book, folder, binder, bin, basket, sponge, block, hanger. Sampled dimensions, profile and material; collision from primitives so concave shapes (bowls, mugs, bins) actually contain things.
- **Source priority** per category: SimReady → Objaverse/Lightwheel → procedural. A category can mix sources; the catalog records which source each instance came from so splits can hold one out.
- **SimReady ingestion** (`content/indoor/assets/`, offline, same `assets.json` + `fetch.py` pattern as the other content folders):
  1. Scrape the SimReady packs' indexes and keep assets whose semantic labels map to our categories (kitchenware, food, containers, office supplies, furniture, décor, appliances).
  2. Convert USD → MJCF: visual mesh to OBJ, PBR base-colour texture to a MuJoCo material, and the authored mass, units and collision approximation carried over.
  3. Where the authored colliders are a single hull over a concave shape, replace them with a convex decomposition.
  4. Write a per-asset record (category, tags, bounding box, resting poses, licence, source URL) into the catalog index, split to respect the 256 KiB module limit.
- **SimReady for fixtures**: static furniture (tables, chairs, sofas, shelving) is used directly. Articulated fixtures stay procedural so their dimensions and affordances are parametric; a SimReady asset is used as a visual skin over the procedural collision body only where it fits the sampled dimensions.
- **Licence**: cleared for this use. Converted assets follow the same distribution pattern as the rest of `content/` (gitignored `assets/`, populated by the fetch + convert scripts), with the licence text and per-asset source URL kept alongside.
- **Coverage** is unmeasured until the scrape runs — it is expected to be strong on props and static furniture and thin on articulated home appliances. The M0 coverage report decides which categories fall back to Objaverse/Lightwheel or procedural.
- **Other mesh objects** need per-category convex decomposition where concavity matters; decompositions are precomputed offline into the asset set.
- **Not in v1**: cloth and liquids — no MuJoCo flex, no fluid or particle-fluid simulation. The 15 tasks that nominally involve them use rigid stand-ins (folded towels, clothes bundles and pillows as rigid bodies; pouring as a handful of rigid granules) and are tagged `proxy` so they can be reported separately or excluded.

### 3.7 Appearance

- **Material families**: wood, laminate, painted, stone, tile, metal, plastic, ceramic, glass, fabric. Each is a sampler producing an MJCF material + texture (image textures from the fetched sets with sampled tint, repeat and rotation; MuJoCo builtin textures for flat/gradient/checker) and always a representative `rgba` fallback for the web viewer.
- **Palettes**: a house-level style (modern, farmhouse, industrial, mid-century, rental-beige, …) assigns families and colour ranges to roles (floor, wall, cabinet face, countertop, hardware, appliance finish), so houses are coherent rather than noise. Per-room overrides at a sampled rate.
- **Lighting**: ceiling fixtures per room, window daylight direction and warmth, intensity ranges; camera jitter for wrist/third-person views.

### 3.8 Predicates and goals

A content-side library (`predicates/`) built on the existing expression ops; region tests transform a body position into the region site's frame and compare to half-extents.

| Predicate | Definition sketch |
|---|---|
| `inside(obj, container)` | object origin within container volume |
| `on(obj, surface)` | within the slab above a surface, near-zero velocity |
| `open(art, frac)` / `closed(art)` | normalised joint position vs threshold |
| `setTo(control, value, tol)` | knob/dial angle or latched button state |
| `upright(obj)` | body z-axis · world z above threshold |
| `near(a, b, d)`, `leftOf`, `between`, `aligned` | relative-pose tests |
| `stacked(a, b)` | `on` with b's top surface |
| `held(obj, robot)` / `released(obj)` | distance to end-effector plus lift; contact when available |
| `covered(region, tool)` | fraction of grid sites visited by a tool (wiping) |
| `atState(fixture, s)` | latched appliance state |

Goals are declared as a tree — `all`, `any`, `sequence`, `count(k of n)` — over predicates on task roles. From one declaration we derive: success, latched sub-goal progress (dense reward and stage metrics), and the language instruction.

Every predicate also has an **inverse sampler** (a pose or joint value that makes it true). That is what lets init conditions be written declaratively and lets validation teleport the scene to a goal state.

### 3.9 Task definitions

```ts
defineTask({
  id: "K055", name: "load_plate_dishwasher", family: "kitchen/dishes",
  roles: {
    plate: object({tags: ["dish", "plate"]}),
    dw:    fixture("dishwasher"),
    from:  surface({near: "dw", tags: ["counter"]}),
  },
  init:  [on("plate", "from"), closed("dw.door"), closed("dw.rack_lower")],
  goal:  all(inside("plate", "dw.rack_lower"), closed("dw.rack_lower"), closed("dw.door")),
  instructions: ["put the {plate} in the dishwasher", "load the {plate} into the lower rack and shut the dishwasher"],
  embodiment: {reach: "station", arms: 1},
  horizon: 600, tier: "composite", provenance: ["droid", "behavior1k", "robocasa"],
})
```

- **Roles** are queries, not names; the generator guarantees a scene that satisfies them (task-first generation) and then fills in everything else at random.
- **Variation axes** per task: object category and instance, fixture variant, init state (door already open, rack out), number of distractors, source/destination location. A task ID is a distribution, not a single scenario.
- **Tiers**: `atomic` (one skill), `composite` (2–5 sub-goals), `long` (6+ sub-goals or multi-room).
- **Embodiment requirement**: `reach: station | room | house` and `arms: 1 | 2`. This yields the task × robot compatibility matrix.

### 3.10 What varies when

| Compile seed (new world) | Reset seed (new episode) |
|---|---|
| floorplan, fixtures, styles, materials, lighting, object identities, task binding, robot station | object poses within their regions (with `task.separate`), articulation start states, robot base/arm jitter, which instruction paraphrase |

Thousands of environments = thousands of compile seeds; compiled worlds are cached as MJZ keyed by `(content hash, seed, parameters)`.

### 3.11 Robots

A shared embodiment contract in `content/robots/` that every robot component implements:

- **Exports**: `arms[]` (end-effector site, gripper, joint list), `base` (`fixed` | `holonomic` | `none`), cameras, `observeProprio()`, `controls` groups.
- **Envelope**: reach radius and height band, footprint — consumed by the placement stage, so the scene adapts to the robot rather than the reverse.
- **Mounts**: floor pedestal, counter-edge, mobile base, bench (bimanual).
- **Grippers** are separate components (Panda hand, Robotiq 2F-85/140) attached at the flange.

| Class | v1 embodiments |
|---|---|
| Fixed arm | Panda, UR5e, Kinova Gen3, xArm7, IIWA, Sawyer |
| Mobile | PandaOmron, Tiago, arm-on-holonomic-base generic |
| Bimanual / humanoid | dual-arm bench (2× any arm), Baxter, GR1 upper body on a holonomic base |

Mobile and humanoid bases are holonomic (slide-slide-hinge position servos, as PandaOmron is today); legged locomotion is out of scope.

For fixed arms, stage 7 solves for a station pose from which every task role region is within the envelope; if none exists the scene is resampled, and if the task is `reach: room|house` the pair is marked incompatible.

### 3.12 Runtime prerequisites (outside `content/`)

Small, listed so content work is not blocked on discovering them:

1. Expression ops: `or`, `any`, `maximum`, `sqrt`, and a `contact(geomsA, geomsB)` that reads MuJoCo's contact list — in `task.js` and `task.py` only; the browser task runtime is not updated.
2. Task metadata: `task.instruction(text)`, sub-goal names, tier/family tags surfaced on the Python `Task`.
3. Sandbox limits in `crates/mujoco-world/src/setup.rs`: the 1M loop-iteration cap and 256 KiB module cap are tight for whole-house generation; raise or make configurable.
4. Typed `.d.ts` for `mjcf`, `task`, `e`, `rng` (today `mirror.rs` emits an untyped module).
5. Gymnasium wrapper with observation/action spaces, action repeat, a default `mujoco.Renderer` callback, and delta-EEF / joint-position action modes.
6. Compiled-world cache and a benchmark manifest loader.

## 4. Task list (300)

Tags: **M** needs a mobile base in most scenes · **B** favours two arms · **P** uses a rigid/granular proxy · **L** long-horizon. Each line is one task ID; "open / close" style pairs are written out as two IDs.

### Kitchen and dining (K001–K150)

**Doors, drawers, controls (K001–K024)**
K001 open base-cabinet door · K002 close base-cabinet door · K003 open wall-cabinet door · K004 close wall-cabinet door · K005 open drawer · K006 close drawer · K007 open fridge door · K008 close fridge door · K009 open freezer drawer · K010 close freezer drawer · K011 open microwave · K012 close microwave · K013 open oven door · K014 close oven door · K015 open dishwasher door · K016 close dishwasher door · K017 pull out dishwasher rack · K018 push in dishwasher rack · K019 turn faucet on · K020 turn faucet off · K021 swivel faucet spout to the other basin · K022 turn stove knob on · K023 turn stove knob off · K024 press microwave start

**Pick, place, store (K025–K054)**
K025 counter → base cabinet · K026 base cabinet → counter · K027 counter → drawer · K028 drawer → counter · K029 counter → wall-cabinet shelf · K030 item → fridge shelf · K031 fridge → counter · K032 item → fridge door bin · K033 produce → crisper drawer · K034 frozen item → freezer · K035 counter → sink · K036 sink → counter · K037 item → microwave · K038 microwave → counter · K039 pan → burner · K040 pan → counter trivet · K041 item → pantry shelf · K042 can → corner unit · K043 spice jar → spice rack · K044 bottle → top shelf (high reach) · K045 counter → island (M) · K046 fruit → fruit bowl · K047 bread → bread box · K048 utensil → utensil crock · K049 knife → knife block · K050 mug → mug tree · K051 lid onto pot · K052 lid off pot · K053 stack bowls · K054 nest cups

**Dishes and sink (K055–K080)**
K055 load plate into lower rack · K056 load bowl · K057 load cup into upper rack · K058 load utensils into basket · K059 load a full place setting (L) · K060 clear counter into dishwasher (L) · K061 unload plates → cabinet · K062 unload cups → wall cabinet · K063 unload utensils → drawer organiser · K064 fully unload dishwasher (L) · K065 dirty dish → sink · K066 rinse dish under running faucet · K067 sink → drying rack · K068 drying rack → cabinet · K069 rinse then load (L) · K070 insert detergent pod, close flap · K071 close and start dishwasher · K072 scrub pan with sponge · K073 wipe counter with sponge · K074 wipe spill by sink · K075 sponge → holder · K076 dish soap → back of sink · K077 plug sink drain · K078 clear the sink · K079 sort utensils into organiser compartments · K080 stack clean plates by size

**Cooking and appliances (K081–K110)**
K081 pan on burner, burner on · K082 pot on burner, lid on · K083 pot off heat, burner off · K084 food into pan · K085 pan contents → plate (P) · K086 pot under faucet, faucet on · K087 kettle onto base, switch on · K088 kettle to sink and back (L) · K089 microwave: food in, close, start · K090 microwave → table (M) · K091 tray into oven, close · K092 tray out of oven → cooktop (B) · K093 set oven knob to target · K094 bread in toaster, lever down · K095 toast → plate · K096 toaster oven: open, tray in, close · K097 mug under coffee spout, press brew · K098 pod into coffee machine · K099 blender jar on base, lid on, press · K100 fruit into blender jar · K101 stand mixer: seat bowl, lower head · K102 pour cup → bowl (P) · K103 pour cereal box → bowl (P) · K104 ladle from pot → bowl (P) · K105 stir pot with spoon · K106 flip item with spatula · K107 veg to cutting board, knife beside · K108 gather recipe ingredients (L, M) · K109 shake spice over pan · K110 hood fan/light on

**Table setting and serving (K111–K130)**
K111 plate on placemat · K112 fork left, knife right · K113 full place setting · K114 set table for N (L) · K115 glass at setting · K116 napkin holder → table · K117 serving bowl counter → table (M) · K118 drink fridge → table (M) · K119 carry loaded tray → table (B, M) · K120 condiments → table · K121 clear one plate → sink (M) · K122 clear whole table (L, M) · K123 push chair in · K124 pull chair out · K125 centrepiece to table centre · K126 pack lunchbox, close lid · K127 leftovers into container → fridge (L) · K128 fill glass from pitcher (P) · K129 breakfast setup (L) · K130 wipe table

**Tidy, waste, restock, routines (K131–K150)**
K131 item → trash (pedal / swing-lid / open variants) · K132 sort recycling vs trash · K133 use pull-out trash drawer · K134 scraps from board → compost bin (P) · K135 put away groceries from bag (L) · K136 unpack grocery box · K137 restock fridge drinks in a row · K138 organise pantry by category (L) · K139 arrange spice jars · K140 clear counter to homes (L) · K141 close all doors and drawers · K142 all burners and faucet off · K143 paper-towel roll onto holder · K144 oven mitt onto hook · K145 refill fruit bowl from fridge · K146 pet bowl → floor mat · K147 stool under island · K148 after-dinner reset (L, M) · K149 prep for cooking (L) · K150 morning coffee (L)

### Office (O151–O190)

O151 open filing drawer · O152 close filing drawer · O153 file folder into drawer · O154 retrieve folder · O155 sort folders by colour into drawers (L) · O156 insert hanging file between dividers · O157 press filing-cabinet lock · O158 open desk drawer · O159 close desk drawer · O160 pens → pen cup · O161 stationery → drawer organiser · O162 stapler/tape → desk home · O163 paper stack → tray · O164 load printer tray (pull, insert, push) · O165 printout → desk · O166 book → shelf, upright · O167 book shelf → desk · O168 arrange books by size · O169 binder → shelf · O170 box → high shelf · O171 open laptop · O172 close laptop · O173 laptop → drawer · O174 phone → charging dock · O175 align keyboard and mouse · O176 press power-strip button · O177 desk lamp on · O178 aim desk lamp · O179 paper ball → bin · O180 paper → recycling · O181 clear desk (L) · O182 push in office chair · O183 item into box, close flaps (B) · O184 envelopes → mail-sorter slots · O185 retrieve from supply cabinet · O186 restock supply shelf · O187 open both supply-cabinet doors · O188 marker/eraser → whiteboard tray · O189 wipe whiteboard · O190 end-of-day reset (L)

### Living room (L191–L220)

L191 remote → tray · L192 magazines → rack · L193 toys → toy bin · L194 sort blocks by colour · L195 cushion → sofa (P) · L196 open TV-stand door · L197 close TV-stand door · L198 controller → console drawer · L199 game case → shelf slot · L200 floor lamp on · L201 floor lamp off · L202 toggle wall switch · L203 open window · L204 close window · L205 open lever door · L206 close door · L207 open knob door · L208 plant → windowsill · L209 tilt watering can over plant · L210 coaster under cup · L211 clear coffee table · L212 cups → kitchen sink (M) · L213 stack board-game boxes · L214 shapes into shape sorter · L215 stack block tower · L216 ottoman: lid up, item in, lid down · L217 picture frame upright on shelf · L218 arrange shelf décor in given order · L219 floor clutter → basket (M) · L220 push side table to target

### Bedroom (B221–B245)

B221 open dresser drawer · B222 close dresser drawer · B223 folded clothes → drawer (P) · B224 retrieve from drawer · B225 open hinged wardrobe door · B226 slide wardrobe door · B227 hanger onto rod · B228 hanger off rod · B229 pair shoes on rack · B230 shoe box → wardrobe shelf · B231 book → nightstand drawer · B232 phone → nightstand charger · B233 press alarm-clock button · B234 bedside lamp toggle · B235 glasses → case, close · B236 jewellery → box, close lid · B237 pillow → head of bed (P) · B238 clear items off bed · B239 laundry → hamper (P) · B240 hamper → laundry room (M) · B241 open suitcase · B242 pack suitcase (L) · B243 toys → under-bed bin, slide under · B244 close all drawers and doors · B245 bedroom tidy (L, M)

### Bathroom (H246–H265)

H246 open medicine cabinet · H247 close medicine cabinet · H248 pill bottle → cabinet shelf · H249 toothbrush → cup · H250 toothpaste → drawer · H251 organise vanity drawer · H252 two-handle faucet on/off · H253 press soap dispenser · H254 soap bar → dish · H255 close toilet lid · H256 raise toilet lid · H257 press flush lever · H258 roll onto toilet-paper holder · H259 spare rolls → under-sink cabinet · H260 folded towel → shelf (P) · H261 bottles → shower caddy · H262 trash → pedal bin · H263 wipe mirror · H264 restock bottles from box · H265 clear vanity top

### Laundry and utility (U266–U285)

U266 open front-load washer · U267 close washer · U268 load washer (P) · U269 washer → basket (P) · U270 washer → dryer (P) · U271 open top-load lid · U272 detergent drawer: pull, pod in, push · U273 turn dial to setting · U274 press start · U275 pull and replace lint tray · U276 detergent bottle → shelf · U277 basket floor → counter (B) · U278 folded stack → shelf (P) · U279 iron → ironing-board rest · U280 spray bottle → caddy · U281 broom → wall holder · U282 sweep blocks into dustpan · U283 push robot vacuum to dock · U284 spare bulbs box → utility drawer · U285 full laundry cycle (L)

### Entry and whole-house (W286–W300, all M)

W286 keys → key bowl · W287 umbrella → stand · W288 shoes → entry rack · W289 hang bag on hook · W290 mail → office tray · W291 package → kitchen counter · W292 deliver named object room A → room B · W293 find and fetch (object hidden in a closed container) (L) · W294 all lights off (L) · W295 close all doors and windows (L) · W296 collect cups house-wide → dishwasher (L) · W297 collect trash → kitchen bin (L) · W298 return misplaced items to their rooms (L) · W299 groceries from entry → put away (L) · W300 leaving-home checklist (L)

### Totals

| Area | Tasks |
|---|---|
| Kitchen and dining | 150 |
| Office | 40 |
| Living room | 30 |
| Bedroom | 25 |
| Bathroom | 20 |
| Laundry and utility | 20 |
| Entry and whole-house | 15 |
| **Total** | **300** |

## 5. Benchmark structure

- **Entry point**: `@indoor/indoor` with parameters `task` (ID), `robot`, `house` (archetype or `room:<type>`), `style`, `clutter` (0–3), `difficulty`; the compile seed picks the world.
- **Splits**: train/test by compile-seed ranges, plus held-out axes — unseen object instances, unseen palettes, unseen house archetypes, unseen fixture variants.
- **Manifest**: generated `benchmark.json` listing every `(task, robot, seed)` that passed validation, its tier, instruction set, and compatibility flags. This is the registry.
- **Metrics**: success, sub-goal completion fraction, steps to success; reported per tier, room and held-out axis.

## 6. Validation

Every generated world must pass before entering the manifest. Solvability is established by the goal-teleport check (2) and reachability (3), not by running a policy — the suite is evaluation-only and ships no solvers or demonstrations.

1. **Static**: no initial interpenetration; settles without objects moving more than a tolerance; door swings and drawer travel unobstructed.
2. **Init/goal sanity**: init predicates true, goal false at reset; teleporting via inverse samplers makes the goal true and it stays true after settling (proves the goal is physically achievable).
3. **Reach**: every role handle and region within the robot envelope from the station (fixed) or from some collision-free base pose with a navigable path (mobile).
4. **Determinism**: same seed and parameters → byte-identical MJCF.
5. **Diversity report**: distributions over room counts, kitchen shapes, fixture variants, palettes, object categories — checked for collapse.

CI compiles a small fixed sweep (a few seeds × one task per family × two robots) without the large mesh downloads, using procedural-only objects.

## 7. Milestones

| # | Deliverable | Exit criterion |
|---|---|---|
| M0 | Runtime prerequisites (§3.12 items 1–4), SceneSpec types, affordance interface, predicate library; SimReady scrape + USD→MJCF converter and coverage report | unit tests on predicates and inverse samplers; converted SimReady props load and settle in MuJoCo |
| M1 | Kitchen vertical slice: single-room kitchen generator, cabinet/drawer/sink/dishwasher/fridge/microwave/range, procedural dishes, materials; 20 tasks across K001–K080; Panda + PandaOmron | 100 seeds × 20 tasks pass validation |
| M2 | Floorplans, all room types, full fixture catalog, palettes and lighting | 1,000 houses pass static validation; diversity report reviewed |
| M3 | All 300 tasks with instructions and provenance | every task valid on ≥ 50 seeds |
| M4 | Robot interface, remaining arms, grippers, bimanual and humanoid; compatibility matrix | every robot passes reach validation on its compatible tasks; compatibility matrix published |
| M5 | Gym wrapper, cache, manifest, splits, docs (`content/README.md`, `docs/`) | published manifest with thousands of validated worlds |

## 8. Open questions

None outstanding. Two items are settled by measurement during M0 rather than by decision:

- **SimReady coverage**: which categories it actually covers, from the scrape's coverage report.
- **Task provenance**: which of the 300 tasks survive the DROID / Bridge / BEHAVIOR-1K tally; replacements stay within the fixed per-room counts.

## 9. Implementation status

Implemented in `content/indoor/` (usage in [content/indoor/README.md](content/indoor/README.md)):

| Plan item | Where |
| --- | --- |
| Runtime prerequisites (§3.12): `or`/`any`/`maximum`/`sqrt`/`exp`/reductions, `e.contact`, `task.instruction`/`subgoal`/`meta`, typed `mjcf` declarations, bundles that transform once at load and cache files across compiles | `crates/mujoco-world/src/task/` (one Rust task model and evaluator for Python and the browser), `crates/mujoco-world/src/{setup.rs,mirror.rs}` |
| Gymnasium-style wrapper (absolute, delta-EEF and joint action modes, action repeat, default renderer) and compiled-world cache (MJB) | `python/mujoco_world/{env.py,cache.py}` |
| Generation stages and SceneSpec (§3), affordance interface (§3.2) | `scene.tsx`, `lib/fixture.ts`, `lib/part.tsx` (summary in the model's `indoor.scene` text) |
| Floorplans (§3.3), furnishing (§3.4) | `plan/`, `arch/`, `place/` |
| Fixture catalog (§3.5), about 80 kinds | `fixtures/` |
| Objects (§3.6): procedural, RoboCasa meshes, SimReady | `objects/`, `tools/simready.py` |
| Appearance (§3.7) | `look/materials.tsx` |
| Predicates and goals (§3.8), task DSL (§3.9) | `tasks/dsl.ts`, `tasks/compile.ts`, `tasks/bind.ts` |
| 300 tasks (§4) | `tasks/*.ts` |
| Robots (§3.11): 7 fixed arms, 3 mobile, Tiago, 2 bimanual benches, Baxter, GR1, plus asset-free procedural arms | `content/robots/embodiment.tsx` |
| Validation (§6), manifest and splits (§5), diversity report | `tools/benchmark.py` |
| Metrics (§5): success, sub-goal completion, steps to success per tier, family, split | `tools/evaluate.py` |
| Provenance tally (§2) | `tools/provenance.py` |
| CI sweep (procedural assets and robots) and type check | `.github/workflows/ci.yml`, `tests/test_indoor.py` |

Departures from the plan, decided during implementation:

* Fixture roots are static bodies welded to the world, so contacts between a fixture
  and its own moving parts are excluded explicitly (MuJoCo's parent filter does not
  apply to world-welded parents).
* The robot station is chosen per scene: outside the floor area swept by the task's
  doors and drawers (base and arm height bands), with the pedestal height (fixed arms)
  or initial torso height (mobile bases) that best reaches the task.
* Robot self-collision is disabled (robot geoms collide with the world only), which
  avoids per-model contact exclusion lists for the robosuite models.
* Every stage's random stream is salted with the task id, so tasks that share a seed
  get different homes.
* Validity is built into generation rather than obtained by rejecting worlds (§3, stage
  8): robot-aware station and role choices, clearance and support checks for every
  object pose, instances fitted to their roles (lids, nesting, hollow containers), and a
  staging table beside fixed arms when nothing in reach has room. Binding still retries
  a scene when a home lacks a required room or fixture (a few percent of worlds).
* Fixed bases are incompatible with room- and house-scale tasks (§3.11), and a fixed arm
  that cannot reach a station task in a particular home gets an explicit "out of reach"
  error instead of a world.
* The task DSL is one Rust model (`mujoco_world::task`) rather than a JavaScript builder
  with separate Python and browser interpreters (§3.12 item 1). TSX builds the typed
  program through native `task`/`e`/`dist` bindings, its serde JSON is the custom-text
  format, and the same evaluator runs in the browser and, over borrowed `MjData`, in
  Python, so the browser supports every op, sub-goals, instructions and metadata.
