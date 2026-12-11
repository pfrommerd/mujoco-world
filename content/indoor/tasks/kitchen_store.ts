// K025-K054: pick, place and store in the kitchen.
import {defineTasks, anchor, fx, obj, reg, regs, art, inside, on, open, closed, stacked, TaskDef, all, Role} from "./dsl.ts";

const SRC = ["droid", "bridge", "robocasa", "epic-kitchens", "behavior1k"];
const GROCERY = ["tag:pantry_item", "cereal", "cracker_box", "canned_food", "jar", "tea_box"];
const SMALL = ["tag:fruit", "tag:vegetable", "can", "cup", "mug", "bottle", "sponge", "jar"];

type Spot = {roles: Record<string, Role>; region: string; door?: string};

/// A pick-and-place task from region `from` to region `to`, anchored at `at`.
function move(id: string, name: string, item: string[], from: Spot, to: Spot, instructions: string[], extra: Partial<TaskDef> = {}): TaskDef {
  const roles: Record<string, Role> = {item: obj(...item), ...from.roles, ...to.roles};
  const init = [on("item", from.region)];
  const goal = [inside("item", to.region)];
  if (from.door) init.push(open(from.door, 1));
  if (to.door) init.push(open(to.door, 1));
  return {id, name, family: "kitchen/store", roles, init, goal: goal.length === 1 ? goal[0] : all(...goal), instructions, provenance: SRC, ...extra};
}

const counter = (near = "f"): Spot => ({roles: {counter: reg("*", "counter", {near, kind: "surface"})}, region: "counter"});
const counterAt = (): Spot => ({roles: {counter: regs("*", "counter", {kind: "surface"})}, region: "counter"});
const cabinet = (kinds = ["base_cabinet"]): Spot => ({roles: {f: anchor(...kinds), shelf: reg("f", "shelf"), door: art("f", "door")}, region: "shelf", door: "door"});
const drawer = (): Spot => ({roles: {f: anchor("drawer_stack", "base_cabinet"), dr: art("f", "drawer"), box: reg("f", "drawer")}, region: "box", door: "dr"});

defineTasks([
  move("K025", "counter_to_base_cabinet", SMALL, counter(), cabinet(["base_cabinet", "corner_unit"]), ["put the {item} in the cabinet", "store the {item} in the {f}"]),
  {id: "K026", name: "base_cabinet_to_counter", family: "kitchen/store",
   roles: {item: obj(...SMALL), f: anchor("base_cabinet"), shelf: reg("f", "shelf"), door: art("f", "door"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [inside("item", "shelf"), open("door", 1)], goal: on("item", "counter"), instructions: ["take the {item} out of the cabinet and put it on the counter", "get the {item} from the {f}"], provenance: SRC},
  move("K027", "counter_to_drawer", ["fork", "spoon", "knife", "spatula", "sponge", "tag:stationery"], counter(), drawer(), ["put the {item} in the drawer", "place the {item} into the open drawer"]),
  {id: "K028", name: "drawer_to_counter", family: "kitchen/store",
   roles: {item: obj("fork", "spoon", "knife", "spatula", "sponge"), f: anchor("drawer_stack", "base_cabinet"), dr: art("f", "drawer"), box: reg("f", "drawer"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [inside("item", "box"), open("dr", 1)], goal: on("item", "counter"), instructions: ["take the {item} out of the drawer", "put the {item} from the drawer on the counter"], provenance: SRC},
  move("K029", "counter_to_wall_cabinet", ["cup", "glass", "mug", "bowl", "jar"], counter(), cabinet(["wall_cabinet"]), ["put the {item} in the upper cabinet", "store the {item} in the wall cabinet"], {reach: "room"}),
  {id: "K030", name: "item_to_fridge_shelf", family: "kitchen/store",
   roles: {item: obj("tag:fridgable"), f: anchor("fridge"), shelf: reg("f", "fridge", "shelf"), door: art("f", "fridge_door"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [on("item", "counter"), open("door", 1)], goal: inside("item", "shelf"), instructions: ["put the {item} in the fridge", "place the {item} on a fridge shelf"], provenance: SRC},
  {id: "K031", name: "fridge_to_counter", family: "kitchen/store",
   roles: {item: obj("tag:fridgable"), f: anchor("fridge"), shelf: reg("f", "fridge", "shelf"), door: art("f", "fridge_door"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [inside("item", "shelf"), open("door", 1)], goal: on("item", "counter"), instructions: ["take the {item} out of the fridge", "get the {item} from the fridge and put it on the counter"], provenance: SRC},
  {id: "K032", name: "item_to_fridge_door_bin", family: "kitchen/store",
   roles: {item: obj("bottle", "ketchup", "condiment_bottle", "juice", "milk", "jar"), f: anchor("fridge"), bin: reg("f", "door_bin", "fridge"), door: art("f", "fridge_door"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [on("item", "counter"), open("door", 1)], goal: inside("item", "bin"), instructions: ["put the {item} in the fridge door", "store the {item} in a door bin of the fridge"], provenance: ["behavior1k", "robocasa"]},
  {id: "K033", name: "produce_to_crisper", family: "kitchen/store",
   roles: {item: obj("tag:produce"), f: anchor("fridge"), box: reg("f", "crisper"), door: art("f", "fridge_door"), dr: art("f", "crisper"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [on("item", "counter"), open("door", 1), open("dr", 1)], goal: all(inside("item", "box"), closed("dr")), instructions: ["put the {item} in the crisper drawer and close it", "store the {item} in the vegetable drawer"], tier: "composite", provenance: ["behavior1k"]},
  {id: "K034", name: "frozen_item_to_freezer", family: "kitchen/store",
   roles: {item: obj("tag:freezable", "butter", "food_container", "ice_cube_tray"), f: anchor("fridge"), box: reg("f", "freezer"), door: art("f", "freezer"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [on("item", "counter"), open("door", 1)], goal: all(inside("item", "box"), closed("door")), instructions: ["put the {item} in the freezer and close it", "freeze the {item}"], tier: "composite", provenance: ["behavior1k", "epic-kitchens"]},
  move("K035", "counter_to_sink", ["tag:dish", "pot", "pan", "tag:utensil"], counter(), {roles: {f: anchor("sink"), basin: reg("f", "basin")}, region: "basin"}, ["put the {item} in the sink", "move the {item} into the sink"]),
  {id: "K036", name: "sink_to_counter", family: "kitchen/store",
   roles: {item: obj("tag:dish", "tag:fruit"), f: anchor("sink"), basin: reg("f", "basin"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [inside("item", "basin")], goal: on("item", "counter"), instructions: ["take the {item} out of the sink", "put the {item} from the sink on the counter"], provenance: SRC},
  {id: "K037", name: "item_to_microwave", family: "kitchen/store",
   roles: {item: obj("tag:microwavable", "bowl", "mug", "food_container"), f: anchor("microwave"), box: reg("f", "microwave"), door: art("f", "door"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [on("item", "counter"), open("door", 1)], goal: inside("item", "box"), instructions: ["put the {item} in the microwave", "place the {item} inside the microwave"], provenance: SRC},
  {id: "K038", name: "microwave_to_counter", family: "kitchen/store",
   roles: {item: obj("bowl", "mug", "food_container", "plate"), f: anchor("microwave"), box: reg("f", "microwave"), door: art("f", "door"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [inside("item", "box"), open("door", 1)], goal: on("item", "counter"), instructions: ["take the {item} out of the microwave", "get the {item} from the microwave"], provenance: SRC},
  {id: "K039", name: "pan_to_burner", family: "kitchen/store",
   roles: {item: obj("pan", "pot"), f: anchor("range", "cooktop"), burner: reg("f", "burner"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [on("item", "counter")], goal: on("item", "burner"), instructions: ["put the {item} on the stove", "move the {item} onto a burner"], provenance: SRC},
  {id: "K040", name: "pan_to_counter", family: "kitchen/store",
   roles: {item: obj("pan", "pot"), f: anchor("range", "cooktop"), burner: reg("f", "burner"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [on("item", "burner")], goal: on("item", "counter"), instructions: ["take the {item} off the stove", "move the {item} from the burner to the counter"], provenance: SRC},
  move("K041", "item_to_pantry", GROCERY, counter(), {roles: {f: anchor("pantry"), shelf: reg("f", "pantry", "shelf"), door: art("f", "door")}, region: "shelf", door: "door"}, ["put the {item} in the pantry", "store the {item} on a pantry shelf"]),
  move("K042", "can_to_corner_unit", ["canned_food", "can", "jar"], counter(), {roles: {f: anchor("corner_unit"), shelf: reg("f", "corner"), door: art("f", "door")}, region: "shelf", door: "door"}, ["put the {item} in the corner cabinet"]),
  move("K043", "spice_to_rack", ["spice_jar", "jar"], counter(), {roles: {f: anchor("spice_rack"), shelf: reg("f", "spice_rack")}, region: "shelf"}, ["put the {item} on the spice rack", "return the {item} to the rack"]),
  move("K044", "bottle_to_top_shelf", ["bottle", "olive_oil", "wine", "water_bottle"], counter(), {roles: {f: anchor("wall_cabinet"), shelf: reg("f", "shelf", "level1"), door: art("f", "door")}, region: "shelf", door: "door"}, ["put the {item} on the top shelf of the cabinet", "store the {item} up high"], {reach: "room"}),
  {id: "K045", name: "counter_to_island", family: "kitchen/store",
   roles: {item: obj(...SMALL), f: fx("sink", "range", "drawer_stack"), isl: anchor("island"), counter: reg("f", "counter"), top: reg("isl", "island")},
   init: [on("item", "counter")], goal: on("item", "top"), instructions: ["bring the {item} to the island", "move the {item} from the counter to the island"], reach: "room", provenance: ["robocasa"]},
  {id: "K046", name: "fruit_to_bowl", family: "kitchen/store",
   roles: {item: obj("tag:fruit"), bowl: obj("fruit_bowl", "bowl"), f: anchor("base_cabinet", "drawer_stack", "island"), counter: reg("f", "counter"), inbowl: reg("bowl", "interior")},
   init: [on("bowl", "counter"), on("item", "counter")], goal: inside("item", "inbowl"), instructions: ["put the {item} in the {bowl}", "place the {item} into the fruit bowl"], provenance: ["droid", "bridge"]},
  move("K047", "bread_to_bread_box", ["bread", "baguette", "toast"], counter(), {roles: {f: anchor("bread_box"), box: reg("f", "bread_box"), door: art("f", "lid")}, region: "box", door: "door"}, ["put the {item} in the bread box"]),
  move("K048", "utensil_to_crock", ["spatula", "ladle", "spoon"], counterAt(), {roles: {f: anchor("base_cabinet", "drawer_stack"), top: reg("f", "counter"), crock: obj("utensil_crock"), inside: reg("crock", "interior")}, region: "inside"}, ["put the {item} in the utensil holder"]),
  move("K049", "knife_to_block", ["knife"], counter(), {roles: {f: anchor("knife_block"), slot: reg("f", "knife_block")}, region: "slot"}, ["put the knife in the knife block", "slide the knife into the block"]),
  move("K050", "mug_to_mug_tree", ["mug"], counter(), {roles: {f: anchor("mug_tree"), hook: regs("f", "hook")}, region: "hook"}, ["hang the {item} on the mug tree"]),
  {id: "K051", name: "lid_onto_pot", family: "kitchen/store",
   roles: {pot: obj("pot"), lid: obj("lid"), f: anchor("range", "cooktop"), burner: reg("f", "burner"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [on("pot", "burner"), on("lid", "counter")], goal: stacked("lid", "pot"), instructions: ["put the lid on the pot", "cover the pot"], provenance: ["epic-kitchens", "behavior1k"]},
  {id: "K052", name: "lid_off_pot", family: "kitchen/store",
   roles: {pot: obj("pot"), lid: obj("lid"), f: anchor("range", "cooktop"), burner: reg("f", "burner"), inpot: reg("pot", "interior"), counter: reg("*", "counter", {near: "f", kind: "surface"})},
   init: [on("pot", "burner"), {p: "stacked", a: "lid", b: "pot"}], goal: on("lid", "counter"), instructions: ["take the lid off the pot and set it on the counter"], provenance: ["epic-kitchens"]},
  {id: "K053", name: "stack_bowls", family: "kitchen/store",
   roles: {a: obj("bowl"), b: obj("bowl"), inb: reg("b", "interior"), f: anchor("base_cabinet", "drawer_stack", "island"), counter: reg("f", "counter")},
   init: [on("a", "counter"), on("b", "counter")], goal: inside("a", "inb"), instructions: ["stack the bowls", "put one bowl inside the other"], provenance: ["bridge", "droid"]},
  {id: "K054", name: "nest_cups", family: "kitchen/store",
   roles: {a: obj("cup"), b: obj("cup"), inb: reg("b", "interior"), f: anchor("base_cabinet", "drawer_stack", "island"), counter: reg("f", "counter")},
   init: [on("a", "counter"), on("b", "counter")], goal: inside("a", "inb"), instructions: ["nest the cups", "stack one cup in the other"], provenance: ["bridge"]},
]);
