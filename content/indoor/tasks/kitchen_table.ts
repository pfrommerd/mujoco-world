// K111-K130: table setting and serving.
import {defineTasks, anchor, fx, obj, reg, regs, art, inside, on, open, near, leftOf, stacked, wiped, all, closed, Role, TaskDef} from "./dsl.ts";

const SRC = ["behavior1k", "epic-kitchens", "droid", "alfred"];
const table = (): Record<string, Role> => ({table: anchor("dining_table"), top: reg("table", "top"), place: reg("table", "place_setting")});
const counterIn = (): Role => reg("*", "counter", {kind: "surface", room: "kroom"});

defineTasks([
  {id: "K111", name: "plate_on_placemat", family: "kitchen/table", roles: {...table(), plate: obj("plate"), mat: obj("placemat")},
   init: [on("mat", "place"), on("plate", "top")], goal: stacked("plate", "mat"), instructions: ["put the plate on the placemat"], provenance: SRC},
  {id: "K112", name: "fork_left_knife_right", family: "kitchen/table", roles: {...table(), plate: obj("plate"), fork: obj("fork"), knife: obj("knife")},
   init: [on("plate", "place"), on("fork", "top"), on("knife", "top")], goal: all(leftOf("fork", "plate", "place"), leftOf("plate", "knife", "place")), instructions: ["put the fork to the left of the plate and the knife to the right"], tier: "composite", provenance: SRC},
  {id: "K113", name: "full_place_setting", family: "kitchen/table", roles: {...table(), plate: obj("plate"), fork: obj("fork"), knife: obj("knife"), glass: obj("glass", "cup")},
   init: [on("plate", "top"), on("fork", "top"), on("knife", "top"), on("glass", "top")],
   goal: all(on("plate", "place"), leftOf("fork", "plate", "place"), leftOf("plate", "knife", "place"), near("glass", "plate", 0.3)), instructions: ["set a place at the table with the plate, fork, knife and glass"], tier: "long", provenance: SRC},
  {id: "K114", name: "set_table_for_two", family: "kitchen/table", roles: {table: anchor("dining_table"), places: regs("table", "place_setting"), plates: obj("plate", {n: 2, same: true}), top: reg("table", "top")},
   init: [on("plates", "top")], goal: on("plates", "places"), instructions: ["set the table for two: put a plate at each of two places"], tier: "long", reach: "room", provenance: SRC},
  {id: "K115", name: "glass_at_setting", family: "kitchen/table", roles: {...table(), plate: obj("plate"), glass: obj("glass", "cup")},
   init: [on("plate", "place"), on("glass", "top")], goal: near("glass", "plate", 0.25), instructions: ["put the glass by the plate"], provenance: SRC},
  {id: "K116", name: "napkin_holder_to_table", family: "kitchen/table", roles: {...table(), holder: obj("napkin_holder"), side: fx("sideboard", "base_cabinet"), stop: reg("side", "top")},
   init: [on("holder", "stop")], goal: on("holder", "top"), instructions: ["bring the napkin holder to the table"], reach: "room", provenance: ["behavior1k"]},
  {id: "K117", name: "serving_bowl_to_table", family: "kitchen/table", roles: {...table(), bowl: obj("bowl", "mixing_bowl"), kroom: {role: "room", type: "kitchen"}, counter: counterIn()},
   init: [on("bowl", "counter")], goal: on("bowl", "top"), instructions: ["bring the serving bowl from the kitchen counter to the table"], reach: "house", rooms: ["kitchen", "dining"], provenance: SRC},
  {id: "K118", name: "drink_from_fridge_to_table", family: "kitchen/table", roles: {...table(), fridge: fx("fridge"), shelf: reg("fridge", "fridge", "shelf"), door: art("fridge", "fridge_door"), drink: obj("soda_can", "juice", "milk", "water_bottle")},
   init: [inside("drink", "shelf"), open("door", 1)], goal: on("drink", "top"), instructions: ["get a {drink} from the fridge and put it on the table"], tier: "composite", reach: "house", provenance: SRC},
  {id: "K119", name: "carry_tray_to_table", family: "kitchen/table", roles: {...table(), tray: obj("tray"), cups: obj("cup", {n: 2}), intray: reg("tray", "interior"), kroom: {role: "room", type: "kitchen"}, counter: counterIn()},
   init: [on("tray", "counter"), inside("cups", "intray")], goal: all(on("tray", "top"), inside("cups", "intray")), instructions: ["carry the loaded tray to the table without spilling the cups"], tier: "composite", reach: "house", arms: 2, rooms: ["kitchen", "dining"], provenance: ["behavior1k"]},
  {id: "K120", name: "condiments_to_table", family: "kitchen/table", roles: {...table(), items: obj("ketchup", "condiment_bottle", "spice_jar", {n: 2, distinct: true}), kroom: {role: "room", type: "kitchen"}, counter: counterIn()},
   init: [on("items", "counter")], goal: on("items", "top"), instructions: ["put the condiments on the table"], tier: "composite", reach: "house", rooms: ["kitchen", "dining"], provenance: SRC},
  {id: "K121", name: "clear_plate_to_sink", family: "kitchen/table", roles: {...table(), plate: obj("plate", "bowl"), sink: fx("sink"), basin: reg("sink", "basin")},
   init: [on("plate", "place")], goal: inside("plate", "basin"), instructions: ["clear the {plate} from the table into the sink"], tier: "composite", reach: "house", provenance: SRC},
  {id: "K122", name: "clear_table", family: "kitchen/table", roles: {...table(), items: obj("plate", "bowl", "cup", "glass", "fork", {n: 3}), sink: fx("sink"), basin: reg("sink", "basin")},
   init: [on("items", "top")], goal: inside("items", "basin"), instructions: ["clear the table: take everything to the sink"], tier: "long", reach: "house", provenance: SRC},
  {id: "K123", name: "push_chair_in", family: "kitchen/table", roles: {...table(), chair: obj("dining_chair", {existing: true})},
   goal: near("chair", "top", 0.6), instructions: ["push the chair in under the table"], reach: "room", provenance: ["behavior1k"]},
  {id: "K124", name: "pull_chair_out", family: "kitchen/table", roles: {...table(), chair: obj("dining_chair", {existing: true})},
   goal: {p: "moved", o: "chair", d: 0.2}, instructions: ["pull a chair out from the table"], reach: "room", provenance: ["behavior1k"]},
  {id: "K125", name: "centrepiece_to_centre", family: "kitchen/table", roles: {...table(), piece: obj("vase", "candle", "fruit_bowl", "plant"), centre: reg("table", "top")},
   init: [on("piece", "place")], goal: near("piece", "centre", 0.12), instructions: ["move the {piece} to the middle of the table"], provenance: ["behavior1k"]},
  {id: "K126", name: "pack_lunchbox", family: "kitchen/table", roles: {f: anchor("base_cabinet", "drawer_stack", "island", "dining_table"), top: reg("f", "top"), box: obj("lunchbox"), lid: art("box", "lid"), inside: reg("box", "interior"), food: obj("apple", "toast", "banana", "orange", "butter")},
   init: [on("box", "top"), on("food", "top"), open("lid", 1)], goal: all(inside("food", "inside"), closed("lid")), instructions: ["pack the {food} in the lunchbox and close it"], tier: "composite", provenance: ["behavior1k"]},
  {id: "K127", name: "leftovers_to_fridge", family: "kitchen/table", roles: {fridge: anchor("fridge"), shelf: reg("fridge", "fridge", "shelf"), door: art("fridge", "fridge_door"), box: obj("food_container"), lid: art("box", "lid"), inside: reg("box", "interior"), food: obj("granule", "toast", "egg"), counter: reg("*", "counter", {near: "fridge", kind: "surface"})},
   init: [on("box", "counter"), on("food", "counter"), open("lid", 1), open("door", 1)], goal: all(inside("food", "inside"), closed("lid"), inside("box", "shelf"), closed("door")),
   instructions: ["put the leftovers in the container, close it, and put it in the fridge"], tier: "long", provenance: ["behavior1k", "epic-kitchens"]},
  {id: "K128", name: "fill_glass_from_pitcher", family: "kitchen/table", roles: {...table(), pitcher: obj("pitcher"), glass: obj("glass", "cup"), grains: obj("granule", {n: 5, same: true}), inp: reg("pitcher", "interior"), ing: reg("glass", "interior")},
   init: [on("pitcher", "top"), on("glass", "top"), inside("grains", "inp")], goal: {p: "count", k: 3, xs: [inside("grains", "ing")]}, instructions: ["pour from the pitcher into the glass"], tier: "composite", provenance: ["droid", "epic-kitchens"], tags: ["proxy"]},
  {id: "K129", name: "breakfast_setup", family: "kitchen/table", roles: {...table(), bowl: obj("bowl"), spoon: obj("spoon"), cereal: obj("cereal"), mug: obj("mug"), kroom: {role: "room", type: "kitchen"}, counter: counterIn()},
   init: [on("bowl", "counter"), on("spoon", "counter"), on("cereal", "counter"), on("mug", "counter")], goal: all(on("bowl", "place"), near("spoon", "bowl", 0.25), on("cereal", "top"), on("mug", "top")),
   instructions: ["set up breakfast at the table: bowl, spoon, cereal and a mug"], tier: "long", reach: "house", rooms: ["kitchen", "dining"], provenance: ["behavior1k", "epic-kitchens"]},
  {id: "K130", name: "wipe_table", family: "kitchen/table", roles: {...table(), sponge: obj("sponge", "napkin")},
   init: [on("sponge", "top")], goal: wiped("top", "sponge"), instructions: ["wipe the table"], tier: "composite", provenance: ["behavior1k", "droid"]},
] as TaskDef[]);
void inside; void open; void closed;
