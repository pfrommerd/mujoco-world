// K055-K080: dishes, the dishwasher and the sink.
import {defineTasks, anchor, fx, obj, reg, regs, art, ctl, inside, on, open, closed, turnedOn, turnedOff, pressed, stacked, wiped, seq, all, count, TaskDef, Role} from "./dsl.ts";

const SRC = ["droid", "behavior1k", "robocasa", "epic-kitchens"];
const dw = (): Record<string, Role> => ({dw: anchor("dishwasher"), door: art("dw", "door"), lower: reg("dw", "rack", "lower"), upper: reg("dw", "rack", "upper"),
  racks: regs("dw", "rack"), lowerArt: art("dw", "rack_lower"), upperArt: art("dw", "rack_upper"), counter: reg("*", "counter", {near: "dw", kind: "surface"})});

const load = (id: string, name: string, item: string[], rack: "lower" | "upper" | "racks", text: string[], n = 1): TaskDef => ({
  id, name, family: "kitchen/dishes", roles: {...dw(), item: obj(...item, {n})},
  init: [open("door", 1), open(rack === "upper" ? "upperArt" : "lowerArt", 1), on("item", "counter")],
  goal: inside("item", rack), instructions: text, tier: n > 1 ? "composite" : "atomic", provenance: SRC,
});

const unload = (id: string, name: string, item: string[], from: "lower" | "upper", dest: Record<string, Role>, region: string, extraInit: ReturnType<typeof open>[], text: string[]): TaskDef => ({
  id, name, family: "kitchen/dishes", roles: {...dw(), item: obj(...item), ...dest},
  init: [open("door", 1), open(from === "upper" ? "upperArt" : "lowerArt", 1), inside("item", from), ...extraInit],
  goal: inside("item", region), instructions: text, tier: "composite", reach: "room", provenance: SRC,
});

const sink = (): Record<string, Role> => ({sink: anchor("sink"), basin: reg("sink", "basin"), water: ctl("sink", {drives: "faucet"}), stream: reg("sink", "stream"),
  counter: reg("*", "counter", {near: "sink", kind: "surface"})});

defineTasks([
  load("K055", "load_plate_lower_rack", ["plate"], "lower", ["put the plate in the dishwasher", "load the plate into the lower rack"]),
  load("K056", "load_bowl", ["bowl"], "racks", ["put the bowl in the dishwasher", "load the {item} into the dishwasher"]),
  load("K057", "load_cup_upper_rack", ["cup", "glass", "mug"], "upper", ["put the {item} in the top rack of the dishwasher"]),
  {id: "K058", name: "load_utensils_basket", family: "kitchen/dishes", roles: {...dw(), basket: reg("dw", "utensil_basket"), item: obj("fork", "spoon", "knife", {n: 2, distinct: true})},
   init: [open("door", 1), open("lowerArt", 1), on("item", "counter")], goal: inside("item", "basket"), instructions: ["put the {item} in the dishwasher's utensil basket"], tier: "composite", provenance: SRC},
  {id: "K059", name: "load_place_setting", family: "kitchen/dishes", roles: {...dw(), plate: obj("plate"), bowl: obj("bowl"), cup: obj("cup", "glass"), basket: reg("dw", "utensil_basket"), fork: obj("fork")},
   init: [open("door", 1), open("lowerArt", 1), open("upperArt", 1), on("plate", "counter"), on("bowl", "counter"), on("cup", "counter"), on("fork", "counter")],
   goal: all(inside("plate", "lower"), inside("bowl", "racks"), inside("cup", "upper"), inside("fork", "basket")), instructions: ["load a whole place setting into the dishwasher", "put the plate, bowl, cup and fork in the dishwasher"], tier: "long", provenance: SRC},
  {id: "K060", name: "clear_counter_into_dishwasher", family: "kitchen/dishes", roles: {...dw(), items: obj("plate", "bowl", "cup", "mug", {n: 3})},
   init: [open("door", 1), open("lowerArt", 1), open("upperArt", 1), on("items", "counter")], goal: all(inside("items", "racks"), closed("lowerArt"), closed("upperArt"), closed("door")),
   instructions: ["clear the dishes off the counter into the dishwasher and close it", "load all the dirty dishes and shut the dishwasher"], tier: "long", provenance: SRC},
  unload("K061", "unload_plates_to_cabinet", ["plate"], "lower", {cab: fx("base_cabinet", "wall_cabinet"), shelf: reg("cab", "shelf"), cabDoor: art("cab", "door")}, "shelf", [open("cabDoor", 1)], ["put the clean plate from the dishwasher in the cabinet"]),
  unload("K062", "unload_cups_to_wall_cabinet", ["cup", "glass", "mug"], "upper", {cab: fx("wall_cabinet"), shelf: reg("cab", "shelf"), cabDoor: art("cab", "door")}, "shelf", [open("cabDoor", 1)], ["put the {item} from the dishwasher into the upper cabinet"]),
  unload("K063", "unload_utensils_to_organiser", ["fork", "spoon", "knife"], "lower", {ds: fx("drawer_stack"), slot: regs("ds", "organiser"), dr: art("ds", "drawer")}, "slot", [open("dr", 1)], ["put the {item} from the dishwasher in the drawer organiser"]),
  {id: "K064", name: "unload_dishwasher", family: "kitchen/dishes", roles: {...dw(), plates: obj("plate", "bowl", {n: 2, distinct: true}), cup: obj("cup", "mug"), cab: fx("base_cabinet", "wall_cabinet"), shelf: regs("cab", "shelf"), cabDoor: art("cab", "door")},
   init: [open("door", 1), open("lowerArt", 1), open("upperArt", 1), inside("plates", "racks"), inside("cup", "upper"), open("cabDoor", 1)],
   goal: all(inside("plates", "shelf"), inside("cup", "shelf")), instructions: ["unload the dishwasher into the cabinet", "put away the clean dishes"], tier: "long", reach: "room", provenance: SRC},
  {id: "K065", name: "dirty_dish_to_sink", family: "kitchen/dishes", roles: {...sink(), item: obj("plate", "bowl", "mug", "cup")},
   init: [on("item", "counter")], goal: inside("item", "basin"), instructions: ["put the dirty {item} in the sink"], provenance: SRC},
  {id: "K066", name: "rinse_dish", family: "kitchen/dishes", roles: {...sink(), item: obj("plate", "bowl", "cup", "mug")},
   init: [on("item", "counter"), turnedOff("water")], goal: seq(turnedOn("water"), all(inside("item", "stream"), turnedOn("water"))), instructions: ["rinse the {item} under the faucet", "turn on the water and hold the {item} under it"], tier: "composite", provenance: ["epic-kitchens", "behavior1k"], tags: ["proxy"]},
  {id: "K067", name: "sink_to_drying_rack", family: "kitchen/dishes", roles: {...sink(), rack: fx("dish_rack"), slot: reg("rack", "drying_rack"), item: obj("plate", "bowl", "cup")},
   init: [inside("item", "basin")], goal: inside("item", "slot"), instructions: ["move the {item} from the sink to the drying rack"], provenance: ["behavior1k"]},
  {id: "K068", name: "drying_rack_to_cabinet", family: "kitchen/dishes", roles: {rack: anchor("dish_rack"), slot: reg("rack", "drying_rack"), cab: fx("wall_cabinet", "base_cabinet"), shelf: reg("cab", "shelf"), door: art("cab", "door"), item: obj("plate", "bowl", "cup")},
   init: [inside("item", "slot"), open("door", 1)], goal: inside("item", "shelf"), instructions: ["put the dry {item} away in the cabinet"], reach: "room", provenance: ["behavior1k"]},
  {id: "K069", name: "rinse_then_load", family: "kitchen/dishes", roles: {...sink(), ...dw(), sink: fx("sink"), item: obj("plate", "bowl")},
   init: [on("item", "counter"), turnedOff("water"), open("door", 1), open("lowerArt", 1)], goal: seq(all(inside("item", "stream"), turnedOn("water")), all(inside("item", "racks"), turnedOff("water"))),
   instructions: ["rinse the {item}, turn the water off, and load it in the dishwasher"], tier: "long", reach: "room", provenance: SRC, tags: ["proxy"]},
  {id: "K070", name: "load_detergent_pod", family: "kitchen/dishes", roles: {...dw(), pod: obj("detergent_pod"), cup: reg("dw", "detergent_cup"), flap: art("dw", "flap")},
   init: [open("door", 1), on("pod", "counter"), open("flap", 1)], goal: all(inside("pod", "cup"), closed("flap")), instructions: ["put a detergent pod in the dishwasher and close the flap"], tier: "composite", provenance: ["behavior1k"]},
  {id: "K071", name: "close_and_start_dishwasher", family: "kitchen/dishes", roles: {...dw(), start: ctl("dw", {drives: "dishwasher"})},
   init: [open("door", 0.3)], goal: seq(closed("door"), pressed("start", closed("door"))), instructions: ["close the dishwasher and start it"], tier: "composite", provenance: ["behavior1k", "robocasa"]},
  {id: "K072", name: "scrub_pan", family: "kitchen/dishes", roles: {...sink(), pan: obj("pan", "pot"), sponge: obj("sponge"), inpan: reg("pan", "interior")},
   init: [inside("pan", "basin"), on("sponge", "counter")], goal: inside("sponge", "inpan"), instructions: ["scrub the {pan} with the sponge"], tier: "composite", provenance: ["epic-kitchens"]},
  {id: "K073", name: "wipe_counter", family: "kitchen/dishes", roles: {f: anchor("base_cabinet", "drawer_stack", "island"), top: reg("f", "counter"), sponge: obj("sponge")},
   init: [on("sponge", "top")], goal: wiped("top", "sponge"), instructions: ["wipe the counter with the sponge", "clean the countertop"], tier: "composite", provenance: ["droid", "behavior1k"]},
  {id: "K074", name: "wipe_spill_by_sink", family: "kitchen/dishes", roles: {...sink(), side: reg("sink", "sink_side"), sponge: obj("sponge")},
   init: [on("sponge", "counter")], goal: wiped("side", "sponge", 0.5), instructions: ["wipe up the spill next to the sink"], tier: "composite", provenance: ["droid"], tags: ["proxy"]},
  {id: "K075", name: "sponge_to_holder", family: "kitchen/dishes", roles: {...sink(), sponge: obj("sponge"), holder: obj("soap_dish"), slot: reg("holder", "interior")},
   init: [inside("sponge", "basin"), on("holder", "counter")], goal: inside("sponge", "slot"), instructions: ["put the sponge back in its holder"], provenance: ["behavior1k"]},
  {id: "K076", name: "dish_soap_to_sink_back", family: "kitchen/dishes", roles: {...sink(), soap: obj("dish_soap"), side: reg("sink", "sink_side")},
   init: [on("soap", "counter")], goal: on("soap", "side"), instructions: ["put the dish soap back next to the sink"], provenance: ["behavior1k"]},
  {id: "K077", name: "plug_sink_drain", family: "kitchen/dishes", roles: {...sink(), plug: obj("plug"), drain: reg("sink", "drain")},
   init: [on("plug", "counter")], goal: on("plug", "drain"), instructions: ["put the plug in the sink drain"], provenance: ["behavior1k"]},
  {id: "K078", name: "clear_the_sink", family: "kitchen/dishes", roles: {...sink(), items: obj("plate", "bowl", "cup", "mug", "fork", {n: 3})},
   init: [inside("items", "basin")], goal: on("items", "counter"), instructions: ["take everything out of the sink", "empty the sink onto the counter"], tier: "long", provenance: SRC},
  {id: "K079", name: "sort_utensils", family: "kitchen/dishes", roles: {ds: anchor("drawer_stack"), dr: art("ds", "drawer"), s0: reg("ds", "slot0"), s1: reg("ds", "slot1"), s2: reg("ds", "slot2"), fork: obj("fork"), spoon: obj("spoon"), knife: obj("knife"), counter: reg("*", "counter", {near: "ds", kind: "surface"})},
   init: [open("dr", 1), on("fork", "counter"), on("spoon", "counter"), on("knife", "counter")], goal: all(inside("fork", "s0"), inside("spoon", "s1"), inside("knife", "s2")),
   instructions: ["sort the fork, spoon and knife into the organiser, one per compartment", "put the fork in the first slot, the spoon in the second and the knife in the third"], tier: "long", provenance: ["behavior1k"]},
  {id: "K080", name: "stack_plates_by_size", family: "kitchen/dishes", roles: {f: anchor("base_cabinet", "drawer_stack", "island"), top: regs("*", "counter", {near: "f", kind: "surface"}), big: obj("plate"), small: obj("plate")},
   init: [on("big", "top"), on("small", "top")], goal: stacked("small", "big"), instructions: ["stack the plates", "put one plate on top of the other"], tier: "composite", provenance: ["bridge"]},
]);
void count; void closed;
