// K001-K024: kitchen doors, drawers, racks and controls.
import {defineTasks, anchor, art, ctl, open, closed, turnedOn, turnedOff, pressed, setTo, TaskDef} from "./dsl.ts";

const SRC = ["droid", "bridge", "robocasa", "epic-kitchens"];

/// An open/close pair for an articulation of a fixture.
function pair(ids: [string, string], fixture: string[], artTags: string[], noun: string, extra: Partial<TaskDef> = {}): TaskDef[] {
  const roles = {f: anchor(...fixture), a: art("f", ...artTags)};
  return [
    {id: ids[0], name: `open_${noun.replace(/ /g, "_")}`, family: "kitchen/articulation", roles, init: [closed("a")], goal: open("a"),
     instructions: [`open the ${noun}`, `pull the ${noun} open`, `open the {f}`], provenance: SRC, ...extra},
    {id: ids[1], name: `close_${noun.replace(/ /g, "_")}`, family: "kitchen/articulation", roles, init: [open("a")], goal: closed("a"),
     instructions: [`close the ${noun}`, `shut the ${noun}`, `push the ${noun} closed`], provenance: SRC, ...extra},
  ];
}

defineTasks([
  ...pair(["K001", "K002"], ["base_cabinet", "sink", "corner_unit"], ["door"], "base cabinet door"),
  ...pair(["K003", "K004"], ["wall_cabinet"], ["door"], "wall cabinet door"),
  ...pair(["K005", "K006"], ["drawer_stack", "base_cabinet"], ["drawer"], "drawer"),
  ...pair(["K007", "K008"], ["fridge"], ["fridge_door"], "fridge door"),
  ...pair(["K009", "K010"], ["fridge"], ["freezer"], "freezer"),
  ...pair(["K011", "K012"], ["microwave"], ["door"], "microwave door"),
  ...pair(["K013", "K014"], ["range"], ["door"], "oven door"),
  ...pair(["K015", "K016"], ["dishwasher"], ["door"], "dishwasher door"),
  {id: "K017", name: "pull_out_dishwasher_rack", family: "kitchen/articulation",
   roles: {f: anchor("dishwasher"), door: art("f", "door"), a: art("f", "rack")}, init: [open("door", 1), closed("a")], goal: open("a"),
   instructions: ["pull out the dishwasher rack", "slide the {a} out"], provenance: SRC},
  {id: "K018", name: "push_in_dishwasher_rack", family: "kitchen/articulation",
   roles: {f: anchor("dishwasher"), door: art("f", "door"), a: art("f", "rack")}, init: [open("door", 1), open("a")], goal: closed("a"),
   instructions: ["push the dishwasher rack back in", "slide the {a} in"], provenance: SRC},
  {id: "K019", name: "turn_on_faucet", family: "kitchen/articulation", roles: {f: anchor("sink"), c: ctl("f", {drives: "faucet"})},
   init: [turnedOff("c")], goal: turnedOn("c"), instructions: ["turn on the faucet", "turn the water on"], provenance: SRC},
  {id: "K020", name: "turn_off_faucet", family: "kitchen/articulation", roles: {f: anchor("sink"), c: ctl("f", {drives: "faucet"})},
   init: [turnedOn("c")], goal: turnedOff("c"), instructions: ["turn off the faucet", "turn the water off"], provenance: SRC},
  {id: "K021", name: "swivel_faucet_spout", family: "kitchen/articulation", roles: {f: anchor("sink"), a: art("f", "spout")},
   init: [setTo("a", 0)], goal: setTo("a", 1), instructions: ["swing the faucet spout over to the side", "turn the spout toward the other basin"], provenance: ["robocasa"]},
  {id: "K022", name: "turn_on_burner", family: "kitchen/articulation", roles: {f: anchor("range", "cooktop"), c: ctl("f", {drives: "burner"})},
   init: [turnedOff("c")], goal: turnedOn("c"), instructions: ["turn on a burner", "turn the stove knob on"], provenance: SRC},
  {id: "K023", name: "turn_off_burner", family: "kitchen/articulation", roles: {f: anchor("range", "cooktop"), c: ctl("f", {drives: "burner"})},
   init: [turnedOn("c")], goal: turnedOff("c"), instructions: ["turn off the burner", "turn the stove knob off"], provenance: SRC},
  {id: "K024", name: "press_microwave_start", family: "kitchen/articulation",
   roles: {f: anchor("microwave"), door: art("f", "door"), c: ctl("f", {drives: "microwave", kind: "press"})},
   init: [closed("door")], goal: pressed("c", closed("door")), instructions: ["press start on the microwave", "start the microwave"], provenance: ["robocasa", "droid"]},
]);
