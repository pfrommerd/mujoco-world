// C001-C018: commercial-space tasks (workshop, stockroom, retail, clinic).
// Synthetic additions: the room types have no real-world dataset counterpart,
// so these tasks carry no `provenance`.
import {defineTasks, anchor, fx, obj, reg, art, inside, on, open, closed, all} from "./dsl.ts";

const chest = () => ({tc: anchor("tool_chest"), dr: art("tc", "drawer")});

defineTasks([
  // ---- workshop
  {id: "C001", name: "open_tool_chest_drawer", family: "workshop/articulation", roles: chest(), init: [closed("dr")], goal: open("dr"), instructions: ["open the tool chest drawer"]},
  {id: "C002", name: "close_tool_chest_drawer", family: "workshop/articulation", roles: chest(), init: [open("dr")], goal: closed("dr"), instructions: ["close the tool chest drawer"]},
  {id: "C003", name: "supply_to_workbench", family: "workshop/storage", roles: {wb: anchor("workbench"), top: reg("wb", "workbench_top"), item: obj("supply_box", "package", "flap_box", {floor: true})},
   init: [], goal: on("item", "top"), instructions: ["put the {item} on the workbench"]},
  {id: "C004", name: "workbench_to_chest_drawer", family: "workshop/storage", roles: {wb: anchor("workbench"), top: reg("wb", "workbench_top"), tc: fx("tool_chest"), dr: art("tc", "drawer"), box: reg("tc", "drawer"), item: obj("supply_box", "package")},
   init: [on("item", "top")], goal: all(inside("item", "box"), closed("dr")), instructions: ["put the {item} in a tool chest drawer and close it"], tier: "composite", reach: "room"},
  {id: "C005", name: "chest_drawer_to_workbench", family: "workshop/storage", roles: {wb: fx("workbench"), top: reg("wb", "workbench_top"), tc: anchor("tool_chest"), dr: art("tc", "drawer"), box: reg("tc", "drawer"), item: obj("supply_box", "package")},
   init: [open("dr", 1), inside("item", "box")], goal: all(on("item", "top"), closed("dr")), instructions: ["take the {item} out of the drawer, put it on the workbench, and close the drawer"], tier: "composite", reach: "room"},
  {id: "C006", name: "small_parts_to_pegboard_tray", family: "workshop/storage", roles: {pb: anchor("pegboard"), tray: reg("pb", "tray"), item: obj("pen", "marker", "tape_dispenser", {floor: true})},
   init: [], goal: inside("item", "tray"), instructions: ["put the {item} in the pegboard tray"]},

  // ---- stockroom
  {id: "C007", name: "pallet_to_rack", family: "stockroom/stocking", roles: {rack: anchor("pallet_rack"), lvl: reg("rack", "level0"), pl: fx("pallet"), ptop: reg("pl", "pallet_top"), item: obj("supply_box", "package", "flap_box")},
   init: [on("item", "ptop")], goal: inside("item", "lvl"), instructions: ["move the {item} from the pallet onto the rack shelf"], tier: "composite", reach: "room"},
  {id: "C008", name: "rack_to_pallet", family: "stockroom/stocking", roles: {rack: anchor("pallet_rack"), lvl: reg("rack", "level0"), pl: fx("pallet"), ptop: reg("pl", "pallet_top"), item: obj("supply_box", "package", "flap_box")},
   init: [inside("item", "lvl")], goal: on("item", "ptop"), instructions: ["take the {item} off the rack shelf and put it on the pallet"], tier: "composite", reach: "room"},
  {id: "C009", name: "crate_to_rack", family: "stockroom/stocking", roles: {rack: anchor("pallet_rack"), lvl: reg("rack", "level0"), cr: fx("crate"), cin: reg("cr", "interior"), item: obj("supply_box", "package", "flap_box")},
   init: [inside("item", "cin")], goal: inside("item", "lvl"), instructions: ["move the {item} from the crate onto the rack shelf"], tier: "composite", reach: "room"},
  {id: "C010", name: "pallet_to_crate", family: "stockroom/stocking", roles: {cr: anchor("crate"), cin: reg("cr", "interior"), pl: fx("pallet"), ptop: reg("pl", "pallet_top"), item: obj("supply_box", "package", "flap_box")},
   init: [on("item", "ptop")], goal: inside("item", "cin"), instructions: ["move the {item} from the pallet into the crate"], tier: "composite", reach: "room"},

  // ---- retail
  {id: "C011", name: "restock_gondola", family: "retail/stocking", roles: {g: anchor("gondola_shelf"), lvl: reg("g", "level1"), item: obj("cereal", "canned_food", "cracker_box", "package", {floor: true})},
   init: [], goal: inside("item", "lvl"), instructions: ["put the {item} on the shelf"]},
  {id: "C012", name: "gondola_to_checkout", family: "retail/checkout", roles: {g: anchor("gondola_shelf"), lvl: reg("g", "level1"), cc: fx("checkout_counter"), ctop: reg("cc", "checkout_top"), item: obj("cereal", "canned_food", "cracker_box", "package")},
   init: [inside("item", "lvl")], goal: on("item", "ctop"), instructions: ["take the {item} off the shelf and put it on the checkout counter"], tier: "composite", reach: "room"},
  {id: "C013", name: "open_register_drawer", family: "retail/checkout", roles: {cc: anchor("checkout_counter"), dr: art("cc", "drawer")}, init: [closed("dr")], goal: open("dr"), instructions: ["open the register drawer"]},
  {id: "C014", name: "close_register_drawer", family: "retail/checkout", roles: {cc: anchor("checkout_counter"), dr: art("cc", "drawer")}, init: [open("dr")], goal: closed("dr"), instructions: ["close the register drawer"]},

  // ---- clinic
  {id: "C015", name: "open_med_cabinet_drawer", family: "clinic/articulation", roles: {mc: anchor("medical_cabinet"), dr: art("mc", "drawer")}, init: [closed("dr")], goal: open("dr"), instructions: ["open the medical cabinet drawer"]},
  {id: "C016", name: "close_med_cabinet_drawer", family: "clinic/articulation", roles: {mc: anchor("medical_cabinet"), dr: art("mc", "drawer")}, init: [open("dr")], goal: closed("dr"), instructions: ["close the medical cabinet drawer"]},
  {id: "C017", name: "supply_to_exam_table", family: "clinic/supplies", roles: {et: anchor("exam_table"), top: reg("et", "exam_top"), item: obj("pill_bottle", "tissue_box", {floor: true})},
   init: [], goal: on("item", "top"), instructions: ["put the {item} on the examination table"]},
  {id: "C018", name: "exam_table_to_med_cabinet", family: "clinic/supplies", roles: {et: anchor("exam_table"), top: reg("et", "exam_top"), mc: fx("medical_cabinet"), dr: art("mc", "drawer"), box: reg("mc", "drawer"), item: obj("pill_bottle", "tissue_box")},
   init: [on("item", "top")], goal: all(inside("item", "box"), closed("dr")), instructions: ["put the {item} in the medical cabinet drawer and close it"], tier: "composite", reach: "room"},
]);
