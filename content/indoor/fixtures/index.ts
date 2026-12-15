// The fixture registry: every fixture kind, the rooms it belongs to and how it is
// placed (in a kitchen wall run, against a wall, free-standing, mounted on a wall, or on
// a host surface such as a countertop or desk).
import {KITCHEN, Make} from "./kitchen.tsx";
import {HOME} from "./home.tsx";
import {UTILITY} from "./utility.tsx";
import {FURNITURE} from "./furniture.tsx";
import {COMMERCIAL} from "./commercial.tsx";
import {shapeSorter} from "./toys.tsx";
import type {RoomType} from "../plan/program.ts";

export type Placement = "run" | "wall" | "free" | "wallmount" | "counter" | "arch";

export type Kind = {
  make: Make;
  rooms: RoomType[];
  place: Placement;
  /// For counter fixtures: host fixture tags that can carry it.
  hosts?: string[];
  /// Tall fixtures cannot stand under windows.
  tall?: boolean;
};

const K = (make: Make, place: Placement, rooms: RoomType[], extra: Partial<Kind> = {}): Kind => ({make, place, rooms, ...extra});
const COUNTER = ["counter"];

export const KINDS: Record<string, Kind> = {
  // Kitchen run modules.
  base_cabinet: K(KITCHEN.base_cabinet, "run", ["kitchen", "commercial_kitchen"]),
  drawer_stack: K(KITCHEN.drawer_stack, "run", ["kitchen", "commercial_kitchen"]),
  corner_unit: K(KITCHEN.corner_unit, "run", ["kitchen", "commercial_kitchen"]),
  sink: K(KITCHEN.sink, "run", ["kitchen", "commercial_kitchen"]),
  dishwasher: K(KITCHEN.dishwasher, "run", ["kitchen", "commercial_kitchen"]),
  range: K(KITCHEN.range, "run", ["kitchen", "commercial_kitchen"]),
  cooktop: K(KITCHEN.cooktop, "run", ["kitchen", "commercial_kitchen"]),
  fridge: K(KITCHEN.fridge, "run", ["kitchen", "commercial_kitchen"], {tall: true}),
  pantry: K(KITCHEN.pantry, "run", ["kitchen", "commercial_kitchen"], {tall: true}),
  wall_cabinet: K(KITCHEN.wall_cabinet, "wallmount", ["kitchen", "commercial_kitchen"]),
  hood: K(KITCHEN.hood, "wallmount", ["kitchen", "commercial_kitchen"]),
  island: K(KITCHEN.island, "free", ["kitchen", "commercial_kitchen"]),
  spice_rack: K(KITCHEN.spice_rack, "wallmount", ["kitchen", "commercial_kitchen"]),
  // Countertop appliances.
  microwave: K(KITCHEN.microwave, "counter", ["kitchen", "commercial_kitchen"], {hosts: COUNTER}),
  toaster: K(KITCHEN.toaster, "counter", ["kitchen"], {hosts: COUNTER}),
  toaster_oven: K(KITCHEN.toaster_oven, "counter", ["kitchen"], {hosts: COUNTER}),
  coffee_machine: K(KITCHEN.coffee_machine, "counter", ["kitchen", "office", "commercial_kitchen"], {hosts: COUNTER}),
  kettle_base: K(KITCHEN.kettle_base, "counter", ["kitchen"], {hosts: COUNTER}),
  blender: K(KITCHEN.blender, "counter", ["kitchen"], {hosts: COUNTER}),
  stand_mixer: K(KITCHEN.stand_mixer, "counter", ["kitchen"], {hosts: COUNTER}),
  dish_rack: K(KITCHEN.dish_rack, "counter", ["kitchen"], {hosts: ["sink_side", "counter"]}),
  knife_block: K(KITCHEN.knife_block, "counter", ["kitchen"], {hosts: COUNTER}),
  bread_box: K(KITCHEN.bread_box, "counter", ["kitchen"], {hosts: COUNTER}),
  paper_towel_holder: K(KITCHEN.paper_towel_holder, "counter", ["kitchen"], {hosts: COUNTER}),
  mug_tree: K(KITCHEN.mug_tree, "counter", ["kitchen"], {hosts: COUNTER}),
  // Office.
  filing_cabinet: K(HOME.filing_cabinet, "wall", ["office"]),
  desk: K(HOME.desk, "wall", ["office", "bedroom", "clinic"]),
  bookshelf: K(HOME.bookshelf, "wall", ["office", "living"], {tall: true}),
  supply_cabinet: K(HOME.supply_cabinet, "wall", ["office"], {tall: true}),
  printer: K(HOME.printer, "counter", ["office"], {hosts: ["desk", "top"]}),
  desk_lamp: K(HOME.desk_lamp, "counter", ["office", "bedroom"], {hosts: ["desk", "nightstand", "top"]}),
  mail_sorter: K(HOME.mail_sorter, "counter", ["office", "entry"], {hosts: ["desk", "console_table", "top"]}),
  whiteboard: K(HOME.whiteboard, "wallmount", ["office", "clinic"]),
  power_strip: K(HOME.power_strip, "counter", ["office"], {hosts: ["desk"]}),
  trash_bin: K(HOME.trash_bin, "wall", ["office", "kitchen", "bedroom", "living", "clinic", "workshop", "stockroom", "retail", "commercial_kitchen"]),
  recycling_bin: K(HOME.recycling_bin, "wall", ["office", "kitchen", "stockroom", "commercial_kitchen"]),
  // Dining and living.
  dining_table: K(FURNITURE.dining_table, "free", ["dining", "kitchen"]),
  sideboard: K(HOME.sideboard, "wall", ["dining", "living"]),
  sofa: K(FURNITURE.sofa, "wall", ["living"]),
  armchair: K(FURNITURE.armchair, "wall", ["living", "bedroom"]),
  coffee_table: K(FURNITURE.coffee_table, "free", ["living"]),
  end_table: K(FURNITURE.end_table, "wall", ["living"]),
  tv_stand: K(HOME.tv_stand, "wall", ["living"]),
  shelving: K(HOME.shelving, "wall", ["living", "laundry"], {tall: true}),
  floor_lamp: K(HOME.floor_lamp, "wall", ["living", "bedroom"], {tall: true}),
  ottoman: K(HOME.ottoman, "free", ["living", "bedroom"]),
  toy_bin: K(HOME.toy_bin, "wall", ["living", "bedroom"]),
  magazine_rack: K(HOME.magazine_rack, "wall", ["living"]),
  shape_sorter: K(shapeSorter, "counter", ["living"], {hosts: ["coffee_table", "top"]}),
  // Bedroom.
  bed: K(HOME.bed, "wall", ["bedroom"]),
  nightstand: K(HOME.nightstand, "wall", ["bedroom"]),
  dresser: K(HOME.dresser, "wall", ["bedroom"]),
  wardrobe: K(HOME.wardrobe, "wall", ["bedroom"], {tall: true}),
  hamper: K(HOME.hamper, "wall", ["bedroom", "laundry", "bathroom"]),
  shoe_rack: K(HOME.shoe_rack, "wall", ["entry", "bedroom"]),
  // Bathroom.
  vanity: K(UTILITY.vanity, "wall", ["bathroom"]),
  toilet: K(UTILITY.toilet, "wall", ["bathroom"]),
  medicine_cabinet: K(UTILITY.medicine_cabinet, "wallmount", ["bathroom"]),
  towel_shelf: K(UTILITY.towel_shelf, "wallmount", ["bathroom"]),
  shower_caddy: K(UTILITY.shower_caddy, "wallmount", ["bathroom"]),
  pedal_bin: K(UTILITY.pedal_bin, "wall", ["bathroom", "kitchen", "clinic", "commercial_kitchen"]),
  toilet_paper_holder: K(UTILITY.toilet_paper_holder, "wallmount", ["bathroom"]),
  soap_dispenser: K(UTILITY.soap_dispenser, "counter", ["bathroom"], {hosts: ["vanity_top"]}),
  // Laundry.
  washer: K(UTILITY.washer, "wall", ["laundry"]),
  top_washer: K(UTILITY.top_washer, "wall", ["laundry"]),
  dryer: K(UTILITY.dryer, "wall", ["laundry"]),
  utility_shelf: K(UTILITY.utility_shelf, "wall", ["laundry", "stockroom", "workshop"], {tall: true}),
  ironing_board: K(UTILITY.ironing_board, "free", ["laundry"]),
  tool_holder: K(UTILITY.tool_holder, "wallmount", ["laundry", "workshop"]),
  vacuum_dock: K(UTILITY.vacuum_dock, "wall", ["laundry", "living", "entry", "workshop"]),
  // Entry.
  console_table: K(UTILITY.console_table, "wall", ["entry"]),
  umbrella_stand: K(UTILITY.umbrella_stand, "wall", ["entry"]),
  coat_hooks: K(UTILITY.coat_hooks, "wallmount", ["entry"]),
  bench: K(FURNITURE.bench, "wall", ["entry"]),
  // Workshop.
  workbench: K(COMMERCIAL.workbench, "wall", ["workshop"]),
  tool_chest: K(COMMERCIAL.tool_chest, "wall", ["workshop"]),
  pegboard: K(COMMERCIAL.pegboard, "wallmount", ["workshop"]),
  // Stockroom.
  pallet_rack: K(COMMERCIAL.pallet_rack, "wall", ["stockroom"], {tall: true}),
  crate: K(COMMERCIAL.crate, "free", ["stockroom", "workshop"]),
  pallet: K(COMMERCIAL.pallet, "free", ["stockroom"]),
  // Retail.
  gondola_shelf: K(COMMERCIAL.gondola_shelf, "wall", ["retail"]),
  checkout_counter: K(COMMERCIAL.checkout_counter, "wall", ["retail"]),
  // Clinic.
  exam_table: K(COMMERCIAL.exam_table, "free", ["clinic"]),
  medical_cabinet: K(COMMERCIAL.medical_cabinet, "wall", ["clinic"]),
  // Architecture (built by the floorplan, listed for task roles).
  door: K(() => { throw new Error("doors come from the floorplan"); }, "arch", ["living", "bedroom", "office", "bathroom", "entry", "kitchen", "dining", "laundry", "workshop", "stockroom", "commercial_kitchen", "retail", "clinic"]),
  window: K(() => { throw new Error("windows come from the floorplan"); }, "arch", ["living", "bedroom", "office", "kitchen", "dining", "workshop", "commercial_kitchen", "retail", "clinic"]),
  light_switch: K(() => { throw new Error("switches come from the floorplan"); }, "arch", ["living", "bedroom", "office", "kitchen", "dining", "bathroom", "laundry", "entry", "workshop", "stockroom", "commercial_kitchen", "retail", "clinic"]),
};

/// Optional furnishing per room type: [kind, probability, max count].
export const RECIPES: Record<RoomType, [string, number, number][]> = {
  kitchen: [["microwave", 0.85, 1], ["toaster", 0.5, 1], ["coffee_machine", 0.6, 1], ["kettle_base", 0.4, 1], ["dish_rack", 0.5, 1],
            ["knife_block", 0.5, 1], ["bread_box", 0.3, 1], ["paper_towel_holder", 0.5, 1], ["mug_tree", 0.25, 1], ["blender", 0.3, 1],
            ["stand_mixer", 0.2, 1], ["toaster_oven", 0.25, 1], ["pedal_bin", 0.5, 1], ["trash_bin", 0.3, 1], ["recycling_bin", 0.3, 1],
            ["spice_rack", 0.3, 1]],
  dining: [["dining_table", 1, 1], ["sideboard", 0.6, 1]],
  living: [["sofa", 0.95, 1], ["tv_stand", 0.8, 1], ["coffee_table", 0.85, 1], ["bookshelf", 0.5, 2], ["armchair", 0.4, 1],
           ["floor_lamp", 0.6, 1], ["end_table", 0.5, 1], ["ottoman", 0.3, 1], ["toy_bin", 0.3, 1], ["magazine_rack", 0.3, 1],
           ["shelving", 0.3, 1], ["sideboard", 0.2, 1], ["vacuum_dock", 0.15, 1]],
  bedroom: [["bed", 1, 1], ["nightstand", 0.9, 2], ["dresser", 0.75, 1], ["wardrobe", 0.6, 1], ["hamper", 0.5, 1], ["shoe_rack", 0.3, 1],
            ["desk", 0.25, 1], ["floor_lamp", 0.2, 1], ["toy_bin", 0.15, 1], ["armchair", 0.15, 1], ["trash_bin", 0.2, 1]],
  bathroom: [["vanity", 1, 1], ["toilet", 1, 1], ["towel_shelf", 0.7, 1], ["medicine_cabinet", 0.7, 1], ["shower_caddy", 0.5, 1],
             ["pedal_bin", 0.7, 1], ["toilet_paper_holder", 0.9, 1], ["soap_dispenser", 0.6, 1], ["hamper", 0.2, 1]],
  office: [["desk", 1, 1], ["filing_cabinet", 0.9, 2], ["bookshelf", 0.6, 1], ["supply_cabinet", 0.5, 1], ["printer", 0.6, 1],
           ["desk_lamp", 0.6, 1], ["mail_sorter", 0.5, 1], ["whiteboard", 0.5, 1], ["trash_bin", 0.7, 1], ["recycling_bin", 0.5, 1],
           ["power_strip", 0.5, 1], ["coffee_machine", 0.1, 1]],
  laundry: [["washer", 0.8, 1], ["dryer", 0.75, 1], ["top_washer", 0.2, 1], ["utility_shelf", 0.8, 1], ["ironing_board", 0.4, 1],
            ["tool_holder", 0.5, 1], ["hamper", 0.5, 1], ["vacuum_dock", 0.4, 1]],
  entry: [["console_table", 0.7, 1], ["shoe_rack", 0.7, 1], ["coat_hooks", 0.7, 1], ["umbrella_stand", 0.5, 1], ["bench", 0.4, 1],
          ["mail_sorter", 0.2, 1]],
  workshop: [["workbench", 1, 2], ["tool_chest", 0.8, 2], ["pegboard", 0.7, 2], ["crate", 0.4, 2], ["tool_holder", 0.4, 1],
             ["trash_bin", 0.4, 1], ["vacuum_dock", 0.2, 1]],
  stockroom: [["pallet_rack", 1, 3], ["pallet", 0.8, 2], ["crate", 0.9, 4], ["utility_shelf", 0.4, 2], ["trash_bin", 0.3, 1],
              ["recycling_bin", 0.2, 1]],
  commercial_kitchen: [["utility_shelf", 0.5, 2], ["pedal_bin", 0.7, 2], ["trash_bin", 0.5, 1], ["recycling_bin", 0.4, 1],
                       ["microwave", 0.3, 1], ["coffee_machine", 0.2, 1]],
  retail: [["gondola_shelf", 1, 3], ["checkout_counter", 0.8, 1], ["trash_bin", 0.4, 1], ["pedal_bin", 0.3, 1]],
  clinic: [["exam_table", 1, 1], ["medical_cabinet", 1, 1], ["desk", 0.35, 1], ["whiteboard", 0.3, 1],
           ["trash_bin", 0.5, 1], ["pedal_bin", 0.4, 1]],
};

/// The default room for a fixture kind.
export const roomOf = (kind: string): RoomType => KINDS[kind]?.rooms[0] ?? "kitchen";
