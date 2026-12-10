// Fixture classes by layout type (RoboCasa scene_builder.FIXTURES).
import {Box, Wall, Floor} from "../fixture.js";
import * as cabinets from "./cabinets.js";
import * as counter from "./counter.js";
import * as appliances from "./appliances.js";
import * as windows from "./windows.js";

export {Box, Wall, Floor};

const classes = {Box, Wall, Floor, ...cabinets, ...counter, ...appliances, ...windows};

const TYPES = {
  hinge_cabinet: "HingeCabinet", single_cabinet: "SingleCabinet", open_cabinet: "OpenCabinet",
  panel_cabinet: "PanelCabinet", housing_cabinet: "HousingCabinet", drawer: "Drawer", counter: "Counter",
  stove: "Stove", stove_wide: "Stove", stovetop: "Stovetop", oven: "Oven", microwave: "Microwave", hood: "Hood",
  sink: "Sink", fridge_french_door: "FridgeFrenchDoor", fridge_side_by_side: "FridgeSideBySide",
  fridge_bottom_freezer: "FridgeBottomFreezer", dishwasher: "Dishwasher", wall: "Wall", floor: "Floor", box: "Box",
  accessory: "Accessory", paper_towel: "Accessory", candle: "Accessory", turmeric: "Accessory", cinnamon: "Accessory",
  paprika: "Accessory", flower_vase: "Accessory", utensil_set: "Accessory", plant: "Accessory",
  knife_block: "Accessory", soap_dispenser: "Accessory", fruit_bowl: "Accessory", oil_bottle: "Accessory",
  vinegar_bottle: "Accessory", salt_shaker: "Accessory", pepper_shaker: "Accessory", tiered_basket: "Accessory",
  digital_scale: "Accessory", glass_cup: "Accessory", jar: "Accessory", jar_lid: "Accessory", dish_rack: "DishRack",
  stool: "Stool", utensil_holder: "Accessory", coffee_machine: "CoffeeMachine", toaster: "Toaster",
  toaster_oven: "ToasterOven", blender: "Blender", blender_lid: "BlenderLid", stand_mixer: "StandMixer",
  utensil_rack: "WallAccessory", electric_kettle: "ElectricKettle", wall_accessory: "WallAccessory",
  window: "Window", window_proc: "WindowProc",
};

/// Implemented fixture classes by layout type.
export const FIXTURES = Object.fromEntries(Object.entries(TYPES).filter(([, c]) => classes[c]).map(([t, c]) => [t, classes[c]]));

/// Fixtures positioned by their placement or parent rather than the layout.
export const INTERIOR = new Set(["Sink", "Stovetop", "Accessory", "WallAccessory", "Window", "Stool"].map(c => classes[c]).filter(Boolean));

export const STACKABLE = Object.fromEntries(
  [["single_cabinet", "SingleCabinet"], ["hinge_cabinet", "HingeCabinet"], ["drawer", "Drawer"],
   ["panel_cabinet", "PanelCabinet"], ["box", "Box"]].filter(([, c]) => classes[c]).map(([t, c]) => [t, classes[c]]));
