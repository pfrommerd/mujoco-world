// W286-W300: entry and whole-house tasks (mobile manipulation across rooms).
import {defineTasks, anchor, fx, obj, reg, regs, art, ctls, arts, inside, on, open, closed, turnedOff, turnedOn, inRoom, all, TaskDef} from "./dsl.ts";

const SRC = ["homerobot-ovmm", "behavior1k", "alfred", "maniskill-hab"];
const entry = (): TaskDef["roles"] => ({ent: {role: "room", type: "entry"}, ct: fx("console_table", {room: "entry"}), cttop: reg("ct", "top")});

defineTasks([
  {id: "W286", name: "keys_to_bowl", family: "house/entry", roles: {...entry(), ct: anchor("console_table", {room: "entry"}), keys: obj("keys"), bowl: obj("key_bowl"), inbowl: reg("bowl", "interior")},
   init: [on("keys", "cttop"), on("bowl", "cttop")], goal: inside("keys", "inbowl"), instructions: ["put the keys in the key bowl"], rooms: ["entry"], provenance: SRC},
  {id: "W287", name: "umbrella_to_stand", family: "house/entry", roles: {us: anchor("umbrella_stand"), inside: reg("us", "umbrella_stand"), umb: obj("umbrella"), surf: reg("*", "top", {near: "us", kind: "surface"})},
   init: [on("umb", "surf")], goal: inside("umb", "inside"), instructions: ["put the umbrella in the stand"], reach: "room", rooms: ["entry"], provenance: SRC},
  {id: "W288", name: "shoes_to_entry_rack", family: "house/entry", roles: {sr: anchor("shoe_rack", {room: "entry"}), shelf: regs("sr", "shoe_rack"), shoes: obj("shoe", {n: 2, same: true}), surf: reg("*", "top", {near: "sr", kind: "surface"})},
   init: [on("shoes", "surf")], goal: inside("shoes", "shelf"), instructions: ["put the shoes on the rack by the door"], tier: "composite", reach: "room", rooms: ["entry"], provenance: SRC},
  {id: "W289", name: "hang_bag", family: "house/entry", roles: {ch: anchor("coat_hooks"), hook: regs("ch", "hook"), bag: obj("bag"), surf: reg("*", "top", {near: "ch", kind: "surface"})},
   init: [on("bag", "surf")], goal: inside("bag", "hook"), instructions: ["hang the bag on a hook"], reach: "room", rooms: ["entry"], provenance: SRC},
  {id: "W290", name: "mail_to_office_tray", family: "house/delivery", roles: {...entry(), desk: anchor("desk", {room: "office"}), top: reg("desk", "desk"), mail: obj("mail", "envelope"), tray: obj("tray"), intray: reg("tray", "interior")},
   init: [on("mail", "cttop"), on("tray", "top")], goal: inside("mail", "intray"), instructions: ["bring the mail from the entry to the tray in the office"], tier: "long", reach: "house", rooms: ["entry", "office"], start: "ent", provenance: SRC},
  {id: "W291", name: "package_to_kitchen", family: "house/delivery", roles: {...entry(), kroom: {role: "room", type: "kitchen"}, counter: reg("*", "counter", {room: "kroom", kind: "surface"}), pkg: obj("package")},
   init: [on("pkg", "cttop")], goal: on("pkg", "counter"), instructions: ["carry the package to the kitchen counter"], tier: "long", reach: "house", rooms: ["entry", "kitchen"], start: "ent", provenance: SRC},
  {id: "W292", name: "deliver_object_between_rooms", family: "house/delivery", roles: {a: {role: "room"}, b: {role: "room", other: "a"}, src: reg("*", "top", {room: "a", kind: "surface"}), dst: reg("*", "top", {room: "b", kind: "surface"}), item: obj("tag:graspable")},
   init: [on("item", "src")], goal: on("item", "dst"), instructions: ["take the {item} from the {a} to the {b}"], tier: "long", reach: "house", start: "a", provenance: ["homerobot-ovmm", "maniskill-hab"]},
  {id: "W293", name: "find_and_fetch", family: "house/search", roles: {home: {role: "room"}, f: fx("dresser", "drawer_stack", "nightstand", "desk", "sideboard"), dr: art("f", "drawer"), box: reg("f", "drawer"), item: obj("keys", "wallet", "phone", "glasses"), lr: {role: "room", type: "living"}, dst: reg("*", "top", {room: "lr", kind: "surface"})},
   init: [inside("item", "box"), closed("dr")], goal: on("item", "dst"), instructions: ["find the {item} (it is in a drawer somewhere) and bring it to the living room"], tier: "long", reach: "house", rooms: ["living"], start: "lr", provenance: ["alfred", "homerobot-ovmm"]},
  {id: "W294", name: "all_lights_off", family: "house/routine", roles: {sw: anchor("light_switch"), c: ctls("sw", {drives: "light"}), sw2: fx("light_switch"), c2: ctls("sw2", {drives: "light"})},
   init: [turnedOn("c"), turnedOn("c2")], goal: all(turnedOff("c"), turnedOff("c2")), instructions: ["turn off the lights"], tier: "long", reach: "house", provenance: ["behavior1k"]},
  {id: "W295", name: "close_doors_and_windows", family: "house/routine", roles: {d: anchor("door"), leaf: arts("d", "leaf"), w: fx("window"), sash: arts("w", "sash")},
   init: [open("leaf", 0.8), open("sash", 0.8)], goal: all(closed("leaf"), closed("sash")), instructions: ["close the doors and windows"], tier: "long", reach: "house", provenance: ["behavior1k"]},
  {id: "W296", name: "collect_cups_to_dishwasher", family: "house/routine", roles: {lr: {role: "room", type: "living"}, ltop: reg("*", "top", {room: "lr", kind: "surface"}), dw: anchor("dishwasher"), racks: regs("dw", "rack"), door: art("dw", "door"), lower: art("dw", "rack_upper"), cups: obj("cup", "mug", {n: 2})},
   init: [on("cups", "ltop"), open("door", 1), open("lower", 1)], goal: inside("cups", "racks"), instructions: ["collect the cups from around the house and put them in the dishwasher"], tier: "long", reach: "house", rooms: ["living", "kitchen"], start: "lr", provenance: ["homerobot-ovmm", "behavior1k"]},
  {id: "W297", name: "collect_trash", family: "house/routine", roles: {o: {role: "room"}, src: reg("*", "top", {room: "o", kind: "surface"}), bin: anchor("pedal_bin", "trash_bin", {room: "kitchen"}), inside: reg("bin", "bin"), trash: obj("tag:trash", {n: 2})},
   init: [on("trash", "src")], goal: inside("trash", "inside"), instructions: ["collect the trash and put it in the kitchen bin"], tier: "long", reach: "house", rooms: ["kitchen"], start: "o", provenance: ["behavior1k"]},
  {id: "W298", name: "return_misplaced_items", family: "house/routine", roles: {lr: {role: "room", type: "living"}, ltop: reg("*", "top", {room: "lr", kind: "surface"}), br: {role: "room", type: "bedroom"}, kr: {role: "room", type: "kitchen"}, pillow: obj("pillow"), mug: obj("mug")},
   init: [on("pillow", "ltop"), on("mug", "ltop")], goal: all(inRoom("pillow", "br"), inRoom("mug", "kr")), instructions: ["return the pillow to the bedroom and the mug to the kitchen"], tier: "long", reach: "house", rooms: ["living", "bedroom", "kitchen"], start: "lr", provenance: ["homerobot-ovmm", "maniskill-hab"], tags: ["proxy"]},
  {id: "W299", name: "groceries_from_entry", family: "house/delivery", roles: {...entry(), fridge: anchor("fridge"), shelf: reg("fridge", "fridge", "shelf"), door: art("fridge", "fridge_door"), food: obj("milk", "juice", "butter", "egg")},
   init: [on("food", "cttop"), open("door", 1)], goal: inside("food", "shelf"), instructions: ["bring the {food} from the entry and put it in the fridge"], tier: "long", reach: "house", rooms: ["entry", "kitchen"], start: "ent", provenance: ["behavior1k", "homerobot-ovmm"]},
  {id: "W300", name: "leaving_home_checklist", family: "house/routine", roles: {st: anchor("range", "cooktop"), knobs: ctls("st", {drives: "burner"}), sw: fx("light_switch"), c: ctls("sw", {drives: "light"}), w: fx("window"), sash: arts("w", "sash")},
   init: [turnedOn("knobs"), turnedOn("c"), open("sash", 0.8)], goal: all(turnedOff("knobs"), turnedOff("c"), closed("sash")), instructions: ["before leaving: stove off, lights off, window closed"], tier: "long", reach: "house", provenance: ["behavior1k"]},
] as TaskDef[]);
void turnedOn;
