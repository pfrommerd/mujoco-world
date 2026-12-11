// The task definition language.
//
// A task names roles (queries over the scene, not geom names) and declares its initial
// conditions and goal as predicates over those roles:
//
//   defineTask({
//     id: "K055", name: "load_plate_dishwasher", family: "kitchen/dishes",
//     roles: {plate: obj("plate"), dw: fx("dishwasher"), rack: reg("dw", "rack", "lower"),
//             door: art("dw", "door"), from: reg("*", "counter", {near: "dw"})},
//     init: [on("plate", "from")],
//     goal: all(inside("plate", "rack"), closed("door")),
//     instructions: ["put the {plate} in the {dw}"],
//   })
//
// The generator guarantees a scene that satisfies the roles (task-first generation),
// places objects and sets articulations from `init`, compiles `goal` into success,
// sub-goal and reward expressions, and derives goal-state targets for validation.
import type {RoomType} from "../plan/program.ts";

export type FixtureRole = {role: "fixture"; kinds: string[]; room?: RoomType; anchor?: boolean};
export type ObjectRole = {role: "object"; cats: string[]; n?: number; distinct?: boolean; existing?: boolean; color?: boolean; same?: boolean;
  /// Starts on free floor near the robot (a basket on the floor).
  floor?: boolean};
export type RegionRole = {role: "region"; of: string; tags: string[]; near?: string; room?: string; set?: boolean; kind?: "surface" | "container"; not?: string[]};
export type ArtRole = {role: "art"; of: string; tags: string[]; set?: boolean};
export type ControlRole = {role: "control"; of: string; drives?: string; kind?: "toggle" | "press" | "dial"; set?: boolean};
export type RoomRole = {role: "room"; type?: RoomType; other?: string};
export type Role = FixtureRole | ObjectRole | RegionRole | ArtRole | ControlRole | RoomRole;

export type Pred =
  | {p: "in"; o: string; r: string}
  | {p: "on"; o: string; r: string}
  | {p: "open"; a: string; f?: number}
  | {p: "closed"; a: string}
  | {p: "turned_on"; c: string}
  | {p: "turned_off"; c: string}
  | {p: "pressed"; c: string; when?: Pred}
  | {p: "set"; a: string; v: number}
  | {p: "upright"; o: string}
  | {p: "lifted"; o: string; dz?: number}
  | {p: "near"; a: string; b: string; d?: number}
  | {p: "stacked"; a: string; b: string}
  | {p: "left_of"; a: string; b: string; frame: string}
  | {p: "ordered"; os: string[]; frame: string}
  | {p: "wiped"; r: string; tool: string; frac?: number}
  | {p: "in_room"; o: string; room: string}
  | {p: "touch"; a: string; b: string}
  | {p: "moved"; o: string; d: number}
  | {p: "not"; x: Pred}
  | {p: "all"; xs: Pred[]}
  | {p: "any"; xs: Pred[]}
  | {p: "count"; k: number; xs: Pred[]}
  | {p: "seq"; xs: Pred[]};

export type Tier = "atomic" | "composite" | "long";
export type Reach = "station" | "room" | "house";

export type TaskDef = {
  id: string;
  name: string;
  family: string;
  roles: Record<string, Role>;
  init?: Pred[];
  goal: Pred;
  instructions: string[];
  tier?: Tier;
  reach?: Reach;
  arms?: 1 | 2;
  /// Episode length in seconds (default by tier: 40, 90, 240).
  horizon?: number;
  /// Real-world sources motivating the task.
  provenance?: string[];
  /// "proxy": cloth or liquid replaced by rigid stand-ins.
  tags?: string[];
  /// Rooms the scene must contain beyond those of its fixtures.
  rooms?: RoomType[];
  /// Start the robot in this room role instead of at the anchor fixture.
  start?: string;
};

type Opts<T> = Partial<Omit<T, "role">>;
const split = <T>(args: (string | Opts<T>)[]): [string[], Opts<T>] => [
  args.filter((a): a is string => typeof a === "string"),
  (args.find(a => typeof a !== "string") ?? {}) as Opts<T>,
];

// ---------------------------------------------------------------- roles

/// A fixture of one of `kinds` (or carrying one of those tags).
export const fx = (...args: (string | Opts<FixtureRole>)[]): FixtureRole => {
  const [kinds, o] = split<FixtureRole>(args);
  return {role: "fixture", kinds, ...o};
};
/// The anchor fixture: the robot starts in front of it.
export const anchor = (...args: (string | Opts<FixtureRole>)[]): FixtureRole => ({...fx(...args), anchor: true});
/// One (or `n`) objects of one of `cats` (categories, or "tag:<tag>").
export const obj = (...args: (string | Opts<ObjectRole>)[]): ObjectRole => {
  const [cats, o] = split<ObjectRole>(args);
  return {role: "object", cats, ...o};
};
/// A region of fixture (or object) role `of` with all of `tags`; `of: "*"` searches all
/// fixtures (optionally `near` another role or in a `room` role).
export const reg = (of: string, ...args: (string | Opts<RegionRole>)[]): RegionRole => {
  const [tags, o] = split<RegionRole>(args);
  return {role: "region", of, tags, ...o};
};
/// Every matching region, as a set ("in any rack").
export const regs = (of: string, ...args: (string | Opts<RegionRole>)[]): RegionRole => ({...reg(of, ...args), set: true});
/// An articulation of `of` whose name or tags match all of `tags`.
export const art = (of: string, ...tags: string[]): ArtRole => ({role: "art", of, tags});
export const arts = (of: string, ...tags: string[]): ArtRole => ({role: "art", of, tags, set: true});
/// A control of `of` (optionally the one driving `drives`).
export const ctl = (of: string, o: Opts<ControlRole> = {}): ControlRole => ({role: "control", of, ...o});
export const ctls = (of: string, o: Opts<ControlRole> = {}): ControlRole => ({role: "control", of, set: true, ...o});
export const room = (type?: RoomType, o: Opts<RoomRole> = {}): RoomRole => ({role: "room", type, ...o});

// ---------------------------------------------------------------- predicates

export const inside = (o: string, r: string): Pred => ({p: "in", o, r});
export const on = (o: string, r: string): Pred => ({p: "on", o, r});
export const open = (a: string, f?: number): Pred => ({p: "open", a, f});
export const closed = (a: string): Pred => ({p: "closed", a});
export const turnedOn = (c: string): Pred => ({p: "turned_on", c});
export const turnedOff = (c: string): Pred => ({p: "turned_off", c});
export const pressed = (c: string, when?: Pred): Pred => ({p: "pressed", c, when});
export const setTo = (a: string, v: number): Pred => ({p: "set", a, v});
export const upright = (o: string): Pred => ({p: "upright", o});
export const lifted = (o: string, dz = 0.08): Pred => ({p: "lifted", o, dz});
export const near = (a: string, b: string, d = 0.15): Pred => ({p: "near", a, b, d});
export const stacked = (a: string, b: string): Pred => ({p: "stacked", a, b});
export const leftOf = (a: string, b: string, frame: string): Pred => ({p: "left_of", a, b, frame});
export const ordered = (frame: string, ...os: string[]): Pred => ({p: "ordered", os, frame});
export const wiped = (r: string, tool: string, frac = 0.6): Pred => ({p: "wiped", r, tool, frac});
export const inRoom = (o: string, room: string): Pred => ({p: "in_room", o, room});
export const touching = (a: string, b: string): Pred => ({p: "touch", a, b});
/// The object has been moved at least `d` metres (horizontally) from where it started.
export const moved = (o: string, d = 0.2): Pred => ({p: "moved", o, d});
export const not = (x: Pred): Pred => ({p: "not", x});
export const all = (...xs: Pred[]): Pred => ({p: "all", xs});
export const any = (...xs: Pred[]): Pred => ({p: "any", xs});
export const count = (k: number, ...xs: Pred[]): Pred => ({p: "count", k, xs});
export const seq = (...xs: Pred[]): Pred => ({p: "seq", xs});

// ---------------------------------------------------------------- registry

export const TASKS: TaskDef[] = [];
export function defineTask(def: TaskDef) {
  if (TASKS.some(t => t.id === def.id)) throw new Error(`Duplicate task id ${def.id}`);
  TASKS.push({tier: "atomic", reach: "station", arms: 1, provenance: [], tags: [], ...def});
}
export function defineTasks(defs: TaskDef[]) { defs.forEach(defineTask); }
