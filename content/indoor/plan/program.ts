// Stage 1: the house program. An archetype gives a room list with area ranges and the
// adjacencies the floorplan should respect; task binding can add required rooms.
import {Rand} from "../lib/rand.ts";

export type RoomType = "kitchen" | "dining" | "living" | "bedroom" | "bathroom" | "office" | "laundry" | "entry"
  | "workshop" | "stockroom" | "commercial_kitchen" | "retail" | "clinic";
export const ROOM_TYPES: RoomType[] = ["kitchen", "dining", "living", "bedroom", "bathroom", "office", "laundry", "entry",
  "workshop", "stockroom", "commercial_kitchen", "retail", "clinic"];

export type RoomProgram = {id: string; type: RoomType; area: number; minSide: number};
export type Program = {archetype: string; rooms: RoomProgram[]; openPlan: boolean; height: number};

const AREA: Record<RoomType, [number, number]> = {
  kitchen: [10, 18], dining: [9, 14], living: [14, 26], bedroom: [10, 16], bathroom: [5, 8],
  office: [8, 14], laundry: [6, 9.5], entry: [4, 7],
  workshop: [12, 24], stockroom: [10, 20], commercial_kitchen: [12, 24], retail: [16, 32], clinic: [9, 16],
};
const MIN_SIDE: Record<RoomType, number> = {
  kitchen: 2.8, dining: 2.8, living: 3.2, bedroom: 2.9, bathroom: 2.0, office: 2.6, laundry: 2.0, entry: 1.8,
  workshop: 3.0, stockroom: 2.8, commercial_kitchen: 3.0, retail: 3.6, clinic: 2.6,
};

export const ARCHETYPES: Record<string, (r: Rand) => RoomType[]> = {
  studio: () => ["kitchen", "living", "bathroom", "entry"],
  apartment1: r => ["kitchen", "living", "bedroom", "bathroom", "entry", ...(r.bool(0.4) ? ["laundry" as RoomType] : [])],
  apartment2: r => ["kitchen", "living", "bedroom", r.bool(0.5) ? "bedroom" : "office", "bathroom", "entry", ...(r.bool(0.5) ? ["dining" as RoomType] : [])],
  apartment3: r => ["kitchen", "dining", "living", "bedroom", "bedroom", r.bool() ? "bedroom" : "office", "bathroom", ...(r.bool() ? ["bathroom" as RoomType] : []), "entry"],
  house: r => ["kitchen", "dining", "living", "bedroom", "bedroom", ...(r.bool(0.6) ? ["bedroom" as RoomType] : []), "bathroom", "bathroom", "office", "laundry", "entry"],
  office_suite: r => ["entry", "office", "office", ...(r.bool() ? ["office" as RoomType] : []), "kitchen", "bathroom", ...(r.bool() ? ["living" as RoomType] : [])],
  loft: r => ["kitchen", "dining", "living", "bedroom", "bathroom", r.bool() ? "office" : "laundry"],
  // Commercial and industrial archetypes.
  workshop: r => ["entry", "workshop", ...(r.bool(0.5) ? ["stockroom" as RoomType] : []), "bathroom"],
  warehouse: r => ["entry", "stockroom", "stockroom", ...(r.bool(0.5) ? ["workshop" as RoomType] : []), "office", "bathroom"],
  restaurant: r => ["entry", "commercial_kitchen", "dining", "bathroom", ...(r.bool(0.4) ? ["laundry" as RoomType] : [])],
  clinic_suite: r => ["entry", "clinic", "clinic", "office", "bathroom", ...(r.bool(0.5) ? ["laundry" as RoomType] : [])],
  storefront: r => ["entry", "retail", ...(r.bool(0.6) ? ["stockroom" as RoomType] : []), "bathroom"],
};

/// The program for `house` (an archetype name, "any", or "room:<type>"), including
/// `required` room types.
export function makeProgram(rand: Rand, house: string, required: RoomType[]): Program {
  let types: RoomType[];
  let archetype = house;
  if (house.startsWith("room:")) {
    const t = house.slice(5) as RoomType;
    if (!ROOM_TYPES.includes(t)) throw new Error(`Unknown room type ${t}`);
    types = [t];
  } else {
    if (house === "any") {
      // Small homes are more common, but every archetype appears.
      archetype = rand.weighted({studio: 1, apartment1: 2, apartment2: 2, apartment3: 1.5, house: 1.5, office_suite: 1, loft: 1,
                                 workshop: 0.75, warehouse: 0.5, restaurant: 0.5, clinic_suite: 0.5, storefront: 0.5});
    }
    const make = ARCHETYPES[archetype];
    if (!make) throw new Error(`Unknown house archetype ${house}; choose from any, ${Object.keys(ARCHETYPES).join(", ")}, room:<type>`);
    types = make(rand.fork("rooms"));
  }
  if (!house.startsWith("room:")) for (const t of required) if (!types.includes(t)) types.push(t);
  const counts: Record<string, number> = {};
  const rooms = types.map(type => {
    const n = (counts[type] = (counts[type] ?? 0) + 1);
    const [lo, hi] = AREA[type];
    const area = types.length === 1 ? rand.float(Math.max(lo, 12), Math.max(hi, 22)) : rand.float(lo, hi);
    return {id: n > 1 ? `${type}${n}` : type, type, area, minSide: MIN_SIDE[type]};
  });
  return {
    archetype, rooms,
    openPlan: archetype === "loft" || (types.includes("kitchen") && types.includes("living") && rand.bool(0.35)),
    height: rand.float(2.5, 2.9),
  };
}

/// Room types that prefer to be next to each other (and connected by a door).
export const AFFINITY: [RoomType, RoomType, number][] = [
  ["kitchen", "dining", 5], ["dining", "living", 4], ["kitchen", "living", 3], ["entry", "living", 4], ["entry", "kitchen", 2],
  ["bedroom", "bathroom", 2], ["entry", "bedroom", 1], ["living", "bedroom", 1], ["laundry", "kitchen", 2], ["laundry", "bathroom", 2],
  ["office", "entry", 2], ["office", "living", 1], ["entry", "office", 2],
  ["workshop", "stockroom", 4], ["workshop", "entry", 3], ["stockroom", "entry", 3], ["stockroom", "office", 2],
  ["commercial_kitchen", "dining", 5], ["commercial_kitchen", "entry", 2],
  ["retail", "entry", 4], ["retail", "stockroom", 3], ["clinic", "office", 3], ["clinic", "entry", 2], ["clinic", "laundry", 1],
];
