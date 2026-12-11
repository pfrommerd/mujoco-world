// Room layout bookkeeping: floor footprints, clearance zones, door keep-outs and wall
// occupancy, with placement against walls, free-standing, wall-mounted and on hosts.
import {Fixture} from "../lib/fixture.ts";
import {Rand} from "../lib/rand.ts";
import {contains, corners, overlaps, Rect, rot2} from "../lib/math.ts";
import {Room, Side} from "../plan/floorplan.ts";

type WallSlot = {s0: number; s1: number; z0: number; z1: number; id: string};

export class RoomLayout {
  readonly room: Room;
  footprints: {rect: Rect; id: string; h: number}[] = [];
  clearances: {rect: Rect; id: string}[] = [];
  keepouts: Rect[] = [];
  walls: WallSlot[][];
  fixtures: Fixture[] = [];

  constructor(room: Room) {
    this.room = room;
    this.walls = room.sides.map(() => []);
    // Keep the floor in front of doors and openings free (door swing and passage).
    room.sides.forEach((side, i) => {
      for (const b of side.blocked) {
        if (b.kind === "window") continue;
        const depth = b.kind === "door" ? 1.0 : 0.8;
        this.keepouts.push(this.sideRect(i, (b.from + b.to) / 2, (b.to - b.from) / 2, depth));
      }
    });
  }

  /// A rectangle against side `i`, centred at `s` along it, `half` wide and `depth` deep.
  sideRect(i: number, s: number, half: number, depth: number, offset = 0): Rect {
    const side = this.room.sides[i];
    const ux = (side.b[0] - side.a[0]) / side.length, uy = (side.b[1] - side.a[1]) / side.length;
    const cx = side.a[0] + ux * s + side.normal[0] * (offset + depth / 2);
    const cy = side.a[1] + uy * s + side.normal[1] * (offset + depth / 2);
    return {cx, cy, hx: half, hy: depth / 2, yaw: Math.atan2(uy, ux)};
  }

  static yawFor(side: Side) { return Math.atan2(side.normal[0], -side.normal[1]); }

  inside(r: Rect, margin = 0.005): boolean {
    const [x0, y0, x1, y1] = this.room.inner;
    return corners(r).every(([x, y]) => x >= x0 - margin && x <= x1 + margin && y >= y0 - margin && y <= y1 + margin);
  }

  /// Whether `fx` (already placed) fits: footprint clear of footprints, clearances and
  /// keep-outs; clearance zone clear of footprints and inside the room.
  fits(fx: Fixture, ignore: string[] = []): boolean {
    const fp = fx.footprint();
    if (!this.inside(fp)) return false;
    for (const f of this.footprints) if (!ignore.includes(f.id) && overlaps(fp, f.rect, 0.005)) return false;
    for (const c of this.clearances) if (!ignore.includes(c.id) && overlaps(fp, c.rect)) return false;
    for (const k of this.keepouts) if (overlaps(fp, k)) return false;
    if (fx.clearance > 0) {
      const cl = fx.clearanceRect();
      for (const f of this.footprints) if (!ignore.includes(f.id) && overlaps(cl, f.rect)) return false;
      if (!this.inside({...cl, hy: Math.min(cl.hy, 0.3)}, 0.01) && !this.inside(cl, 0.3)) return false;
    }
    return true;
  }

  commit(fx: Fixture, side = -1, s = 0) {
    this.footprints.push({rect: fx.footprint(), id: fx.id, h: fx.h + fx.elevation});
    if (fx.clearance > 0) this.clearances.push({rect: fx.clearanceRect(), id: fx.id});
    if (side >= 0) this.walls[side].push({s0: s - fx.w / 2, s1: s + fx.w / 2, z0: fx.elevation, z1: fx.elevation + fx.h, id: fx.id});
    fx.room = this.room.id;
    this.fixtures.push(fx);
  }

  /// Wall interval [s0, s1] at heights [z0, z1] free of openings and wall items.
  wallFree(i: number, s0: number, s1: number, z0: number, z1: number): boolean {
    const side = this.room.sides[i];
    if (s0 < -0.001 || s1 > side.length + 0.001) return false;
    for (const b of side.blocked) {
      if (b.to <= s0 || b.from >= s1) continue;
      // Openings block from `below` up to the top of the room (windows) or fully (doors).
      const oz0 = b.below, oz1 = 3.5;
      if (z1 > oz0 && z0 < oz1) return false;
    }
    for (const w of this.walls[i]) if (w.s1 > s0 && w.s0 < s1 && w.z1 > z0 && w.z0 < z1) return false;
    return true;
  }

  /// Place against a wall. Returns the side index, or -1.
  placeWall(fx: Fixture, rand: Rand, opts: {sides?: number[]; s?: number; tries?: number; gap?: number} = {}): number {
    const sides = opts.sides ?? rand.shuffle(this.room.sides.map((_, i) => i));
    const gap = opts.gap ?? 0.01;
    for (let t = 0; t < (opts.tries ?? 30); t++) {
      const i = sides[t % sides.length];
      const side = this.room.sides[i];
      if (side.length < fx.w + 0.02) continue;
      const s = opts.s ?? rand.float(fx.w / 2 + 0.01, side.length - fx.w / 2 - 0.01);
      if (!this.wallFree(i, s - fx.w / 2, s + fx.w / 2, fx.elevation, fx.elevation + fx.h)) continue;
      this.putOnSide(fx, i, s, gap);
      if (this.fits(fx)) { this.commit(fx, i, s); return i; }
      if (opts.s !== undefined) break;
    }
    return -1;
  }

  putOnSide(fx: Fixture, i: number, s: number, gap = 0.01) {
    const side = this.room.sides[i];
    const ux = (side.b[0] - side.a[0]) / side.length, uy = (side.b[1] - side.a[1]) / side.length;
    const off = fx.d / 2 + gap;
    fx.place([side.a[0] + ux * s + side.normal[0] * off, side.a[1] + uy * s + side.normal[1] * off, 0], RoomLayout.yawFor(side));
  }

  /// Wall-mounted: only the wall interval at the fixture's height band must be free.
  placeWallMount(fx: Fixture, rand: Rand, opts: {sides?: number[]; s?: number; tries?: number} = {}): number {
    const sides = opts.sides ?? rand.shuffle(this.room.sides.map((_, i) => i));
    for (let t = 0; t < (opts.tries ?? 30); t++) {
      const i = sides[t % sides.length];
      const side = this.room.sides[i];
      if (side.length < fx.w + 0.02) continue;
      const s = opts.s ?? rand.float(fx.w / 2 + 0.01, side.length - fx.w / 2 - 0.01);
      if (!this.wallFree(i, s - fx.w / 2, s + fx.w / 2, fx.elevation, fx.elevation + fx.h)) { if (opts.s !== undefined) break; continue; }
      // Floor furniture against this wall must be lower than the mount.
      const blockedBelow = this.walls[i].some(w => w.s1 > s - fx.w / 2 && w.s0 < s + fx.w / 2 && w.z1 > fx.elevation);
      if (blockedBelow) { if (opts.s !== undefined) break; continue; }
      this.putOnSide(fx, i, s, 0.005);
      this.walls[i].push({s0: s - fx.w / 2, s1: s + fx.w / 2, z0: fx.elevation, z1: fx.elevation + fx.h, id: fx.id});
      fx.room = this.room.id;
      this.fixtures.push(fx);
      return i;
    }
    return -1;
  }

  /// Free-standing, optionally near a point, with a yaw from `yaws`.
  placeFree(fx: Fixture, rand: Rand, opts: {near?: number[]; spread?: number; yaws?: number[]; tries?: number; margin?: number} = {}): boolean {
    const [x0, y0, x1, y1] = this.room.inner;
    const margin = opts.margin ?? 0.5;
    for (let t = 0; t < (opts.tries ?? 40); t++) {
      const yaw = opts.yaws ? rand.choice(opts.yaws) : rand.choice([0, Math.PI / 2, Math.PI, -Math.PI / 2]);
      const p = opts.near
        ? [opts.near[0] + rand.float(-1, 1) * (opts.spread ?? 0.3), opts.near[1] + rand.float(-1, 1) * (opts.spread ?? 0.3)]
        : [rand.float(x0 + margin, x1 - margin), rand.float(y0 + margin, y1 - margin)];
      fx.place([p[0], p[1], 0], yaw);
      // Free-standing pieces need walking room all around.
      const ring: Rect = {...fx.footprint(), hx: fx.w / 2 + 0.5, hy: fx.d / 2 + 0.5};
      if (!this.fits(fx) || this.footprints.some(f => overlaps(ring, f.rect)) && !opts.near) continue;
      this.commit(fx);
      this.clearances.push({rect: {...fx.footprint(), hx: fx.w / 2 + 0.45, hy: fx.d / 2 + 0.45}, id: fx.id + "_ring"});
      return true;
    }
    return false;
  }

  /// Whether a floor rectangle is free of furniture and keep-outs (robots, chairs).
  floorFree(r: Rect, ignore: string[] = []): boolean {
    if (!this.inside(r, 0.0)) return false;
    return !this.footprints.some(f => !ignore.includes(f.id) && overlaps(r, f.rect, 0.02));
  }

  center(): [number, number] {
    const [x0, y0, x1, y1] = this.room.inner;
    return [(x0 + x1) / 2, (y0 + y1) / 2];
  }

  pointFree(x: number, y: number) {
    return contains({cx: (this.room.inner[0] + this.room.inner[2]) / 2, cy: (this.room.inner[1] + this.room.inner[3]) / 2,
                     hx: (this.room.inner[2] - this.room.inner[0]) / 2, hy: (this.room.inner[3] - this.room.inner[1]) / 2, yaw: 0}, x, y) &&
           !this.footprints.some(f => contains(f.rect, x, y));
  }
}

export {rot2};
