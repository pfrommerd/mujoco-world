// Manipulable objects: a free body with geometry, a bounding box for placement, and
// optional internal articulations (laptop lid, box flaps) and container regions (bowl,
// basket, lunchbox interiors).
import {Part, Region, Articulation, RegionKind} from "../lib/part.tsx";
import {V3} from "../lib/math.ts";

export type Source = "procedural" | "robocasa" | "simready";

export class Obj {
  readonly id: string;
  readonly category: string;
  tags: string[];
  source: Source = "procedural";
  label: string;
  part: Part;
  /// Half extents of the bounding box, in the body frame.
  half: V3 = [0.05, 0.05, 0.05];
  /// Bounding-box centre relative to the body origin.
  offset: V3 = [0, 0, 0];
  regions: Record<string, Region> = {};
  arts: Record<string, Articulation> = {};
  /// Heavy floor objects (chairs, stools) that are pushed, not carried.
  heavy = false;
  /// Model identity for diversity reports.
  model = "";
  /// Free-form binding data (room, region, furniture it belongs to).
  params: Record<string, unknown> = {};
  /// Colour or material words for instructions ("red", "blue").
  color?: string;

  constructor(id: string, category: string, tags: string[], label?: string) {
    this.id = id;
    this.category = category;
    this.tags = tags;
    this.label = label ?? category.replace(/_/g, " ");
    this.part = new Part(id);
    this.part.freejoint = true;
  }

  get joint() { return this.id + "_free"; }

  region(name: string, kind: RegionKind, pos: number[], half: number[], tags: string[] = [], part: Part = this.part) {
    const site = `${this.id}_${name}_region`;
    part.site(site, pos, {size: half, type: "box"});
    const r: Region = {name: site, kind, part, pos: [pos[0], pos[1], pos[2]], half: [half[0], half[1], half[2]], tags};
    this.regions[name] = r;
    return r;
  }

  art(name: string, kind: string, part: Part, closed: number, open: number, tags: string[] = [], handle?: string) {
    if (!part.joint) throw new Error(`${this.id}: articulation ${name} has no joint`);
    const a: Articulation = {name: part.joint.name, kind, part, closed, open, tags, handle};
    this.arts[name] = a;
    return a;
  }

  hasTag(tag: string) { return this.category === tag || this.tags.includes(tag); }

  /// Height of the box above the body origin's z offset, used to rest it on surfaces.
  get bottom() { return this.offset[2] - this.half[2]; }

  render() {
    // Rolling and torsional friction (condim 6) on every collision geom: fruit, rolls and
    // round containers settle where they are put instead of rolling away.
    // (Not on tiny things such as granules: rolling friction comparable to their size
    // makes them spin.)
    if (Math.min(...this.half) < 0.015) return this.part.render();
    const walk = (part: Part) => {
      for (const g of part.geoms) {
        const a = g.attrs as Record<string, unknown>;
        if (a.contype === 0 && a.conaffinity === 0) continue;
        const slide = (a.friction as number[] | undefined)?.[0] ?? 1;
        Object.assign(a, {condim: 6, friction: [slide, 0.01, 0.002]});
      }
      part.children.forEach(walk);
    };
    walk(this.part);
    return this.part.render();
  }

  describe() {
    return {id: this.id, category: this.category, tags: this.tags, source: this.source, model: this.model, label: this.label,
            half: this.half.map(x => Math.round(x * 1e4) / 1e4), regions: Object.keys(this.regions), arts: Object.keys(this.arts)};
  }
}
