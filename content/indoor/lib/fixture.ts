// Fixtures and their affordances.
//
// A fixture is a `Part` tree plus a typed affordance record: regions (surfaces and
// container volumes), articulations (doors, drawers, knobs, buttons, lids, racks) and
// controls (articulations that switch appliance state). Tasks, placement and predicates
// only ever use affordances, never geom names.
//
// Frame: origin at the bottom centre of the footprint, x along the width, y along the
// depth with the front face at y = -depth/2, z up. A fixture placed against a wall has
// its back (+y) to the wall.
import {Part, Region, RegionKind, Articulation} from "./part.tsx";
import {at, compose, Pose, Q, Rect, rot2, V3, qrot, add} from "./math.ts";

export type Mount = "floor" | "wall" | "counter" | "free";

export type Control = {
  name: string;
  art: string;
  kind: "toggle" | "press" | "dial";
  /// Joint value beyond which the control is "on" (toggle) or pressed (press).
  threshold: number;
  /// What the control drives, e.g. "burner0", "faucet", "power".
  drives: string;
};

export type FixtureOptions = {
  mount?: Mount;
  tags?: string[];
  /// Free floor depth required in front (door swing, drawer travel, standing room).
  clearance?: number;
  /// Height of the fixture's bottom above the floor (wall-mounted fixtures).
  elevation?: number;
};

export class Fixture {
  readonly id: string;
  readonly kind: string;
  readonly root: Part;
  readonly size: V3;
  readonly mount: Mount;
  readonly tags: string[];
  clearance: number;
  elevation: number;
  regions: Record<string, Region> = {};
  arts: Record<string, Articulation> = {};
  controls: Record<string, Control> = {};
  room = "";
  yaw = 0;
  pos: V3 = [0, 0, 0];
  /// Fixture-specific build parameters, recorded in the scene spec.
  params: Record<string, unknown> = {};

  constructor(id: string, kind: string, size: number[], options: FixtureOptions = {}) {
    this.id = id;
    this.kind = kind;
    this.size = [size[0], size[1], size[2]];
    this.mount = options.mount ?? "floor";
    this.tags = options.tags ?? [];
    this.clearance = options.clearance ?? 0.6;
    this.elevation = options.elevation ?? 0;
    this.root = new Part(id);
  }

  get w() { return this.size[0]; }
  get d() { return this.size[1]; }
  get h() { return this.size[2]; }

  place(pos: number[], yaw: number) {
    this.pos = [pos[0], pos[1], (pos[2] ?? 0) + this.elevation];
    this.yaw = yaw;
    this.root.pose = at(this.pos, yaw);
    return this;
  }

  region(name: string, kind: RegionKind, part: Part, pos: number[], half: number[], tags: string[] = [], access?: string, quat?: Q) {
    const site = `${this.id}_${name}_region`;
    const region: Region = {name: site, kind, part, pos: [pos[0], pos[1], pos[2]], half: [half[0], half[1], half[2]], tags, access, quat};
    part.site(site, pos, {size: half, type: "box", quat});
    this.regions[name] = region;
    return region;
  }

  /// Remove a region and its site (fixtures that replace a carcass default).
  removeRegion(name: string) {
    const r = this.regions[name];
    if (!r) return;
    r.part.sites = r.part.sites.filter(s => s.name !== r.name);
    delete this.regions[name];
  }

  art(name: string, kind: string, part: Part, closed: number, open: number, tags: string[] = [], handle?: string) {
    if (!part.joint) throw new Error(`${this.id}: articulation ${name} has no joint`);
    const a: Articulation = {name: part.joint.name, kind, part, closed, open, tags, handle};
    this.arts[name] = a;
    return a;
  }

  control(name: string, art: string, kind: Control["kind"], threshold: number, drives: string) {
    this.controls[name] = {name: `${this.id}_${name}`, art, kind, threshold, drives};
  }

  /// World pose of a part with joint values `q` (by joint name).
  partPose(part: Part, q: Record<string, number> = {}): Pose {
    return compose(this.root.pose, part.rootPose(q));
  }

  /// World pose of a region's centre with joint values `q`.
  regionPose(name: string, q: Record<string, number> = {}): Pose {
    const r = this.regions[name];
    if (!r) throw new Error(`${this.id} has no region ${name}`);
    return compose(this.partPose(r.part, q), {pos: r.pos, quat: r.quat ?? [1, 0, 0, 0]});
  }

  /// The joint values with every articulation at its closed position.
  closed(): Record<string, number> {
    return Object.fromEntries(Object.values(this.arts).map(a => [a.name, a.closed]));
  }

  /// Floor footprint as an oriented rectangle.
  footprint(margin = 0): Rect {
    return {cx: this.pos[0], cy: this.pos[1], hx: this.w / 2 + margin, hy: this.d / 2 + margin, yaw: this.yaw};
  }

  /// The free zone required in front of the fixture.
  clearanceRect(): Rect {
    const [x, y] = rot2(0, -(this.d / 2 + this.clearance / 2), this.yaw);
    return {cx: this.pos[0] + x, cy: this.pos[1] + y, hx: this.w / 2, hy: this.clearance / 2, yaw: this.yaw};
  }

  /// A world point `distance` in front of the fixture's front face at lateral offset `u`.
  front(distance: number, u = 0, z = 0): V3 {
    const [x, y] = rot2(u, -(this.d / 2 + distance), this.yaw);
    return [this.pos[0] + x, this.pos[1] + y, z];
  }

  /// A local point in world coordinates (fixture closed).
  world(local: number[]): V3 {
    return add(this.root.pose.pos, qrot(this.root.pose.quat, local));
  }

  hasTag(tag: string) { return this.tags.includes(tag) || this.kind === tag; }

  /// Body pairs whose contacts must be excluded: a fixture's root is welded to the
  /// world, so MuJoCo's parent-child filter does not apply to its moving parts (doors
  /// would collide with their own carcass).
  excludes(): [string, string][] {
    const out: [string, string][] = [];
    const walk = (part: Part, staticAncestor: string) => {
      for (const c of part.children) {
        if (c.joint) out.push([staticAncestor, c.name]);
        walk(c, c.joint ? c.name : staticAncestor);
      }
    };
    walk(this.root, this.root.name);
    // Knobs, buttons and locks do not collide with the fixture's other moving parts (a
    // lock button on a filing cabinet would otherwise hold its top drawer open).
    const moving: string[] = [];
    const all = (part: Part) => { for (const c of part.children) { if (c.joint) moving.push(c.name); all(c); } };
    all(this.root);
    for (const c of Object.values(this.controls)) {
      const part = this.arts[c.art]?.part;
      if (!part) continue;
      for (const other of moving) if (other !== part.name) out.push([part.name, other]);
    }
    return out;
  }

  render() { return this.root.render(); }

  describe() {
    return {
      id: this.id, kind: this.kind, room: this.room, pos: this.pos.map(x => Math.round(x * 1e3) / 1e3),
      yaw: Math.round(this.yaw * 1e3) / 1e3, size: this.size, tags: this.tags, params: this.params,
      regions: Object.fromEntries(Object.entries(this.regions).map(([k, r]) => [k, {site: r.name, kind: r.kind, half: r.half, tags: r.tags, access: r.access}])),
      arts: Object.fromEntries(Object.entries(this.arts).map(([k, a]) => [k, {joint: a.name, kind: a.kind, closed: a.closed, open: a.open, handle: a.handle}])),
      controls: Object.fromEntries(Object.entries(this.controls).map(([k, c]) => [k, c])),
    };
  }
}
