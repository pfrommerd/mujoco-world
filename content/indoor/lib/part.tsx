// A small articulated-body builder. Fixtures and objects are written as trees of
// `Part`s (bodies with an optional joint, geoms and sites). The tree renders to MJCF and
// also answers kinematic questions at build time, such as "where is this drawer's
// interior when the drawer is 40% open", which placement, goals and validation need.
import {add, compose, IDENTITY, Pose, Q, qmul, qrot, r4, round, V3, axisQuat} from "./math.ts";

export type JointSpec = {
  type: "hinge" | "slide";
  axis: V3;
  pos?: V3;
  range: [number, number];
  damping?: number;
  frictionloss?: number;
  stiffness?: number;
  springref?: number;
  armature?: number;
};

export type GeomOptions = {
  material?: string;
  rgba?: number[];
  collide?: boolean;
  group?: number;
  quat?: number[];
  mass?: number;
  density?: number;
  friction?: number[];
  name?: string;
  condim?: number;
};

type Geom = {tag: "geom"; attrs: Record<string, unknown>};

/// Region kinds: a surface is a slab objects rest on; a container is a volume.
export type RegionKind = "surface" | "container";

export type Region = {
  name: string;
  kind: RegionKind;
  part: Part;
  pos: V3;
  /// Half extents. For a surface, z is half the height of the slab above it.
  half: V3;
  tags: string[];
  /// The articulation that must be open to reach the region, if any.
  access?: string;
  /// Orientation in the part frame (local z is the region's up); identity by default.
  quat?: Q;
};

export type Articulation = {
  name: string;
  kind: string;
  part: Part;
  closed: number;
  open: number;
  tags: string[];
  /// Site on the handle, if there is one.
  handle?: string;
};

export class Part {
  readonly name: string;
  pose: Pose;
  joint?: JointSpec & {name: string};
  parent?: Part;
  children: Part[] = [];
  geoms: Geom[] = [];
  sites: Record<string, unknown>[] = [];
  freejoint = false;
  inertial?: {mass: number; diag: number[]};
  private count = 0;

  constructor(name: string, pose: Pose = IDENTITY, parent?: Part) {
    this.name = name;
    this.pose = pose;
    this.parent = parent;
  }

  /// A child body, optionally jointed. Its name is prefixed with the root's.
  child(name: string, pos: number[] = [0, 0, 0], joint?: JointSpec, quat: Q = [1, 0, 0, 0]): Part {
    const part = new Part(this.root().name + "_" + name, {pos: [pos[0], pos[1], pos[2]], quat}, this);
    if (joint) part.joint = {...joint, name: part.name + "_joint"};
    this.children.push(part);
    return part;
  }

  root(): Part {
    let p: Part = this;
    while (p.parent) p = p.parent;
    return p;
  }

  private geom(type: string, pos: number[], size: number[], o: GeomOptions = {}) {
    // Degenerate pieces (zero-width gaps in parametric layouts) are skipped.
    if (size.some(x => !(x > 1e-5))) return this;
    const collide = o.collide ?? true;
    this.geoms.push({tag: "geom", attrs: {
      name: o.name,
      type, pos: round(pos), size: round(size),
      quat: o.quat ? round(o.quat) : undefined,
      material: o.material, rgba: o.material ? undefined : o.rgba,
      contype: collide ? undefined : 0, conaffinity: collide ? undefined : 0,
      group: o.group ?? (collide ? undefined : 1),
      mass: o.mass, density: o.density, friction: o.friction, condim: o.condim,
    }});
    return this;
  }

  box(pos: number[], half: number[], o?: GeomOptions) { return this.geom("box", pos, half, o); }
  cylinder(pos: number[], radius: number, halfHeight: number, o?: GeomOptions) {
    return this.geom("cylinder", pos, [radius, halfHeight], o);
  }
  capsule(pos: number[], radius: number, halfLength: number, o?: GeomOptions) {
    return this.geom("capsule", pos, [radius, halfLength], o);
  }
  sphere(pos: number[], radius: number, o?: GeomOptions) { return this.geom("sphere", pos, [radius], o); }
  ellipsoid(pos: number[], half: number[], o?: GeomOptions) { return this.geom("ellipsoid", pos, half, o); }
  mesh(mesh: string, o: GeomOptions & {pos?: number[]} = {}) {
    this.geoms.push({tag: "geom", attrs: {
      type: "mesh", mesh, pos: o.pos && round(o.pos), quat: o.quat && round(o.quat),
      material: o.material, rgba: o.material ? undefined : o.rgba,
      contype: (o.collide ?? true) ? undefined : 0, conaffinity: (o.collide ?? true) ? undefined : 0,
      group: o.group ?? ((o.collide ?? true) ? undefined : 1), mass: o.mass, density: o.density,
      friction: o.friction, condim: o.condim,
    }});
    return this;
  }
  /// A thin box between two points on the same axis-aligned plane (bars, rods, rails).
  bar(a: number[], b: number[], radius: number, o?: GeomOptions) {
    const c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
    const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const len = Math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2) / 2;
    const quat = quatFromZ(d);
    return this.geom("capsule", c, [radius, len], {...o, quat});
  }
  site(name: string, pos: number[], o: {size?: number[]; type?: string; quat?: number[]; group?: number} = {}) {
    this.sites.push({name, pos: round(pos), size: o.size ? round(o.size) : [0.01], type: o.type,
                     quat: o.quat && round(o.quat), group: o.group ?? 5, rgba: [0, 0, 0, 0]});
    return name;
  }
  /// A unique name under this part's root.
  uid(stem: string): string { return `${this.root().name}_${stem}${this.count++}`; }

  /// The pose of this part relative to its root, with joint values from `q` (by joint name).
  rootPose(q: Record<string, number> = {}): Pose {
    if (!this.parent) return IDENTITY;
    return compose(this.parent.rootPose(q), this.localPose(q));
  }

  localPose(q: Record<string, number>): Pose {
    let pose = this.pose;
    const j = this.joint;
    if (j && q[j.name] !== undefined && q[j.name] !== 0) {
      const v = q[j.name];
      const pivot = j.pos ?? [0, 0, 0];
      if (j.type === "slide") {
        pose = compose(pose, {pos: [j.axis[0] * v, j.axis[1] * v, j.axis[2] * v], quat: [1, 0, 0, 0]});
      } else {
        const rq = axisQuat(j.axis, v);
        const moved = add(pivot, qrot(rq, [-pivot[0], -pivot[1], -pivot[2]]));
        pose = compose(pose, {pos: moved, quat: rq});
      }
    }
    return pose;
  }

  /// Joints on the path from the root to this part.
  chain(): string[] {
    const out: string[] = [];
    for (let p: Part | undefined = this; p; p = p.parent) if (p.joint) out.unshift(p.joint.name);
    return out;
  }

  render(): unknown {
    const j = this.joint;
    const inertial = this.inertial;
    return (
      <body name={this.name} pos={round(this.pose.pos)} quat={isIdentity(this.pose.quat) ? undefined : round(this.pose.quat)}>
        {this.freejoint ? <freejoint name={this.name + "_free"}/> : null}
        {j ? <joint name={j.name} type={j.type} axis={j.axis} pos={j.pos ? round(j.pos) : undefined}
                    range={j.range.map(r4)} limited="true" damping={j.damping ?? 2}
                    frictionloss={j.frictionloss ?? 0.2} stiffness={j.stiffness} springref={j.springref}
                    armature={j.armature ?? 0.01}/> : null}
        {inertial ? <inertial pos={[0, 0, 0]} mass={inertial.mass} diaginertia={inertial.diag}/> : null}
        {this.geoms.map(g => <geom {...g.attrs}/>)}
        {this.sites.map(s => <site {...s}/>)}
        {this.children.map(c => c.render())}
      </body>
    );
  }
}

const isIdentity = (q: number[]) => q[0] === 1 && q[1] === 0 && q[2] === 0 && q[3] === 0;

/// The rotation taking +z onto direction d.
export function quatFromZ(d: number[]): Q {
  const n = Math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2) || 1;
  const v = [d[0] / n, d[1] / n, d[2] / n];
  const w = 1 + v[2];
  if (w < 1e-8) return [0, 1, 0, 0];
  const q = [w, -v[1], v[0], 0];
  const m = Math.sqrt(q.reduce((s, x) => s + x * x, 0));
  return q.map(x => x / m) as Q;
}

export {qmul};
