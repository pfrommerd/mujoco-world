// The repository's geometry group convention. Every renderer (the web viewer, image
// observations and MuJoCo's own viewer) shows groups 0-2 and hides groups 3-5 by
// default, MuJoCo's `mjvOption` defaults. The web viewer toggles each group.
//
//   0  geoms that are both seen and collide (MuJoCo's default group)
//   1  visual-only geoms (contype = conaffinity = 0)
//   3  collision-only geoms, drawn in a flat colour when shown
//   4  debug and marker geoms
//   5  sites
//
// Imported models with their own convention (robosuite's visual group 1 and collision
// group 0, Franka Kitchen's collision group 4) are rewritten with `standardGroups`.
import {tree} from "mjcf";

export const GROUP = {both: 0, visual: 1, collision: 3, marker: 4, site: 5} as const;

/// Group and flat colour for an authored collision-only geom.
export const COLLISION = {group: GROUP.collision, rgba: [0.3, 0.7, 0.4, 0.5]};

type Node = {tag: string; attributes: Record<string, string>; children: Node[]};
type Located = Node & {file?: string; line?: number};

/// `doc` with every geom regrouped by the convention above. `visible` lists the groups
/// the source model renders: a geom there stays seen (group 0 if it collides, else 1),
/// any other geom is hidden (group 3 if it collides, else 4). Sites move to group 5.
///
/// Group-based inertia is made explicit: geoms the document's `inertiagrouprange`
/// excluded get `mass="0"`, and the range is dropped (MuJoCo's default counts every
/// group), so masses do not change. Pass `inertia` for a fragment whose range was set by
/// the model it was spliced into. Geom defaults (classes, `childclass`) are resolved.
export function standardGroups<T>(doc: T, visible: number[], {inertia}: {inertia?: number[]} = {}): T {
  const root = doc as unknown as Located;
  const compiler = root.children.find(c => c.tag === "compiler");
  const [low, high] = inertia ?? (compiler?.attributes.inertiagrouprange ?? "0 5").trim().split(/\s+/).map(Number);

  // Resolved geom defaults per class ("main" is the unnamed top-level default).
  const classes = new Map<string, Record<string, string>>();
  const collect = (n: Node, inherited: Record<string, string>) => {
    const mine = {...inherited, ...(n.children.find(c => c.tag === "geom")?.attributes ?? {})};
    classes.set(n.attributes.class ?? "main", mine);
    n.children.filter(c => c.tag === "default").forEach(c => collect(c, mine));
  };
  root.children.filter(c => c.tag === "default").forEach(d => collect(d, {}));

  const geom = (attributes: Record<string, string>, active: string) => {
    const resolved = {...classes.get(attributes.class ?? active), ...attributes};
    const group = Number(resolved.group ?? 0);
    const collides = !((resolved.contype ?? "1") === "0" && (resolved.conaffinity ?? "1") === "0");
    const seen = visible.includes(group);
    const regrouped: Record<string, string> = {
      ...attributes,
      group: String(seen ? (collides ? GROUP.both : GROUP.visual) : (collides ? GROUP.collision : GROUP.marker)),
    };
    if (group < low || group > high) regrouped.mass = "0";
    return regrouped;
  };

  const walk = (n: Located, active: string): Located => {
    let attributes = n.attributes;
    if (n.tag === "geom") attributes = geom(attributes, active);
    else if (n.tag === "site") attributes = {...attributes, group: String(GROUP.site)};
    else if (n.tag === "compiler") {
      attributes = {...attributes};
      delete attributes.inertiagrouprange;
    }
    const inner = n.tag === "body" || n.tag === "frame" ? n.attributes.childclass ?? active : active;
    // Default sections declare classes; their geoms are resolved where they apply.
    const children = n.children.map(c => n.tag === "default" ? copy(c) : walk(c, inner));
    return {tag: n.tag, attributes, children, file: n.file, line: n.line};
  };
  const copy = (n: Located): Located =>
    ({tag: n.tag, attributes: n.attributes, children: n.children.map(copy), file: n.file, line: n.line});
  return tree(walk(root, "main")) as T;
}
