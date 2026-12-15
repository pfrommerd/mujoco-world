// Architecture: floors, walls with door and window openings, door leaves, window sashes
// and light switches. Doors, windows and switches are fixtures with articulations, so
// tasks can open doors and windows and toggle lights.
import {Fixture} from "../lib/fixture.ts";
import {Part} from "../lib/part.tsx";
import {Rand} from "../lib/rand.ts";
import {Look} from "../look/materials.tsx";
import {round} from "../lib/math.ts";
import {Floorplan, len, Wall, WALL_T, Room} from "../plan/floorplan.ts";
import {addHandle} from "../fixtures/carcass.tsx";
import {toggle} from "../fixtures/common.tsx";

export type Arch = {static: Part; fixtures: Fixture[]};

const yawOf = (dx: number, dy: number) => Math.atan2(dy, dx);

export function buildArch(plan: Floorplan, look: Look, rand: Rand): Arch {
  const root = new Part("arch");
  const fixtures: Fixture[] = [];
  const height = plan.rooms[0]?.height ?? 2.6;
  const room = new Map(plan.rooms.map(r => [r.id, r]));
  // Floors per room, with optional rugs.
  for (const r of plan.rooms) {
    const [x0, y0, x1, y1] = r.cell;
    const floor = r.type === "bathroom" || r.type === "laundry" ? look.role("bath_tile", r.id)
      : r.type === "workshop" || r.type === "stockroom" || r.type === "commercial_kitchen" ? look.role("utility_floor", r.id)
      : r.type === "retail" || r.type === "clinic" ? look.role("commercial_floor", r.id)
      : look.role("floor", r.id);
    root.box([(x0 + x1) / 2, (y0 + y1) / 2, -0.01], [(x1 - x0) / 2, (y1 - y0) / 2, 0.01], {material: floor, name: `floor_${r.id}`});
    if ((r.type === "living" || r.type === "bedroom") && rand.fork("rug" + r.id).bool(0.6)) {
      const [ix0, iy0, ix1, iy1] = r.inner;
      const w = (ix1 - ix0) * 0.45, d = (iy1 - iy0) * 0.4;
      root.box([(ix0 + ix1) / 2, (iy0 + iy1) / 2, 0.002], [w / 2, d / 2, 0.002], {material: look.role("rug", r.id), collide: false, group: 1});
    }
  }
  for (const w of plan.walls) buildWall(root, w, look, room, height, rand.fork(w.id), fixtures);
  // A light switch beside each room's first door.
  for (const r of plan.rooms) {
    const sw = switchFor(r, plan, look, rand.fork("switch" + r.id));
    if (sw) fixtures.push(sw);
  }
  return {static: root, fixtures};
}

function buildWall(root: Part, w: Wall, look: Look, rooms: Map<string, Room>, height: number, rand: Rand, fixtures: Fixture[]) {
  const L = len(w);
  const ux = (w.b[0] - w.a[0]) / L, uy = (w.b[1] - w.a[1]) / L;
  // The left side of a -> b is +normal: (-uy, ux).
  const nx = -uy, ny = ux;
  const yaw = yawOf(ux, uy);
  const quat = [Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)];
  const wallMaterial = (id?: string) => {
    const type = id ? rooms.get(id)?.type : undefined;
    const role = type === "bathroom" ? "bath_tile"
      : type === "clinic" || type === "commercial_kitchen" || type === "retail" ? "commercial_wall"
      : "wall";
    return look.role(role, id ?? "exterior");
  };
  const leftMat = wallMaterial(w.left), rightMat = wallMaterial(w.right);
  const t = WALL_T / 2;
  // Extend exterior walls by half a thickness so corners close.
  const ext = w.exterior ? t : 0;
  const piece = (s0: number, s1: number, z0: number, z1: number) => {
    if (s1 - s0 < 0.005 || z1 - z0 < 0.005) return;
    const sm = (s0 + s1) / 2;
    const cx = w.a[0] + ux * sm, cy = w.a[1] + uy * sm, cz = (z0 + z1) / 2;
    for (const [side, mat] of [[1, leftMat], [-1, rightMat]] as const) {
      root.box([cx + nx * side * t / 2, cy + ny * side * t / 2, cz], [(s1 - s0) / 2, t / 2, (z1 - z0) / 2], {material: mat, quat});
    }
  };
  const openings = w.openings.slice().sort((a, b) => a.at - b.at);
  let s = -ext;
  for (const o of openings) {
    const o0 = o.at - o.width / 2, o1 = o.at + o.width / 2;
    piece(s, o0, 0, height);
    piece(o0, o1, o.z1, height);
    if (o.z0 > 0) piece(o0, o1, 0, o.z0);
    s = o1;
    const c = [w.a[0] + ux * o.at, w.a[1] + uy * o.at];
    if (o.kind === "door") fixtures.push(door(`door_${w.id}_${Math.round(o.at * 100)}`, o, c, yaw, w, look, rand));
    if (o.kind === "window") fixtures.push(windowFixture(`window_${w.id}_${Math.round(o.at * 100)}`, o, c, yaw, w, look, rand));
    if (o.kind === "arch" || o.kind === "door") {
      // Trim around the opening on both faces.
      const trim = look.role("door", "house");
      for (const side of [1, -1]) {
        for (const e of [o0, o1]) {
          const px = w.a[0] + ux * e + nx * side * (t + 0.005), py = w.a[1] + uy * e + ny * side * (t + 0.005);
          root.box([px, py, o.z1 / 2], [0.03, 0.005, o.z1 / 2], {material: trim, quat, collide: false, group: 1});
        }
      }
    }
  }
  piece(s, L + ext, 0, height);
  // Baseboards on room faces.
  const base = look.role("baseboard");
  for (const [side, id] of [[1, w.left], [-1, w.right]] as const) {
    if (!id) continue;
    let s0 = 0;
    for (const o of [...openings.filter(o => o.z0 === 0), {at: L + 1, width: 0}]) {
      const e = Math.min(o.at - o.width / 2, L);
      if (e - s0 > 0.05) {
        const sm = (s0 + e) / 2;
        root.box([w.a[0] + ux * sm + nx * side * (t + 0.006), w.a[1] + uy * sm + ny * side * (t + 0.006), 0.04], [(e - s0) / 2, 0.006, 0.04], {material: base, quat, collide: false, group: 1});
      }
      s0 = o.at + o.width / 2;
    }
  }
}

function door(id: string, o: Wall["openings"][number], c: number[], wallYaw: number, w: Wall, look: Look, rand: Rand): Fixture {
  const width = o.width - 0.04, h = o.z1 - 0.02;
  const fx = new Fixture(id, "door", [o.width, WALL_T, o.z1], {mount: "wall", tags: ["door", "room_door", o.style ?? "lever"], clearance: 0});
  // Fixture front (-y) faces the room the door swings into: wall left side is +normal.
  const intoLeft = o.into === w.left;
  fx.place([c[0], c[1], 0], wallYaw + (intoLeft ? Math.PI : 0));
  fx.room = o.into ?? "";
  const leaf = look.role("door", "house");
  const hw = look.role("hardware", "house");
  const t = 0.04;
  if (o.style === "sliding") {
    const panel = fx.root.child("leaf", [0, -WALL_T / 2 - t / 2 - 0.005, h / 2 + 0.01], {type: "slide", axis: [1, 0, 0], range: [0, width], damping: 8, frictionloss: 1});
    panel.box([0, 0, 0], [width / 2 + 0.02, t / 2, h / 2], {material: leaf, density: 300});
    const site = addHandle(panel, "edge", [-width / 2 + 0.06, -t / 2, 0], width, h, hw, "vertical", `${id}_leaf`);
    fx.art("leaf", "sliding_door", panel, 0, width * 0.9, ["door"], site);
  } else {
    // Hinge side along local x; positive joint angles swing the leaf toward -y.
    const sx = (o.hinge === "start") !== intoLeft ? -1 : 1;
    // The hinge sits just inside the opening so the open leaf clears the wall return.
    const leafPart = fx.root.child("leaf", [sx * (width / 2 - 0.035), -WALL_T / 2 + t / 2 + 0.005, 0.01],
      {type: "hinge", axis: [0, 0, 1], range: sx < 0 ? [-1.75, 0] : [0, 1.75], damping: 5, frictionloss: 2});
    leafPart.box([-sx * (width / 2 - 0.04), 0, h / 2], [width / 2 - 0.045, t / 2, h / 2], {material: leaf, density: 350});
    // Handles on both faces at 1 m.
    const style = o.style === "knob" ? "knob" : "bar";
    const site = addHandle(leafPart, style, [-sx * (width - 0.15), -t / 2, 1.0], width, h, hw, "horizontal", `${id}_leaf`);
    addHandle(leafPart, style, [-sx * (width - 0.15), t / 2 + 0.06, 1.0], width, h, hw, "horizontal", `${id}_leaf_back`);
    fx.art("leaf", "door", leafPart, 0, sx < 0 ? -1.4 : 1.4, ["door"], site);
  }
  fx.params = {style: o.style, width: o.width};
  void rand;
  return fx;
}

function windowFixture(id: string, o: Wall["openings"][number], c: number[], wallYaw: number, w: Wall, look: Look, rand: Rand): Fixture {
  const width = o.width, h = o.z1 - o.z0;
  const fx = new Fixture(id, "window", [width, WALL_T, h], {mount: "wall", tags: ["window"], clearance: 0, elevation: o.z0});
  // Front faces the room (exterior walls have the room on the left).
  fx.place([c[0], c[1], 0], wallYaw + Math.PI);
  fx.room = w.left;
  const frame = look.role("window_frame");
  const glass = look.role("glass");
  const ft = 0.04;
  const root = fx.root;
  root.box([-width / 2 + ft / 2, 0, h / 2], [ft / 2, WALL_T / 2, h / 2], {material: frame});
  root.box([width / 2 - ft / 2, 0, h / 2], [ft / 2, WALL_T / 2, h / 2], {material: frame});
  root.box([0, 0, ft / 2], [width / 2 - ft, WALL_T / 2, ft / 2], {material: frame});
  root.box([0, 0, h - ft / 2], [width / 2 - ft, WALL_T / 2, ft / 2], {material: frame});
  // Upper fixed pane (outer track) and a lower sash on the inner track that slides up.
  const ph = (h - 2 * ft) / 2;
  root.box([0, 0.02, ft + ph * 1.5], [width / 2 - ft, 0.006, ph / 2], {material: glass, collide: false, group: 1});
  root.box([0, 0.02, ft + ph], [width / 2 - ft, 0.012, 0.015], {material: frame});
  // Sash windows hold their position by friction (balanced sashes).
  const sash = root.child("sash", [0, -0.015, ft + ph / 2], {type: "slide", axis: [0, 0, 1], range: [0, ph * 0.9], damping: 20, frictionloss: 60});
  sash.box([0, 0, 0], [width / 2 - ft, 0.012, ph / 2], {material: frame, density: 200});
  sash.box([0, -0.0125, 0], [width / 2 - ft - 0.03, 0.0005, ph / 2 - 0.03], {material: glass, collide: false, group: 1});
  const site = addHandle(sash, "edge", [0, -0.012, -ph / 2 + 0.04], width, ph, look.role("hardware", "house"), "horizontal", `${id}_sash`);
  fx.art("sash", "sash", sash, 0, ph * 0.6, ["window"], site);
  // Interior sill: a shallow ledge, so it clears counters and furniture below it.
  root.box([0, -WALL_T / 2 - 0.05, -0.01], [width / 2 + 0.04, 0.055, 0.012], {material: frame});
  fx.region("sill", "surface", root, [0, -WALL_T / 2 - 0.05, 0.06], [width / 2 - 0.02, 0.05, 0.06], ["windowsill", "sill", "top"]);
  void rand;
  return fx;
}

function switchFor(r: Room, plan: Floorplan, look: Look, rand: Rand): Fixture | undefined {
  // Find a door or opening into this room and put the switch beside it on the room side.
  for (const w of plan.walls) {
    if (w.left !== r.id && w.right !== r.id) continue;
    const o = w.openings.find(o => o.kind === "door" || o.kind === "arch" || o.kind === "open");
    if (!o) continue;
    const L = len(w);
    const ux = (w.b[0] - w.a[0]) / L, uy = (w.b[1] - w.a[1]) / L;
    const side = w.left === r.id ? 1 : -1;
    const nx = -uy * side, ny = ux * side;
    const along = o.at + (o.at + o.width / 2 + 0.25 < L ? o.width / 2 + 0.15 : -o.width / 2 - 0.15);
    const p = [w.a[0] + ux * along + nx * (WALL_T / 2 + 0.01), w.a[1] + uy * along + ny * (WALL_T / 2 + 0.01)];
    const fx = new Fixture(`switch_${r.id}`, "light_switch", [0.08, 0.02, 0.12], {mount: "wall", elevation: 1.1, tags: ["light_switch", "switch"], clearance: 0});
    // Front faces into the room along (nx, ny): yaw with (sin yaw, -cos yaw) = n.
    fx.place([p[0], p[1], 0], Math.atan2(nx, -ny));
    fx.room = r.id;
    fx.root.box([0, 0, 0.06], [0.04, 0.006, 0.06], {material: look.color("plastic", [0.96, 0.96, 0.95, 1], "switchplate")});
    toggle(fx, fx.root, "switch", [0, -0.012, 0.06], [1, 0, 0], look.color("plastic", [0.98, 0.98, 0.97, 1], "rocker"), `light_${r.id}`, [0.012, 0.006, 0.02]);
    void rand;
    return fx;
  }
  return undefined;
}

export {round};
