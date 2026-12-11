// Small vector, quaternion and 2D geometry helpers (quaternions are MuJoCo WXYZ).

export type V3 = [number, number, number];
export type Q = [number, number, number, number];

export const r4 = (x: number) => Math.round(x * 1e4) / 1e4;

// Boa (0.21, the world compiler's JS engine) can panic when it garbage-collects a Map or
// Set iterator while that collection is in use, so long-lived collections are listed
// with forEach (no iterator object) instead of for-of or spreads.
export function values<V>(collection: {forEach(f: (v: V) => void): void}): V[] {
  const out: V[] = [];
  collection.forEach(v => out.push(v));
  return out;
}
export function copyMap<K, V>(map: Map<K, V>): Map<K, V> {
  const out = new Map<K, V>();
  map.forEach((v, k) => out.set(k, v));
  return out;
}
export const round = (v: number[]) => v.map(r4);
export const add = (a: number[], b: number[]) => a.map((x, i) => x + b[i]) as V3;
export const sub = (a: number[], b: number[]) => a.map((x, i) => x - b[i]) as V3;
export const scale = (a: number[], s: number) => a.map(x => x * s) as V3;
export const dot = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i], 0);
export const norm = (a: number[]) => Math.sqrt(dot(a, a));
export const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

export const yawQuat = (yaw: number): Q => [Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)];
export function axisQuat(axis: number[], angle: number): Q {
  const n = norm(axis) || 1, s = Math.sin(angle / 2) / n;
  return [Math.cos(angle / 2), axis[0] * s, axis[1] * s, axis[2] * s];
}
export function qmul(a: Q, b: Q): Q {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}
export function qrot(q: Q, v: number[]): V3 {
  const [w, x, y, z] = q;
  const p: Q = [0, v[0], v[1], v[2]];
  const r = qmul(qmul(q, p), [w, -x, -y, -z]);
  return [r[1], r[2], r[3]];
}
/// Rotate (x, y) by yaw.
export const rot2 = (x: number, y: number, yaw: number): [number, number] =>
  [x * Math.cos(yaw) - y * Math.sin(yaw), x * Math.sin(yaw) + y * Math.cos(yaw)];

/// A rigid transform: position and orientation.
export type Pose = {pos: V3; quat: Q};
export const IDENTITY: Pose = {pos: [0, 0, 0], quat: [1, 0, 0, 0]};
export const compose = (a: Pose, b: Pose): Pose => ({pos: add(a.pos, qrot(a.quat, b.pos)), quat: qmul(a.quat, b.quat)});
export const at = (pos: number[], yaw = 0): Pose => ({pos: [pos[0], pos[1], pos[2] ?? 0], quat: yawQuat(yaw)});

// ---------------------------------------------------------------- 2D boxes

/// An oriented rectangle on the floor: center, half extents and yaw.
export type Rect = {cx: number; cy: number; hx: number; hy: number; yaw: number};

export function corners(r: Rect): [number, number][] {
  return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([sx, sy]) => {
    const [x, y] = rot2(sx * r.hx, sy * r.hy, r.yaw);
    return [r.cx + x, r.cy + y];
  });
}

/// Whether two oriented rectangles overlap (separating axis test), with `margin`.
export function overlaps(a: Rect, b: Rect, margin = 0): boolean {
  const ca = corners({...a, hx: a.hx + margin, hy: a.hy + margin}), cb = corners(b);
  for (const r of [a, b]) {
    for (const yaw of [r.yaw, r.yaw + Math.PI / 2]) {
      const ax = [Math.cos(yaw), Math.sin(yaw)];
      const pa = ca.map(p => p[0] * ax[0] + p[1] * ax[1]);
      const pb = cb.map(p => p[0] * ax[0] + p[1] * ax[1]);
      if (Math.max(...pa) <= Math.min(...pb) || Math.max(...pb) <= Math.min(...pa)) return false;
    }
  }
  return true;
}

export function contains(r: Rect, x: number, y: number, margin = 0): boolean {
  const [u, v] = rot2(x - r.cx, y - r.cy, -r.yaw);
  return Math.abs(u) <= r.hx - margin && Math.abs(v) <= r.hy - margin;
}

/// Axis-aligned bounds [x0, y0, x1, y1].
export type AABB = [number, number, number, number];
export const aabbRect = ([x0, y0, x1, y1]: AABB): Rect => ({cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, hx: (x1 - x0) / 2, hy: (y1 - y0) / 2, yaw: 0});
export const area = ([x0, y0, x1, y1]: AABB) => (x1 - x0) * (y1 - y0);

export function hsv(h: number, s: number, v: number, a = 1): number[] {
  const f = (n: number) => {
    const k = (n + h * 6) % 6;
    return v - v * s * Math.max(0, Math.min(k, 4 - k, 1));
  };
  return [r4(f(5)), r4(f(3)), r4(f(1)), a];
}
