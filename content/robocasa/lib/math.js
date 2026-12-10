// Small dense linear algebra and rotation conventions (robosuite's transform_utils).

export const add = (a, b) => a.map((x, i) => x + (Array.isArray(b) ? b[i] : b));
export const sub = (a, b) => a.map((x, i) => x - (Array.isArray(b) ? b[i] : b));
export const mul = (a, b) => a.map((x, i) => x * (Array.isArray(b) ? b[i] : b));
export const div = (a, b) => a.map((x, i) => x / (Array.isArray(b) ? b[i] : b));
export const neg = a => a.map(x => -x);
export const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
export const norm = a => Math.sqrt(dot(a, a));
export const sum = a => a.reduce((s, x) => s + x, 0);
export const mean = a => sum(a) / a.length;
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const abs = a => a.map(Math.abs);
export const zeros = n => new Array(n).fill(0);
export const eye = () => [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

/// Matrix product (matrices as row arrays; a vector right operand is a column).
export function matmul(a, b) {
  if (!Array.isArray(b[0])) return a.map(row => dot(row, b));
  return a.map(row => b[0].map((_, j) => row.reduce((s, x, k) => s + x * b[k][j], 0)));
}

export const transpose = m => m[0].map((_, j) => m.map(row => row[j]));

export function inv3(m) {
  const [[a, b, c], [d, e, f], [g, h, i]] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (det === 0) throw new Error("Singular matrix");
  return [
    [A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
    [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
    [C / det, -(a * h - b * g) / det, (a * e - b * d) / det],
  ];
}

/// Rotation of Euler angles as robosuite's `euler2mat` (MuJoCo's default xyz).
export function eulerMatrix(e) {
  const [ai, aj, ak] = [-e[2], -e[1], -e[0]];
  const [si, sj, sk] = [Math.sin(ai), Math.sin(aj), Math.sin(ak)];
  const [ci, cj, ck] = [Math.cos(ai), Math.cos(aj), Math.cos(ak)];
  const [cc, cs, sc, ss] = [ci * ck, ci * sk, si * ck, si * sk];
  return [
    [cj * ci, cj * si, -sj],
    [sj * cs - sc, sj * ss + cc, cj * sk],
    [sj * cc + ss, sj * sc - cs, cj * ck],
  ];
}

/// Rotation of a wxyz quaternion (normalized).
export function quatMatrix(q) {
  const n = dot(q, q);
  if (n < 4 * 2.220446049250313e-16) return eye();
  const s = Math.sqrt(2 / n);
  const [w, x, y, z] = q.map(v => v * s);
  return [
    [1 - y * y - z * z, x * y - z * w, x * z + y * w],
    [x * y + z * w, 1 - x * x - z * z, y * z - x * w],
    [x * z - y * w, y * z + x * w, 1 - x * x - y * y],
  ];
}

/// The wxyz quaternion of a rotation matrix (w >= 0).
export function matQuat(m) {
  const [[m00, m01, m02], [m10, m11, m12], [m20, m21, m22]] = m;
  const t = m00 + m11 + m22;
  let q;
  if (t > 0) {
    const s = 0.5 / Math.sqrt(t + 1);
    q = [0.25 / s, (m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s];
  } else if (m00 > m11 && m00 > m22) {
    const s = 2 * Math.sqrt(1 + m00 - m11 - m22);
    q = [(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s];
  } else if (m11 > m22) {
    const s = 2 * Math.sqrt(1 + m11 - m00 - m22);
    q = [(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s];
  } else {
    const s = 2 * Math.sqrt(1 + m22 - m00 - m11);
    q = [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s];
  }
  return q[0] < 0 ? q.map(v => -v) : q;
}

/// Extrinsic x-y-z Euler angles of a rotation matrix (robosuite's mat2euler).
export function matEuler(m) {
  const cy = Math.sqrt(m[0][0] * m[0][0] + m[1][0] * m[1][0]);
  if (cy > 1e-12) return [Math.atan2(m[2][1], m[2][2]), Math.atan2(-m[2][0], cy), Math.atan2(m[1][0], m[0][0])];
  return [Math.atan2(-m[1][2], m[1][1]), Math.atan2(-m[2][0], cy), 0];
}

export const rotZ = angle => eulerMatrix([0, 0, angle]);

/// Rotation of a geometry from its quat/euler/axisangle attributes (else identity).
export function elementRotation(element, s2a) {
  if (element.get("quat") !== null) return quatMatrix(s2a(element.get("quat")));
  if (element.get("euler") !== null) return eulerMatrix(s2a(element.get("euler")));
  if (element.get("axisangle") !== null) {
    const aa = s2a(element.get("axisangle"));
    const v = mul(aa.slice(0, 3), aa[3]);
    const angle = norm(v);
    if (!angle) return eye();
    return quatMatrix([Math.cos(angle / 2), ...mul(v, Math.sin(angle / 2) / angle)]);
  }
  return eye();
}
