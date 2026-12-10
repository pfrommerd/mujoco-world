// Python-like helpers for ported configuration code.

/// A deep copy of plain objects and arrays; class instances are shared.
export function deepcopy(value) {
  if (Array.isArray(value)) return value.map(deepcopy);
  if (value !== null && typeof value === "object" && Object.getPrototypeOf(value) === Object.prototype) {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, deepcopy(v)]));
  }
  return value;
}

export const isPlainObject = v => v !== null && typeof v === "object" && Object.getPrototypeOf(v) === Object.prototype;

/// Remove and return `object[key]` (or `fallback`).
export function pop(object, key, fallback = undefined) {
  if (!(key in object)) {
    if (fallback === undefined) throw new Error(`Missing ${key}`);
    return fallback;
  }
  const value = object[key];
  delete object[key];
  return value;
}

export const range = n => Array.from({length: n}, (_, i) => i);
export const zip = (...lists) => lists[0].map((_, i) => lists.map(l => l[i]));
