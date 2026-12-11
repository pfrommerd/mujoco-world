// Deterministic random streams for scene generation.
//
// The host `rng` caps a build at 1024 named streams, so each generation stage takes one
// host stream for its seed and derives any number of local streams from it with `fork`.
// `Rand` is sfc32 seeded through a string hash: fast, portable and fully reproducible.
import {rng} from "mjcf";

const hash = (text: string, seed = 0x811c9dc5) => {
  let h = seed >>> 0;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
};

export class Rand {
  private a: number; private b: number; private c: number; private d: number;
  readonly seed: number;

  constructor(seed: number) {
    this.seed = seed >>> 0;
    this.a = 0x9e3779b9; this.b = 0x243f6a88; this.c = 0xb7e15162; this.d = this.seed;
    for (let i = 0; i < 12; i++) this.next();
  }

  /// A stream seeded from a host `rng` stream, so builds differ by compile seed.
  static stage(label: string): Rand {
    return new Rand(rng.fork("indoor/" + label).integer(0, 2 ** 32));
  }

  /// An independent child stream. The same label always yields the same stream.
  fork(label: string | number): Rand {
    return new Rand(hash(String(label), this.seed ^ 0x5bd1e995));
  }

  next(): number {
    const t = (((this.a + this.b) >>> 0) + this.d) >>> 0;
    this.d = (this.d + 1) >>> 0;
    this.a = this.b ^ (this.b >>> 9);
    this.b = (this.c + (this.c << 3)) >>> 0;
    this.c = ((this.c << 21) | (this.c >>> 11)) >>> 0;
    this.c = (this.c + t) >>> 0;
    return t / 4294967296;
  }

  float(low = 0, high = 1): number { return low + (high - low) * this.next(); }
  /// An integer in [low, high).
  int(low: number, high: number): number { return Math.floor(this.float(low, high)); }
  bool(p = 0.5): boolean { return this.next() < p; }
  normal(mean = 0, sd = 1): number {
    const u = 1 - this.next(), v = this.next();
    return mean + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  choice<T>(items: readonly T[]): T {
    if (!items.length) throw new RangeError("choice of an empty list");
    return items[this.int(0, items.length)];
  }
  /// A key of `weights` drawn with probability proportional to its weight.
  weighted<K extends string>(weights: Partial<Record<K, number>>): K {
    const entries = Object.entries(weights) as [K, number][];
    const total = entries.reduce((s, [, w]) => s + Math.max(0, w), 0);
    let x = this.float(0, total);
    for (const [k, w] of entries) {
      x -= Math.max(0, w);
      if (x < 0) return k;
    }
    return entries[entries.length - 1][0];
  }
  shuffle<T>(items: readonly T[]): T[] {
    const out = items.slice();
    for (let i = out.length - 1; i > 0; i--) {
      const j = this.int(0, i + 1);
      [out[i], out[j]] = [out[j], out[i]];
    }
    return out;
  }
  /// `k` distinct items in random order.
  sample<T>(items: readonly T[], k: number): T[] { return this.shuffle(items).slice(0, k); }
  /// A value from a [low, high] range, or the value itself.
  range(r: number | readonly [number, number]): number {
    return typeof r === "number" ? r : this.float(r[0], r[1]);
  }
}

export {hash};
