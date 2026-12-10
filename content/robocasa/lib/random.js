// A numpy.random.Generator-like interface over a build-time RNG stream (`rng` from
// "mjcf", or one of its forks), for code ported from RoboCasa.

export class Generator {
  /// `stream`: an object with float(low, high) (uniform in [low, high)).
  constructor(stream) {
    this.stream = stream;
  }

  fork(label) {
    return new Generator(this.stream.fork(label));
  }

  random() {
    return this.stream.float(0, 1);
  }

  /// A uniform draw in [low, high); with `size`, an array of draws.
  uniform(low = 0, high = 1, size = null) {
    // As numpy: low + (high - low) * u, also when low > high.
    if (size === null) return low + (high - low) * this.random();
    return Array.from({length: size}, () => this.uniform(low, high));
  }

  /// An integer in [low, high) (or [0, low) with one argument).
  /** @param {number} low @param {number | null} high */
  integers(low, high = null) {
    if (high === null) [low, high] = [0, low];
    if (high <= low) throw new RangeError(`integers: empty range [${low}, ${high})`);
    return Math.min(high - 1, low + Math.floor(this.random() * (high - low)));
  }

  /// One element of `values`, optionally with probabilities `p`.
  choice(values, p = null) {
    if (!values.length) throw new RangeError("choice from an empty sequence");
    if (p === null) return values[this.integers(values.length)];
    const total = p.reduce((a, b) => a + b, 0);
    let x = this.random() * total;
    for (let i = 0; i < values.length; i++) {
      x -= p[i];
      if (x < 0) return values[i];
    }
    return values[values.length - 1];
  }

  shuffle(values) {
    for (let i = values.length - 1; i > 0; i--) {
      const j = this.integers(i + 1);
      [values[i], values[j]] = [values[j], values[i]];
    }
    return values;
  }
}
