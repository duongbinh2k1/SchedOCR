// The text format Prometheus scrapes, as far as the Engine page needs it, and what was read
// lately.

const LINE = /^([A-Za-z_:][\w:]*)(?:\{(.*)\})? (\S+)$/;
const LABEL = /(\w+)="((?:[^"\\]|\\.)*)"/g;

export function parse(text) {
  const series = new Map(); // name -> [{ labels, value }]
  for (const line of text.split("\n")) {
    const found = line.startsWith("#") ? null : LINE.exec(line);
    if (!found) continue;
    const labels = {};
    for (const [, key, value] of (found[2] ?? "").matchAll(LABEL)) {
      labels[key] = value.replace(/\\(.)/g, (_, c) => (c === "n" ? "\n" : c));
    }
    if (!series.has(found[1])) series.set(found[1], []);
    series.get(found[1]).push({ labels, value: Number(found[3]) });
  }
  return new Metrics(series);
}

export class Metrics {
  constructor(series) {
    this.series = series;
  }

  all(name, where = {}) {
    return (this.series.get(name) ?? []).filter(({ labels }) =>
      Object.entries(where).every(([k, v]) => labels[k] === v),
    );
  }

  // the sum over the series that match; null if there is none
  sum(name, where) {
    const found = this.all(name, where);
    return found.length ? found.reduce((total, { value }) => total + value, 0) : null;
  }
}

// The metrics read over the last keptMs.
export class Recent {
  #keptMs;
  #samples = []; // { at, metrics }, oldest first

  constructor(keptMs) {
    this.#keptMs = keptMs;
  }

  add(at, metrics) {
    this.#samples = [...this.#samples.filter((s) => at - s.at <= this.#keptMs), { at, metrics }];
  }

  // a value at each time it was there
  values(name) {
    return this.#samples.flatMap(({ at, metrics }) => {
      const value = metrics.sum(name);
      return value === null ? [] : [{ at, value }];
    });
  }

  // The growth of a counter per second over the last ms, or since the first sample if that is
  // less, and over how many seconds; null before a second sample.
  rate(name, where, ms) {
    const now = this.#samples.at(-1);
    const before = this.#samples.find((s) => now.at - s.at <= ms);
    if (before === now) return null;
    const grown = (now.metrics.sum(name, where) ?? 0) - (before.metrics.sum(name, where) ?? 0);
    const seconds = (now.at - before.at) / 1000;
    return { perSecond: grown / seconds, seconds };
  }
}
