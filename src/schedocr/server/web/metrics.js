// The text format Prometheus scrapes, as far as the system view needs it.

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
