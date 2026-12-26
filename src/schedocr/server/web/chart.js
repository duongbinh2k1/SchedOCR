// One quantity over the last minutes, against the most it can be: an area under a line, and a
// readout under the pointer.

import { el, svg } from "./dom.js";

const PAD = 6; // above the line of the maximum

export class Chart {
  #points = []; // { at, value }, the oldest first; at in ms
  #pointer = null; // x of the pointer over the chart

  constructor({ span, format }) {
    this.span = span; // ms shown
    this.format = format;
    this.canvas = svg("svg", { role: "img" });
    this.tip = el("div", { class: "tip", hidden: true });
    this.node = el("div", { class: "chart" }, this.canvas, this.tip);
    this.node.addEventListener("pointermove", (e) => {
      this.#pointer = e.clientX - this.node.getBoundingClientRect().left;
      this.#draw();
    });
    this.node.addEventListener("pointerleave", () => {
      this.#pointer = null;
      this.#draw();
    });
    new ResizeObserver(() => this.#draw()).observe(this.node);
  }

  update(points, max, words) {
    this.#points = points;
    this.max = max;
    this.canvas.setAttribute("aria-label", words);
    this.#draw();
  }

  #draw() {
    const { clientWidth: width, clientHeight: height } = this.node;
    if (!width || !this.#points.length) return;
    const now = this.#points.at(-1).at;
    const x = (at) => width - ((now - at) / this.span) * width;
    const y = (value) => height - (value / this.max) * (height - PAD);
    const line = this.#points.map((p) => `${x(p.at).toFixed(1)},${y(p.value).toFixed(1)}`);
    this.canvas.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const parts = [
      svg("path", { class: "area", d: `M${x(this.#points[0].at)},${height}L${line.join("L")}L${width},${height}Z` }),
      svg("polyline", { class: "line", points: line.join(" ") }),
      svg("line", { class: "max", x1: 0, x2: width, y1: PAD, y2: PAD }),
      svg("text", { class: "max-name", x: 0, y: PAD + 17 }, `all of it: ${this.format(this.max)}`),
    ];
    this.tip.hidden = this.#pointer === null;
    if (this.#pointer !== null) {
      const nearest = this.#points.reduce((best, p) =>
        Math.abs(x(p.at) - this.#pointer) < Math.abs(x(best.at) - this.#pointer) ? p : best);
      const [px, py] = [x(nearest.at), y(nearest.value)];
      parts.push(svg("line", { class: "cross", x1: px, x2: px, y1: 0, y2: height }),
        svg("circle", { class: "dot", cx: px, cy: py, r: 5 }));
      const ago = Math.round((now - nearest.at) / 1000);
      this.tip.replaceChildren(el("strong", {}, this.format(nearest.value)),
        ago ? `${ago} s ago` : "now");
      this.tip.style.left = `${Math.min(Math.max(px, 50), width - 50)}px`;
      this.tip.style.top = `${py}px`;
    }
    this.canvas.replaceChildren(...parts);
  }
}
