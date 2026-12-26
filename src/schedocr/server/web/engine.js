// The engine: what it is doing now, from the metrics Prometheus reads.

import * as api from "./api.js";
import { Chart } from "./chart.js";
import { el, gib, seconds, svg } from "./dom.js";
import { parse } from "./metrics.js";

const POLL_MS = 2000;
const KEPT_MS = 180_000; // the memory chart
const RATE_MS = 60_000; // pages per minute: over the last minute

// The steps of a page (02-architecture §2.3), by column and row.
const STEPS = [
  { kind: "layout", name: "Layout", column: 1, row: 2 },
  { kind: "text_det", name: "Text detection", column: 2, row: 1 },
  { kind: "table", name: "Tables", column: 2, row: 2 },
  { kind: "formula", name: "Formulas", column: 2, row: 3 },
  { kind: "text_rec", name: "Text recognition", column: 3, row: 1 },
  { kind: null, name: "Assembly", column: 4, row: 2 }, // on the CPU, by no model
];
const FLOWS = [
  ["layout", "text_det"], ["layout", "table"], ["layout", "formula"], ["text_det", "text_rec"],
  ["text_rec", null], ["table", null], ["formula", null],
];
const COLUMNS = 4;
const ROWS = 3;

// the planner's switches (planner/policies), in words
const POLICIES = {
  order: ["Order of work", { edf: "earliest deadline first", fifo: "as it arrived" }],
  batch: ["Batch size", { memory: "by free memory", fixed: "fixed" }],
  residency: ["Model to evict", {
    lookahead: "needed last", lru: "least recently used", all: "none, all stay loaded",
  }],
  oom: ["When memory runs out", { recover: "split and retry", basic: "smaller batches" }],
  placement: ["Models on workers", { shared: "any on any", fixed: "each on its own" }],
};

const card = (name, cls, ...content) =>
  el("section", { class: `panel ${cls}` }, name && el("h2", {}, name), content);

export class Engine {
  #root;
  #onAnswer;
  #samples = []; // { at, metrics }, of the last KEPT_MS
  #parts = null; // what is updated, once the page is built
  #info = null;
  #timer = null;
  #visible = false;

  constructor(root, onAnswer) {
    this.#root = root;
    this.#onAnswer = onAnswer;
    document.addEventListener("visibilitychange", () => this.#poll());
  }

  show() {
    this.#visible = true;
    this.#poll();
  }

  hide() {
    this.#visible = false;
    clearTimeout(this.#timer);
  }

  async #poll() {
    clearTimeout(this.#timer);
    if (document.hidden || !this.#visible) return;
    try {
      const [info, text] = await Promise.all([api.info(), api.metricsText()]);
      this.#onAnswer(true);
      this.#take(info, parse(text));
    } catch (e) {
      if (!(e instanceof api.ApiError)) throw e;
      this.#onAnswer(e.status !== 0);
    } finally {
      clearTimeout(this.#timer);
      if (this.#visible) this.#timer = setTimeout(() => this.#poll(), POLL_MS);
    }
  }

  #take(info, metrics) {
    if (this.#info?.clock_origin_ns !== info.clock_origin_ns) {
      this.#samples = []; // another server: its counts start again
      this.#info = info;
      this.#build(metrics);
    }
    const at = performance.now();
    this.#samples = [...this.#samples.filter((s) => at - s.at <= KEPT_MS), { at, metrics }];
    this.#update(metrics);
  }

  // The growth of a counter per second over the last ms; null before a second sample.
  #rate(name, where, ms) {
    const now = this.#samples.at(-1);
    const before = this.#samples.find((s) => now.at - s.at <= ms);
    if (before === now) return null;
    const grown = (now.metrics.sum(name, where) ?? 0) - (before.metrics.sum(name, where) ?? 0);
    return grown / ((now.at - before.at) / 1000);
  }

  // --- built once per server --------------------------------------------------------------

  #build(m) {
    const { workers, budget_bytes, policies, slo, gpu, version } = this.#info;
    const parts = { numbers: {}, steps: new Map(), flows: new Map(), workers: new Map() };
    const number = (name, label) => {
      const value = el("strong", {}, "–");
      const note = el("span", { class: "muted" });
      parts.numbers[name] = { value, note };
      return el("div", {}, el("span", { class: "label" }, label), value, note);
    };
    const chart = new Chart({ span: KEPT_MS, format: gib });
    parts.chart = chart;
    parts.memory = el("p", { class: "figure" });
    const ids = [...new Set(m.all("schedocr_model_loaded").map((s) => s.labels.worker))].sort();
    parts.facts = el("dl", {});
    this.#parts = parts;
    this.#root.replaceChildren(
      el("header", {}, el("h1", {}, "Engine"), (parts.state = el("span", { class: "chip" }))),
      el("section", { class: "panel numbers" },
        number("busy", "In progress"), number("done", "Done"), number("onTime", "On time"),
        number("failed", "Failed"), number("rate", "Pages per minute")),
      card("What waits where", "flow", this.#pipeline(parts)),
      card("GPU memory", "memory", parts.memory, chart.node),
      card(ids.length > 1 ? "Workers" : "Worker", "workers", ids.map((id) => this.#worker(id, m, parts))),
      card("Since the start", "facts", parts.facts),
      card("Setup", "facts", facts([
        ["GPU", gpu], ["Workers", `${workers} × ${gib(budget_bytes)}`],
        ["Deadline", `${seconds(slo.base_s)} + ${seconds(slo.per_page_s)} per page`],
        ...Object.entries(policies).map(([k, v]) => [POLICIES[k]?.[0] ?? k, POLICIES[k]?.[1][v] ?? v]),
        ["Version", version],
      ])),
      el("p", { class: "muted foot" }, "For history, alerts and logs, run make monitoring and open ",
        el("a", { href: `http://${location.hostname}:3000/`, target: "_blank", rel: "noreferrer" }, "Grafana"), "."),
    );
  }

  #pipeline(parts) {
    const known = STEPS.filter((s) => s.kind === null || s.kind in this.#info.models);
    // kinds of another workflow: listed after the picture's own
    const others = Object.keys(this.#info.models).filter((k) => !STEPS.some((s) => s.kind === k));
    const step = ({ kind, name, column, row }) => {
      const waiting = el("strong", {}, "0");
      const node = el("div", { class: "step", style: column ? { "grid-column": column, "grid-row": row } : {} },
        el("span", { class: "name" }, name), waiting,
        el("span", { class: "muted" }, kind === null ? "pages, on the CPU" : "waiting"));
      parts.steps.set(kind, { node, waiting });
      return node;
    };
    const centre = (s) => [((s.column - 0.5) / COLUMNS) * 100, ((s.row - 0.5) / ROWS) * 100];
    const lines = svg("svg", { class: "flows", viewBox: "0 0 100 100", preserveAspectRatio: "none", "aria-hidden": "true" });
    for (const [from, to] of FLOWS) {
      const [a, b] = [from, to].map((kind) => known.find((s) => s.kind === kind));
      if (!a || !b) continue;
      const [[x1, y1], [x2, y2]] = [centre(a), centre(b)];
      // across most of the way, then to its row: a line that passes a column does so at its own height
      const [turn, end] = a.column === 1 ? [x1 + 12.5, x2] : [x2 - 12.5, x2];
      const path = svg("path", {
        d: `M${x1},${y1}H${turn - 4}C${turn},${y1} ${turn},${y2} ${turn + 4},${y2}H${end}`,
        "vector-effect": "non-scaling-stroke",
      });
      parts.flows.set(`${from} ${to}`, path);
      lines.append(path);
    }
    return el("div", { class: "pipeline" }, lines, known.map(step),
      others.map((kind) => step({ kind, name: kind.replaceAll("_", " ") })));
  }

  #worker(id, m, parts) {
    const meter = (name) => {
      const value = el("span", {});
      const fill = el("span", { class: "fill" });
      const node = el("div", { class: "meter" }, el("span", { class: "muted" }, name), value,
        el("div", { class: "bar" }, fill));
      return { node, value, fill };
    };
    const busy = meter("Busy");
    const memory = meter("Memory, highest so far");
    const models = new Map(m.all("schedocr_model_loaded", { worker: id }).map(({ labels }) => {
      const [kind, model] = labels.model.split("/");
      const name = STEPS.find((s) => s.kind === kind)?.name ?? kind;
      return [labels.model, el("li", {}, el("span", {}, name), el("span", { class: "muted" }, model))];
    }));
    parts.workers.set(id, { busy, memory, models });
    return el("div", { class: "worker" },
      this.#info.workers > 1 && el("h3", {}, id), busy.node, memory.node,
      el("ul", { "aria-label": "Models" }, [...models.values()]));
  }

  // --- at every answer ------------------------------------------------------------------------

  #update(m) {
    const n = (name, where) => m.sum(name, where) ?? 0;
    const { numbers, steps, flows, workers, chart } = this.#parts;
    const put = (name, value, note = "") => {
      numbers[name].value.textContent = value;
      numbers[name].note.textContent = note;
    };
    const running = n("schedocr_jobs_in_flight");
    const done = n("schedocr_jobs_finished_total", { outcome: "done" });
    const onTime = n("schedocr_jobs_on_time_total");
    const perSecond = this.#rate("schedocr_pages_done_total", {}, RATE_MS);
    put("busy", running);
    put("done", done);
    put("onTime", done ? `${Math.round((100 * onTime) / done)}%` : "–", done ? `${onTime} of ${done}` : "");
    put("failed", n("schedocr_jobs_finished_total", { outcome: "failed" }));
    put("rate", perSecond === null ? "–" : (60 * perSecond).toFixed(0), "last minute");
    this.#parts.state.textContent = running ? "Working" : "Idle";
    this.#parts.state.className = `chip ${running ? "busy" : ""}`;

    for (const [kind, { node, waiting }] of steps) {
      const count = kind === null
        ? n("schedocr_pages_assembling") + n("schedocr_pages_to_assemble")
        : n("schedocr_queued_tasks", { kind });
      waiting.textContent = count;
      node.classList.toggle("has", count > 0);
      for (const [name, path] of flows) {
        if (name.endsWith(` ${kind}`)) path.classList.toggle("has", count > 0);
      }
    }
    for (const [id, { busy, memory, models }] of workers) {
      const share = this.#rate("schedocr_worker_busy_seconds_total", { worker: id }, 3 * POLL_MS);
      const percent = Math.min(100, Math.round(100 * (share ?? 0)));
      busy.value.textContent = `${percent}%`;
      busy.fill.style.width = `${percent}%`;
      const budget = this.#info.budget_bytes;
      const most = n("schedocr_worker_allocator_peak_bytes", { worker: id });
      memory.value.textContent = `${gib(most)} of ${gib(budget)}`;
      memory.fill.style.width = `${Math.min(100, (100 * most) / budget)}%`;
      for (const { labels, value } of m.all("schedocr_model_loaded", { worker: id })) {
        models.get(labels.model)?.classList.toggle("in", value > 0);
      }
    }
    const used = m.sum("schedocr_gpu_memory_used_bytes");
    const total = m.sum("schedocr_gpu_memory_total_bytes");
    chart.node.hidden = used === null;
    this.#parts.memory.replaceChildren(...(used === null
      ? ["The GPU does not report its memory."]
      : [el("strong", {}, gib(used)), ` of ${gib(total)}, all programs together`]));
    if (used !== null) {
      const points = this.#samples.flatMap((s) => {
        const value = s.metrics.sum("schedocr_gpu_memory_used_bytes");
        return value === null ? [] : [{ at: s.at, value }];
      });
      chart.update(points, total, `GPU memory in use: ${gib(used)} of ${gib(total)}`);
    }
    this.#parts.facts.replaceChildren(...facts([
      ["Pages read", n("schedocr_pages_done_total")],
      ["Batches run", n("schedocr_batches_total")],
      ["Out of memory", n("schedocr_ooms_total")],
      ["Models loaded", n("schedocr_model_loads_total")],
      ["Models evicted", n("schedocr_model_evictions_total")],
      ["Workers restarted", n("schedocr_worker_restarts_total")],
    ]).children);
  }
}

const facts = (rows) =>
  el("dl", {}, rows.map(([name, value]) => [el("dt", {}, name), el("dd", {}, String(value))]));
