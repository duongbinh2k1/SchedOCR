// The documents: sending files, and a card for each document.

import * as api from "./api.js";
import { count, el, icon } from "./dom.js";
import { active, address, chip, key, pages, title } from "./jobs.js";

// The files the server takes (server/intake.py).
const TYPES = [".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"];
const THUMBNAIL_PX = 480;

const accepted = (file) => TYPES.some((type) => file.name.toLowerCase().endsWith(type));

// A page on its way from an image to text: its blocks marked in the colours of the viewer.
function picture() {
  const roles = ["title", "text", "figure", "text", "table", "formula"];
  return el("div", { class: "picture", "aria-hidden": "true" },
    el("div", { class: "leaf" }, roles.map((role) => el("i", { "data-role": role }))));
}

export class Library {
  #jobs;
  #cards = new Map(); // key -> { node, state }
  #sending = 0;
  #waiting = []; // a card for each document on its way
  #visible = false;
  #onJobs = () => this.#draw();

  constructor(root, jobs) {
    this.#jobs = jobs;
    this.input = el("input", {
      id: "files", type: "file", multiple: true, class: "unseen",
      accept: TYPES.join(","),
      onchange: () => {
        this.#send([...this.input.files]);
        this.input.value = "";
      },
    });
    this.combine = el("input", { id: "combine", type: "checkbox", role: "switch" });
    this.notice = el("div", { class: "notice", role: "alert", hidden: true });
    this.drop = el("section", { class: "drop" },
      this.input,
      picture(),
      el("div", { class: "words" },
        el("h1", {}, "Drop PDFs or page images"),
        el("p", {}, "Text, tables, formulas and figures come back in reading order.")),
      el("label", { class: "switch" }, this.combine, "Combine into one document"),
      el("label", { for: "files", class: "button primary" }, icon("upload"), "Choose files"));
    this.heading = el("h2", { hidden: true }, "Documents");
    this.grid = el("ul", { class: "grid" });
    root.replaceChildren(this.drop, this.notice, this.heading, this.grid);
    this.#listenForDrops();
  }

  show() {
    this.#visible = true;
    this.#jobs.watch(this.#onJobs);
    this.#draw();
  }

  hide() {
    this.#visible = false;
  }

  #listenForDrops() {
    for (const type of ["dragenter", "dragover"]) {
      window.addEventListener(type, (e) => {
        e.preventDefault();
        this.drop.classList.toggle("over", this.#visible);
      });
    }
    window.addEventListener("dragleave", (e) => {
      if (!e.relatedTarget) this.drop.classList.remove("over");
    });
    window.addEventListener("drop", (e) => {
      e.preventDefault(); // or the browser would open the file in place of this page
      this.drop.classList.remove("over");
      if (this.#visible) this.#send([...e.dataTransfer.files]);
    });
  }

  async #send(files) {
    if (!files.length) return;
    const good = files
      .filter(accepted)
      .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    const problems = files
      .filter((f) => !accepted(f))
      .map((f) => `${f.name} is not a PDF or an image.`);
    const documents = this.combine.checked && good.length ? [good] : good.map((f) => [f]);
    this.#sending += documents.length;
    this.#tell(problems);
    this.#draw();
    let sent = null;
    for (const parts of documents) {
      try {
        sent = (await api.submit(parts)).job;
      } catch (e) {
        const told = parts.some((f) => e.message.includes(f.name)); // the file at fault
        problems.push(told ? e.message : `${parts[0].name}: ${e.message}`);
      }
      this.#sending -= 1;
      this.#tell(problems);
      this.#draw();
      await this.#jobs.refresh();
    }
    // one document: open it, unless the user has gone elsewhere meanwhile
    if (documents.length === 1 && sent !== null && this.#visible) location.hash = address(sent);
  }

  #tell(problems) {
    this.notice.hidden = !problems.length;
    this.notice.replaceChildren(...problems.map((p) => el("p", {}, icon("alert"), p)));
  }

  #draw() {
    const cards = new Map();
    for (const job of this.#jobs.list) {
      const card = this.#cards.get(key(job)) ?? this.#card(job);
      card.update(job);
      cards.set(key(job), card);
    }
    this.#cards = cards;
    this.#waiting = Array.from({ length: Math.min(this.#sending, 6) }, (_, i) => this.#waiting[i]
      ?? el("li", { class: "card sending" }, el("div", { class: "cover" }), el("p", {}, "Sending…")));
    const nodes = [...this.#waiting, ...[...cards.values()].map((c) => c.node)];
    // only what is not in its place is moved: the rest keeps the focus and its images
    const wanted = new Set(nodes);
    for (const node of [...this.grid.children]) if (!wanted.has(node)) node.remove();
    nodes.forEach((node, i) => {
      if (this.grid.children[i] !== node) this.grid.insertBefore(node, this.grid.children[i] ?? null);
    });
    this.heading.hidden = !nodes.length;
    this.heading.textContent = count(this.#jobs.list.length, "document");
    this.drop.hidden = !this.#jobs.known && !nodes.length; // too early to say it is empty
    this.drop.classList.toggle("alone", !nodes.length);
  }

  #card(job) {
    const image = el("img", {
      src: api.pageImage(job, 0, THUMBNAIL_PX), alt: "", loading: "lazy",
      onerror: () => image.replaceWith(icon("files")), // its files are no longer kept
    });
    const cover = el("div", { class: "cover" }, image);
    const state = el("div", { class: "state" });
    const bar = el("progress", { max: job.pages, value: 0, "aria-label": "Pages read" });
    const node = el("li", { class: "card" },
      el("a", { href: address(job.job), title: job.files.join("\n") },
        cover, el("span", { class: "name" }, title(job)), el("span", { class: "pages" }, pages(job)),
        state));
    let shown = "";
    return {
      node,
      update(now) {
        const text = `${now.state} ${now.pages_done}`;
        if (text === shown) return;
        shown = text;
        state.replaceChildren(chip(now));
        cover.classList.toggle("scanning", active(now));
        bar.value = now.pages_done;
        if (active(now)) cover.append(bar);
        else bar.remove();
      },
    };
  }
}
