// One document: its pages next to what was read from them.

import * as api from "./api.js";
import { el, icon } from "./dom.js";
import { active, address, chip, deadline, key, pages, title } from "./jobs.js";
import { block } from "./render.js";

const VIEWS = { text: "Text", markdown: "Markdown", json: "JSON" };
const RESULTS_KEPT = 20;
const THUMBNAIL_PX = 200;

export class Viewer {
  #root;
  #jobs;
  #open = null; // { id, page }, as the address asks
  #older = null; // the job that is open, when the list does not go back that far
  #frame = null; // the parts of the document shown, and what they show
  #results = new Map(); // by key, the last ones asked for
  #asking = new Set(); // keys of the results on their way
  #trouble = null; // why the last question was not answered
  #view = "text";
  #onJobs = () => this.#refresh();

  constructor(root, jobs) {
    this.#root = root;
    this.#jobs = jobs;
    document.addEventListener("keydown", (e) => {
      // with Alt, Ctrl or Meta the arrows are the browser's; in a wide table they scroll it
      if (!this.#open || e.altKey || e.ctrlKey || e.metaKey || scrollsSideways(e.target)) return;
      if (e.key === "ArrowLeft") this.#turn(-1);
      else if (e.key === "ArrowRight") this.#turn(1);
      else if (e.key === "Escape") location.hash = "#/";
    });
  }

  show(id, page) {
    if (this.#open?.id !== id) {
      this.#older = null;
      this.#trouble = null;
      if (!this.#frame) this.#root.replaceChildren(); // what was said of another document
    }
    this.#open = { id, page };
    this.#jobs.watch(this.#onJobs);
    this.#refresh();
  }

  hide() {
    this.#open = null;
  }

  #turn(by) {
    if (this.#frame?.job.job !== this.#open.id) return;
    const page = this.#frame.page + by;
    if (page >= 0 && page < this.#frame.job.pages) {
      location.hash = address(this.#open.id, page);
    }
  }

  // --- what is asked of the server: at every answer about the jobs, never while drawing ------

  #refresh() {
    if (!this.#open || !this.#jobs.known) return;
    if (this.#listed()) this.#older = null;
    else if (!this.#older || active(this.#older)) this.#lookUp(this.#open.id);
    this.#fetchResult();
    this.#draw();
  }

  #listed() {
    return this.#jobs.list.find((j) => j.job === this.#open.id);
  }

  // The job that is open; null while nothing is known of it.
  #job() {
    return this.#listed() ?? this.#older;
  }

  async #lookUp(id) {
    try {
      const job = await api.status(id);
      if (this.#open?.id !== id) return;
      this.#older = job;
      this.#fetchResult();
      this.#draw();
    } catch (e) {
      if (this.#open?.id !== id) return;
      this.#older = null;
      this.#say(...(e.status === 404
        ? ["This document is no longer here", "It was removed, or the server has been started again since."]
        : ["This document could not be loaded", `${e.message} Trying again…`]));
    }
  }

  // The result of the job that is open, once it is done, unless it is here or on its way.
  async #fetchResult() {
    const job = this.#job();
    if (job?.state !== "done" || this.#results.has(key(job)) || this.#asking.has(key(job))) return;
    this.#asking.add(key(job));
    try {
      this.#results.set(key(job), await api.result(job.job));
      if (this.#results.size > RESULTS_KEPT) this.#results.delete(this.#results.keys().next().value);
      this.#trouble = null;
    } catch (e) {
      this.#trouble = e.message;
    }
    this.#asking.delete(key(job));
    this.#draw();
  }

  // --- drawing -------------------------------------------------------------------------------

  #draw() {
    if (!this.#open) return;
    const job = this.#job();
    if (!job) {
      if (this.#frame) this.#root.replaceChildren(); // of another document
      this.#frame = null;
      return;
    }
    if (this.#frame?.key !== key(job)) this.#build(job);
    this.#update(job, Math.min(Math.max(this.#open.page, 0), job.pages - 1));
  }

  // In place of a document.
  #say(what, why) {
    this.#frame = null;
    if (this.#root.querySelector(".gone p")?.textContent === why) return; // keeps the focus
    this.#root.replaceChildren(
      el("div", { class: "gone", role: "status" }, el("h1", {}, what), el("p", {}, why),
        el("a", { href: "#/", class: "button primary" }, "All documents")));
  }

  // The frame of a document: made once, then kept up to date, so that it keeps the focus.
  #build(job) {
    const views = Object.entries(VIEWS).map(([view, name]) => [view, el("button", {
      type: "button",
      onclick: () => {
        this.#view = view;
        this.#draw();
      },
    }, name)]);
    const frame = {
      key: key(job), job, page: 0,
      shown: null, // what the page was last drawn from, to draw it again only on a change
      state: el("span", { class: "status" }),
      views: new Map(views),
      copy: copyButton(() => this.#parsed()?.markdown ?? ""),
      remove: this.#removeButton(job),
      download: el("a", { class: "button primary", href: api.archive(job.job), download: "" },
        icon("download"), "Download"),
      film: job.pages > 1 ? el("ol", { class: "film", "aria-label": "Pages" }) : null,
      sheet: el("div", { class: "sheet" }),
      reading: el("section", { class: "reading", tabindex: "0", "aria-label": "What was read" }),
    };
    for (let i = 0; frame.film && i < job.pages; i++) {
      const image = el("img", {
        src: api.pageImage(job, i, THUMBNAIL_PX), alt: "", loading: "lazy",
        onerror: () => image.remove(),
      });
      frame.film.append(el("li", {},
        el("a", { href: address(job.job, i), "aria-label": `Page ${i + 1}` },
          el("span", { class: "leaf" }, image), String(i + 1))));
    }
    this.#frame = frame;
    this.#root.replaceChildren(
      el("header", {},
        el("a", { href: "#/", class: "button round", "aria-label": "All documents", title: "All documents" }, icon("back")),
        el("div", { class: "what" }, el("h1", { title: job.files.join("\n") }, title(job)), frame.state),
        el("div", { class: "tools" },
          el("div", { class: "segments", role: "group", "aria-label": "Show as" }, [...frame.views.values()]),
          frame.copy, frame.remove, frame.download)),
      el("div", { class: frame.film ? "panes filmed" : "panes" },
        frame.film, el("section", { class: "scan" }, frame.sheet), frame.reading));
  }

  // The page shown as it was read; undefined until it is known.
  #parsed() {
    return this.#results.get(this.#frame.key)?.pages[this.#frame.page];
  }

  #update(job, page) {
    const frame = this.#frame;
    const samePage = frame.shown !== null && frame.page === page;
    Object.assign(frame, { job, page });
    const parsed = this.#parsed();
    const shown = [page, job.state, parsed !== undefined, this.#view].join(" ");
    if (shown !== frame.shown || active(job)) {
      frame.state.replaceChildren(el("span", { class: "muted" }, pages(job)), chip(job));
    }
    if (shown !== frame.shown) {
      frame.shown = shown;
      for (const [view, button] of frame.views) {
        button.setAttribute("aria-pressed", String(view === this.#view));
        button.disabled = !parsed;
      }
      frame.copy.hidden = !parsed;
      frame.remove.hidden = active(job);
      frame.download.hidden = job.state !== "done";
      this.#drawPage(job, page, parsed, samePage);
    }
    const live = frame.reading.querySelector(".live p");
    if (live) live.textContent = this.#progress(job);
  }

  #progress(job) {
    if (job.state === "queued") return "Waiting for the engine";
    if (job.state === "running") return `Reading, ${deadline(job)}`;
    return this.#trouble ? `Its text could not be loaded: ${this.#trouble} Trying again…` : "Loading its text";
  }

  #drawPage(job, page, parsed, samePage) {
    const { sheet, reading, film } = this.#frame;
    for (const [i, item] of [...(film?.children ?? [])].entries()) {
      const link = item.firstElementChild;
      if (i !== page) link.removeAttribute("aria-current");
      else if (!link.hasAttribute("aria-current")) {
        link.setAttribute("aria-current", "page");
        item.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
    }
    if (samePage) {
      sheet.querySelectorAll(".box").forEach((box) => box.remove());
      sheet.querySelector(".lost")?.replaceChildren(lost(job)); // it may have failed since
    } else {
      const image = el("img", {
        src: api.pageImage(job, page), alt: `Page ${page + 1}`,
        onerror: () => {
          const now = this.#frame?.job; // none once the document was left or forgotten
          if (now) image.replaceWith(el("p", { class: "lost" }, lost(now)));
        },
      });
      sheet.replaceChildren(image);
      reading.scrollTop = 0;
      sheet.parentElement.scrollTop = 0;
    }
    sheet.classList.toggle("scanning", active(job));
    if (parsed) this.#fill(job, parsed);
    else if (job.state === "failed") {
      reading.replaceChildren(el("div", { class: "failed" },
        el("h2", {}, "This document could not be read"), el("p", {}, job.reason ?? ""),
        el("p", { class: "muted" }, "Send it again to retry.")));
    } else {
      const lines = [92, 100, 96, 60, 0, 88, 100, 74].map((w) =>
        el("span", { style: { width: `${w}%` } }));
      reading.replaceChildren(
        el("div", { class: "live" }, el("p", { "aria-live": "off" }), el("div", { class: "skeleton" }, lines)));
    }
  }

  #fill(job, parsed) {
    const { sheet, reading } = this.#frame;
    if (this.#view !== "text") {
      const text = this.#view === "json" ? JSON.stringify(parsed, null, 2) : parsed.markdown;
      reading.replaceChildren(el("pre", {}, text));
      return;
    }
    const figureUrl = (link) => api.figure(job, parsed.index, link);
    const article = el("article", {});
    const percent = (part, whole) => `${(100 * part) / whole}%`;
    for (const b of parsed.blocks) {
      const [left, top, right, bottom] = b.box;
      const box = el("div", {
        class: "box", "data-role": b.role, title: b.label.replaceAll("_", " "),
        style: {
          left: percent(left, parsed.width), top: percent(top, parsed.height),
          width: percent(right - left, parsed.width), height: percent(bottom - top, parsed.height),
        },
      });
      sheet.append(box);
      const shown = block(b, figureUrl);
      if (!shown) continue;
      const part = el("section", { class: "part", "data-role": b.role }, shown);
      article.append(part);
      const mark = (on) => () => [box, part].forEach((n) => n.classList.toggle("on", on));
      for (const [one, other] of [[box, part], [part, box]]) {
        one.addEventListener("mouseenter", mark(true));
        one.addEventListener("mouseleave", mark(false));
        one.addEventListener("click", () => {
          if (!String(getSelection())) other.scrollIntoView({ block: "center", behavior: "smooth" });
        });
      }
    }
    if (!article.children.length) {
      article.append(el("p", { class: "muted" }, "Nothing was found on this page."));
    }
    reading.replaceChildren(article);
    // what scrolls sideways can have the focus, and then the arrow keys
    for (const node of article.querySelectorAll(".wide, div.math")) {
      if (node.scrollWidth > node.clientWidth) node.tabIndex = 0;
    }
  }

  #removeButton(job) {
    let armed = null;
    const calm = () => {
      armed = null;
      button.replaceChildren(icon("trash"));
      button.className = "button round";
      button.title = "Remove";
      button.setAttribute("aria-label", "Remove");
    };
    const button = el("button", {
      type: "button",
      onclick: async () => {
        if (armed === null) {
          armed = setTimeout(calm, 4000);
          button.replaceChildren(icon("trash"), "Remove for good?");
          button.className = "button danger";
          button.removeAttribute("aria-label");
          return;
        }
        clearTimeout(armed);
        try {
          await api.forget(job.job);
        } catch (e) {
          if (e.status !== 404) {
            button.replaceChildren(icon("alert"), "Could not remove it");
            armed = setTimeout(calm, 4000);
            return;
          }
        }
        this.#results.delete(key(job));
        this.#jobs.drop(job);
        location.hash = "#/";
      },
    });
    calm();
    return button;
  }
}

// In place of a page image that did not come.
function lost(job) {
  if (job.state === "failed") return "The pages of a document that failed are not kept.";
  if (job.state === "done") return "This page image cannot be shown: it may no longer be kept. Its text still is.";
  return "This page image cannot be shown.";
}

function scrollsSideways(node) {
  for (; node && node !== document.body; node = node.parentElement) {
    if (node.scrollWidth > node.clientWidth && /auto|scroll/.test(getComputedStyle(node).overflowX)) {
      return true;
    }
  }
  return false;
}

function copyButton(text) {
  const say = (name, words) => {
    button.replaceChildren(icon(name));
    button.title = words;
    button.setAttribute("aria-label", words);
  };
  const button = el("button", {
    type: "button", class: "button round",
    onclick: async () => {
      try {
        await navigator.clipboard.writeText(text());
        say("check", "Copied");
      } catch {
        say("alert", "The browser does not allow copying here"); // it does on localhost and https
      }
      setTimeout(() => say("copy", "Copy this page as Markdown"), 1800);
    },
  });
  say("copy", "Copy this page as Markdown");
  return button;
}
