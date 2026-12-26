// The web interface: which view the address asks for, light or dark, and whether the server
// answers.
//   #/                 the documents
//   #/doc/<job>/<page> one of them, at a page (from 1)
//   #/engine           what the engine is doing

import { icon } from "./dom.js";
import { Engine } from "./engine.js";
import { Jobs } from "./jobs.js";
import { Library } from "./library.js";
import { Viewer } from "./viewer.js";

const $ = (id) => document.getElementById(id);
const onAnswer = (ok) => {
  $("offline").hidden = ok;
};

const jobs = new Jobs(onAnswer);
const views = {
  library: new Library($("library"), jobs),
  viewer: new Viewer($("viewer"), jobs),
  engine: new Engine($("engine"), onAnswer),
};

function decoded(part) {
  try {
    return decodeURIComponent(part);
  } catch {
    return part;
  }
}

function route() {
  const [first, job, page] = location.hash.replace(/^#\/?/, "").split("/");
  const view = first === "engine" ? "engine" : first === "doc" && job ? "viewer" : "library";
  for (const [name, other] of Object.entries(views)) {
    $(name).hidden = name !== view;
    if (name !== view) other.hide();
  }
  for (const link of document.querySelectorAll(".rail [data-view]")) {
    const current = (link.dataset.view === "engine") === (view === "engine");
    if (current) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (view === "engine") jobs.watch(null);
  views[view].show(decoded(job ?? ""), (parseInt(page, 10) || 1) - 1);
}

// --- light, dark, or as the system is ---------------------------------------------------------

const THEMES = { auto: "As the system", light: "Light", dark: "Dark" };

function theme(name) {
  const root = document.documentElement;
  if (name === "auto") delete root.dataset.theme;
  else root.dataset.theme = name;
  $("theme").replaceChildren(icon(name), "Theme");
  $("theme").title = `${THEMES[name]} (click to change)`;
  $("theme").onclick = () => {
    const names = Object.keys(THEMES);
    const next = names[(names.indexOf(name) + 1) % names.length];
    try {
      localStorage.setItem("theme", next);
    } catch {
      // not allowed to remember: it holds until the page is closed
    }
    theme(next);
  };
}

let remembered = null;
try {
  remembered = localStorage.getItem("theme");
} catch {
  // not allowed to
}
theme(remembered in THEMES ? remembered : "auto");
for (const node of document.querySelectorAll("[data-icon]")) node.append(icon(node.dataset.icon));
window.addEventListener("hashchange", route);
route();
