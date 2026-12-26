// A page's blocks as elements. What a document says is untrusted: it is only ever inserted as
// text, tables are rebuilt from the few tags a table needs, and KaTeX draws the formulas
// (its commands that load or link to things are off by default).

import { el } from "./dom.js";

const TABLE_TAGS = new Set(["TABLE", "THEAD", "TBODY", "TFOOT", "TR", "TD", "TH"]);
const FIGURE_LINK = /^imgs\/[\w.-]+$/; // as the server names them
// commands the formula model writes and KaTeX does not know
const MACROS = { "\\boldmath": "", "\\unboldmath": "", "\\upmu": "\\mu" };
// $...$ as Pandoc reads it (no space inside the dollars, no digit after them), so that prices
// stay prices; $$...$$ anywhere
const MATH = /\$\$([^$]+)\$\$|\$(?!\s)([^$\n]*[^$\s])\$(?!\d)/g;

export function math(latex, display) {
  const node = el(display ? "div" : "span", { class: "math" });
  try {
    window.katex.render(latex, node, {
      displayMode: display, strict: "ignore", macros: { ...MACROS },
    });
  } catch {
    // not LaTeX KaTeX knows (or misread by the model): as it is
    node.replaceChildren(el("code", {}, latex));
  }
  return node;
}

export function inline(text) {
  const parts = [];
  let at = 0;
  for (const found of text.matchAll(MATH)) {
    parts.push(text.slice(at, found.index), math((found[1] ?? found[2]).trim(), false));
    at = found.index + found[0].length;
  }
  parts.push(text.slice(at));
  return parts.filter((p) => p !== "");
}

function table(html, figureUrl) {
  const copy = (node) => {
    if (node.nodeType === Node.TEXT_NODE) return inline(node.textContent);
    if (node.nodeType !== Node.ELEMENT_NODE) return [];
    if (node.tagName === "IMG") {
      const link = node.getAttribute("src") ?? "";
      return FIGURE_LINK.test(link) ? [el("img", { src: figureUrl(link), alt: "" })] : [];
    }
    const children = [...node.childNodes].flatMap(copy);
    if (!TABLE_TAGS.has(node.tagName)) return children;
    const spans = {};
    for (const span of ["colspan", "rowspan"]) {
      const n = Number(node.getAttribute(span));
      if (Number.isInteger(n) && n > 1 && n <= 1000) spans[span] = n;
    }
    return [el(node.tagName.toLowerCase(), spans, children)];
  };
  // a parsed document is inert: nothing in it runs or loads
  const body = new DOMParser().parseFromString(html, "text/html").body;
  return el("div", { class: "wide" }, [...body.childNodes].flatMap(copy));
}

// The element of a block, by its role (workflow/base.py); null if it has nothing to show.
export function block({ role, content, image }, figureUrl) {
  const text = content.trim();
  if (image) {
    return el("figure", {}, el("img", { src: figureUrl(image), alt: text.slice(0, 300) }));
  }
  if (!text) return null;
  switch (role) {
    case "title":
      return el("h2", {}, inline(text));
    case "heading":
      return el("h3", {}, inline(text));
    case "table":
      return table(text, figureUrl);
    case "formula":
      return math(text, true);
    case "figure": // what was read inside one that could not be cut out
      return null;
    default: // text, lines, caption, formula_number, margin: styled by their role
      return el("p", {}, inline(text));
  }
}
