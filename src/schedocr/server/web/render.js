// A page's blocks as elements. What a document says is untrusted: it is only ever inserted as
// text, tables are rebuilt from the few tags a table needs, and KaTeX draws the formulas
// (its commands that load or link to things are off by default).

import { el } from "./dom.js";

const GROUPS = {
  title: ["doc_title", "paragraph_title"],
  table: ["table"],
  formula: ["formula", "formula_number"],
  figure: ["image", "chart", "seal", "figure_title", "table_title", "chart_title"],
  margin: [
    "header", "footer", "number", "footnote", "vision_footnote", "aside_text",
    "header_image", "footer_image",
  ],
};
// not part of the text: the Markdown leaves these out too
const LEFT_OUT = new Set([
  "header", "footer", "number", "footnote", "aside_text", "header_image", "footer_image",
]);
const KEEP_LINES = new Set(["content", "reference", "abstract", "algorithm"]);
const TABLE_TAGS = new Set(["TABLE", "THEAD", "TBODY", "TFOOT", "TR", "TD", "TH"]);
const FIGURE_LINK = /^imgs\/[\w.-]+$/;
// commands the formula model writes and KaTeX does not know
const MACROS = { "\\boldmath": "", "\\unboldmath": "", "\\upmu": "\\mu" };
// $...$ as Pandoc reads it (no space inside the dollars, no digit after them), so that prices
// stay prices; $$...$$ anywhere
const MATH = /\$\$([^$]+)\$\$|\$(?!\s)([^$\n]*[^$\s])\$(?!\d)/g;

export function group(label) {
  return Object.keys(GROUPS).find((g) => GROUPS[g].includes(label)) ?? "text";
}

export const labelName = (label) => label.replaceAll("_", " ");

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

// The element of a block; null if it has nothing to show.
export function block({ label, content, image }, figureUrl) {
  const text = content.trim();
  if (image) {
    return el("figure", {}, el("img", { src: figureUrl(image), alt: text.slice(0, 300) }));
  }
  if (!text || group(label) === "figure" && ["image", "chart", "seal"].includes(label)) return null;
  switch (label) {
    case "doc_title":
      return el("h2", {}, inline(text));
    case "paragraph_title":
      return el("h3", {}, inline(text));
    case "table":
      return table(text, figureUrl);
    case "formula":
      return math(text, true);
    case "formula_number":
      return el("p", { class: "number" }, text);
    default: {
      const cls = [
        LEFT_OUT.has(label) ? "leftout" : "",
        /_title$|vision_footnote/.test(label) ? "caption" : "",
        KEEP_LINES.has(label) ? "lines" : "",
      ];
      return el("p", { class: cls.filter(Boolean).join(" ") || null }, inline(text));
    }
  }
}
