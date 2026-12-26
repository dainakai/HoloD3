import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, relative, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import MarkdownIt from "markdown-it";
import GithubSlugger from "github-slugger";
import { katex } from "@mdit/plugin-katex";
import { specimen } from "./specimen.mjs";

process.chdir(dirname(fileURLToPath(import.meta.url)));
const repo = "https://github.com/dainakai/HoloD3";
const docs = resolve("../docs");
const root = resolve("dist");
const report = "benchmarks/particles/";
const read = file => readFileSync(file, "utf8");
const write = (name, data) => {
  mkdirSync(dirname(resolve(root, name)), { recursive: true });
  writeFileSync(resolve(root, name), data);
};
const copy = (from, to) => {
  mkdirSync(dirname(resolve(root, to)), { recursive: true });
  copyFileSync(from, resolve(root, to));
};
const sections = {
  "User guide": {
    index: "Getting started", acquisitions: "Acquisition settings", "optical-scaling": "Other sensors & optics", inference: "Inference & output",
    integration: "Python API", "web-ui": "Web interface",
  },
  "Methods": {
    algorithms: "Algorithms", "model-card": "Model card", center: "Center detector",
    rfdetr: "RF-DETR", refinement: "Focus refinement", "radial-depth": "Radial & phase models",
  },
  "Experiments": {
    "particle-benchmark": "Benchmark study", reproduce: "Reproduce the study",
    training: "Model training", validation: "Validation",
  },
  "Reference": {
    data: "Data access", architecture: "Architecture", "repository-layout": "Repository layout",
    "production-equivalence": "Production equivalence", "release-0.3.0": "Release 0.3.0",
    "release-0.2.1": "Release 0.2.1",
  },
};
const pages = Object.assign({}, ...Object.values(sections));
const source = id => id === "reproduce" ? resolve("../benchmarks/particles/README.md") : resolve(docs, id + ".md");
const path = id => id === "index" ? "" : id + "/";
const routes = new Map(Object.keys(pages).map(id => [source(id), path(id)]));
for (const file of readdirSync(docs)) {
  if (file.endsWith(".md") && !routes.has(resolve(docs, file))) throw Error("Add to navigation: " + file);
}
const md = new MarkdownIt().use(katex, { throwOnError: true });
const esc = md.utils.escapeHtml;
const search = [];
const generated = new Map();
const addPage = (folder, html) => {
  generated.set(folder, html);
  write(folder + "index.html", html);
};

rmSync(root, { recursive: true, force: true });
for (const file of ["site.css", "site.js", "reference-minip.png", "mark.svg"]) copy(file, file);
for (const family of ["source-serif-4", "source-sans-3"]) {
  const base = "node_modules/@fontsource-variable/" + family;
  copy(`${base}/files/${family}-latin-wght-normal.woff2`, `fonts/${family}.woff2`);
  copy(base + "/LICENSE", `fonts/${family}-LICENSE.txt`);
}
copy("node_modules/katex/LICENSE", "fonts/katex-LICENSE.txt");
copy("node_modules/katex/dist/katex.min.css", "katex.min.css");
for (const file of readdirSync("node_modules/katex/dist/fonts")) {
  copy("node_modules/katex/dist/fonts/" + file, "fonts/" + file);
}
const assets = resolve(docs, report);
const archive = "HoloD3-synthetic-v1.zip";
if (createHash("sha256").update(readFileSync(resolve(assets, archive))).digest("hex")
    !== "42e11dbd57669112207f071f178324c6a7b9ef8c61b2a9a5794dd2924f266c8d") throw Error("Synthetic archive changed");
for (const file of ["style.css", "app.js", "measurements.js", "reference.svg", "fine.png", "reference.png",
                    "coarse.png", "metrics.csv", "optics.csv", "oracle.csv", "protocol.json", archive]) {
  copy(resolve(assets, file), report + file);
}
const frame = specimen(read(resolve(assets, "measurements.js")));

// The study publishes an unquoted numeric CSV with fixed case, mode and preset names.
const [columns, ...measurements] = read(resolve(assets, "optics.csv")).trim().split(/\r?\n/).map(line => line.split(","));
const optics = measurements.map(values => Object.fromEntries(columns.map((key, i) =>
  [key, i < 3 ? values[i] : Number(values[i])]))).sort((a,b) => a.gate_px - b.gate_px);
if (optics.length !== 100 || optics.some((row, i) => {
  const original = optics[i - i % 2];
  return row.preset !== (i % 2 ? "phase-overlap-scaled" : "portable-torch")
    || ["case","mode","gate_px"].some(key => row[key] !== original[key])
    || columns.slice(3).some(key => !Number.isFinite(row[key]));
})) throw Error("Invalid optics study pairs");
copy("optics.js", "optics.js");

function header(prefix, active) {
  const link = (id, target, label) =>
    `<a ${active === id ? 'aria-current="page"' : ""} href="${prefix}${target}">${label}</a>`;
  return `<a href="#main" class="skip">Skip to content</a>
<header class="mast"><div class="mast-inner">
  <a class="wordmark" href="${prefix}"><img src="${prefix}mark.svg" width="33" height="33" alt="">HoloD3</a>
  <nav aria-label="Main">${link("docs", "", "Documentation")}${link("bench", report, "Benchmark")}</nav>
  <button class="search-open" type="button" aria-label="Search documentation"><svg width="17" height="17" viewBox="0 0 18 18" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="7.2" cy="7.2" r="5.5"/><path d="m11.4 11.4 5 5"/></svg><span>Search</span><kbd>/</kbd></button>
  <a class="source" href="${repo}">GitHub ↗</a>
</div></header>
<dialog id="search-box" aria-label="Search documentation">
  <form method="dialog"><input aria-label="Search terms" type="search" placeholder="Search the manual" autocomplete="off"><button>Close</button></form>
  <div class="hits"></div>
</dialog>`;
}
function head(prefix, math = false) {
  return `<link rel="icon" href="${prefix}mark.svg">
  <link rel="stylesheet" href="${prefix}site.css">
  ${math ? `<link rel="stylesheet" href="${prefix}katex.min.css">` : ""}
  <script defer data-root="${prefix}" src="${prefix}site.js"></script>`;
}
function sidebar(current, prefix) {
  return Object.entries(sections).map(([group, links]) => `<h2>${group}</h2>${
    Object.entries(links).map(([id, title]) => `<a href="${prefix}${path(id)}" ${
      current === id ? 'aria-current="page"' : ""}>${esc(title)}</a>`).join("")
  }`).join("");
}
// Preserve source links in the Markdown checkout. Map paths outside the manual to GitHub.
function url(target, from, prefix) {
  if (/^(?:[a-z]+:|#)/i.test(target)) return target;
  const [name, anchor] = target.split("#");
  const file = resolve(dirname(from), name);
  const fragment = anchor ? "#" + anchor : "";
  if (routes.has(file)) return prefix + routes.get(file) + fragment;
  if (file.startsWith(assets + sep)) return prefix + relative(docs, file).replace(/index\.html$/, "") + fragment;
  if (!existsSync(file)) throw Error("Missing link " + target + " in " + from);
  return repo + "/blob/main/" + relative(resolve(".."), file) + fragment;
}

for (const [id, label] of Object.entries(pages)) {
  const prefix = id === "index" ? "./" : "../";
  const from = source(id);
  const slugger = new GithubSlugger();
  const headings = [];
  const tokens = md.parse(read(from).replace("<!-- particle-figure -->", "SPECIMENFIGURE"), {});
  let entry;
  for (const [i, token] of tokens.entries()) {
    for (const part of token.children || []) {
      const key = part.type === "image" ? "src" : "href";
      if (part.attrGet(key)) part.attrSet(key, url(part.attrGet(key), from, prefix));
    }
    if (token.type === "heading_open") {
      const title = tokens[i+1].content.replaceAll("`", "");
      const slug = slugger.slug(title);
      token.attrSet("id", slug);
      headings.push({ slug, title, level: token.tag });
      entry = { page: label, title, url: path(id) + "#" + slug, text: "" };
      search.push(entry);
    } else if (entry && token.type === "inline" && token.content !== "SPECIMENFIGURE") {
      entry.text += token.children.map(child => child.content).join("") + " ";
    }
  }
  const body = md.renderer.render(tokens, md.options, {})
    .replaceAll("<table>", '<div class="table-viewport" tabindex="0"><table>')
    .replaceAll("</table>", "</table></div>")
    .replace("<p>SPECIMENFIGURE</p>", frame);
  const title = headings[0].title;
  const toc = headings.filter(h => h.level === "h2").map(h =>
    `<a href="#${h.slug}">${esc(h.title)}</a>`).join("");
  addPage(path(id), `<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>${esc(title)} · HoloD3</title>
${head(prefix, body.includes('class="katex"'))}
</head><body class="manual">
${header(prefix, "docs")}
<div class="layout ${id === "index" ? "first-page" : ""}">
  <nav class="chapters" aria-label="Documentation">
    <button class="menu-toggle" aria-expanded="false" aria-controls="chapter-list">Contents <span>${esc(label)}</span></button>
    <div id="chapter-list">${sidebar(id, prefix)}</div>
  </nav>
  <main id="main">
    <article>${body}</article>
    ${id === "optical-scaling" ? `<script type="application/json" id="optics-results">${JSON.stringify(optics).replaceAll("<","\\u003c")}</script>
    <script defer src="${prefix}optics.js"></script>` : ""}
    <footer><a href="${repo}/blob/main/${relative(resolve(".."), from)}">View source on GitHub</a><a href="#main">Back to top ↑</a></footer>
  </main>
  ${id === "index" || !toc ? "" : `<nav class="toc" aria-label="On this page"><h2>On this page</h2>${toc}</nav>`}
</div></body></html>`);
}

const interactive = read(resolve(assets, "index.html"))
  .replace("</head>", head("../../") + "</head>")
  .replace(/<header>[\s\S]*?<\/header>/, header("../../", "bench"))
  .replaceAll("https://dainakai.github.io/HoloD3/", "../../");
addPage(report, interactive);
search.unshift({page: "Benchmark", title: "Interactive particle benchmark", url: report,
  text: "RIHVR XY gate precision recall detection depth diameter error distribution CDF speed timing"});
write("search.json", JSON.stringify(search));

// Check generated relative links and fragments in the project subdirectory.
for (const [folder, html] of generated) {
  for (const [, ref] of html.matchAll(/\b(?:href|src)="([^"]+)"/g)) {
    if (/^(?:[a-z]+:|\/\/)/i.test(ref)) continue;
    const [path, anchor] = ref.split("#");
    const file = resolve(root, folder, path);
    if (!(file === root || file.startsWith(root + sep)) || !existsSync(file)) throw Error(folder + " -> " + ref);
    const page = generated.get(relative(root, file) + (file === root ? "" : "/"));
    if (anchor && page && !page.includes(`id="${anchor}"`)) throw Error(folder + " broken anchor -> " + ref);
  }
}
console.log(`Built ${generated.size} pages and checked local links.`);
