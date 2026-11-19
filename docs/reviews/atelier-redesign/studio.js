"use strict";
// Synthetic session. No fetch, storage, telemetry or backend adapters.
const concept = document.body.className,
  $ = (s) => document.querySelector(s),
  $$ = (s) => [...document.querySelectorAll(s)],
  esc = (s) =>
    String(s ?? "").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
const conceptInfo = {
  folio: ["01", "Field Folio", "The plate room", "Plates"],
  register: ["02", "Media Register", "Accession register", "Records"],
  bench: ["03", "Blend Bench", "Reference bench", "Sources"],
  reel: ["04", "Screening Room", "Screening room", "Reel"],
};
const [no, brand, home, noun] = conceptInfo[concept];
const titles = [
  "Dune at low sun",
  "The long arcade",
  "Fennel in seed",
  "Tide at dusk",
  "Rose colonnade",
  "Marsh herbarium",
  "The ochre drift",
  "Violet court",
  "Olive study",
];
const tags = [
  "sand",
  "stone",
  "botany",
  "water",
  "stone",
  "botany",
  "sand",
  "stone",
  "botany",
];
let items = titles.map((title, i) => ({
  id: i + 1,
  title,
  tags: [tags[i], i % 2 ? "shadow" : "light"],
  type: [1, 3].includes(i) ? "Video" : "Image",
  url: `assets/plate-${i + 1}.svg`,
  file: `field-${String(i + 1).padStart(3, "0")}.${[1, 3].includes(i) ? "mp4" : "png"}`,
  desc: [
    "A pale disc hangs above three rust-colored ridges.",
    "Light cuts through a row of sea-green arches.",
    "A branching silhouette, lifted from the meadow.",
    "Evening light settles on bands of blue.",
    "Warm stone frames a passage of deep shade.",
    "Seven stems meet above a salt marsh.",
    "Wind draws narrow lines across the sand.",
    "Cool shadows gather under the arcade.",
    "Olive leaves form a dark screen against the sky.",
  ][i],
  flag: i === 7,
  annotation: i === 5 ? "Waiting" : "Complete",
}));
const get = (id) => items.find((x) => x.id === +id),
  vid = (x) => (x.id === 4 ? "assets/tide.mp4" : "assets/arcade.mp4");
const S = {
  page: "Library",
  mode: "Library",
  query: "",
  tag: "",
  media: "All",
  order: "Random",
  sensitive: false,
  sel: 1,
  refs: [],
  steer: "",
  weight: 50,
  applied: null, // Recipe shown by this result route.
  lastApplied: null, // Discard target, independent of Back/Forward.
  anchor: 1,
  coll: null,
  collections: [
    { id: 1, name: "Field notes", ids: [1, 2, 6] },
    { id: 2, name: "Stone studies", ids: [2, 5, 8] },
  ],
  limit: 6,
  state: "ready",
  queue: [],
  feed: 0,
  feedState: "ready",
  settingsTab: "Annotation",
  dup: false,
  keeper: 1,
  flip: false,
  other: false,
  sensitivity: "Normal",
  conflict: false,
  failed: [1, 0, 1, 1],
};
let nextShelfId = 3;
const shelfById = (id) => S.collections.find((c) => c.id === +id);
const B = (a, label, v = "", cl = "", attr = "") =>
    `<button type="button" data-a="${a}" data-v="${esc(v)}" class="${cl}" ${attr}>${label}</button>`,
  options = (opts, val) =>
    opts
      .map((x) => `<option ${x === val ? "selected" : ""}>${esc(x)}</option>`)
      .join(""),
  img = (x, cl = "") =>
    `<img class="${cl}" src="${esc(x.url)}" alt="${esc(x.desc || x.title)}">`,
  code = (x) => `A / ${String(x.id).padStart(3, "0")}`,
  badge = (t) => `<span class="badge">${t}</span>`,
  field = (t, s) => `<label class="field">${t}${s}</label>`,
  pick = (id, t, opts, val) =>
    field(t, `<select id="${id}">${options(opts, val)}</select>`),
  small = (t) => `<span class="micro">${t}</span>`;
let noticeTimer;
function note(msg) {
  $("#notice").textContent = msg;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => ($("#notice").textContent = ""), 3500);
}
// Simulated similarity: hand-assigned print traits, not pixels or embeddings.
const tones = [
  "warm ochre curved",
  "cool green arches",
  "warm green leaves",
  "cool blue curved",
  "warm rose arches",
  "cool green leaves",
  "warm ochre curved",
  "cool violet arches",
  "warm green leaves",
];
function traits(x) {
  return [...x.tags, ...tones[x.id - 1].split(" "), x.type.toLowerCase()];
}
function referencePlate(r) {
  if (r.id) return get(r.id);
  // Uploaded images use a deterministic stand-in based on filename and size.
  const hash = [...r.name].reduce(
    (h, c) => (Math.imul(h, 31) + c.codePointAt(0)) >>> 0,
    r.size || 0,
  );
  return get(1 + (hash % 9));
}
function sampleScore(x, recipe) {
  const terms = new Set(traits(x));
  const sim = (r) => {
    const source = referencePlate(r);
    if (!source) return 0;
    const tags = traits(source);
    return tags.filter((t) => terms.has(t)).length / tags.length;
  };
  const avg = (refs) =>
    refs.reduce((sum, r) => sum + sim(r), 0) / Math.max(1, refs.length);
  const use = recipe.refs.filter((r) => r.role === "Use"),
    avoid = recipe.refs.filter((r) => r.role === "Avoid");
  const words = recipe.steer.toLowerCase().match(/[a-z0-9]+/g) || [];
  const hay = `${x.title} ${x.desc} ${[...terms].join(" ")}`.toLowerCase();
  const text =
    words.filter((w) => hay.includes(w)).length / Math.max(1, words.length);
  const w = !words.length ? 0 : use.length ? recipe.weight / 100 : 1;
  return Math.round(100 * ((1 - w) * avg(use) + w * text - 0.5 * avg(avoid)));
}
function blendMark(x) {
  return S.mode === "Blend results"
    ? ` · ${sampleScore(x, S.applied)} sim pts`
    : "";
}
function results() {
  let a = items.filter((x) => S.sensitive || !x.flag);
  if (S.page === "Collection")
    a = a.filter((x) => shelfById(S.coll)?.ids.includes(x.id));
  else if (S.mode === "Tag") a = a.filter((x) => x.tags.includes(S.tag));
  else if (S.mode === "Text search")
    a = a.filter((x) =>
      [x.title, x.desc, ...x.tags]
        .join(" ")
        .toLowerCase()
        .includes(S.query.toLowerCase()),
    );
  if (
    S.page !== "Collection" &&
    ["Library", "Text search"].includes(S.mode) &&
    S.media !== "All"
  )
    a = a.filter((x) => x.type === S.media);
  if (S.mode === "Blend results") {
    const excluded = new Set(
      S.applied.refs.filter((r) => r.role === "Avoid" && r.id).map((r) => r.id),
    );
    a = a
      .filter((x) => !excluded.has(x.id))
      .sort(
        (x, y) =>
          sampleScore(y, S.applied) - sampleScore(x, S.applied) || x.id - y.id,
      );
  } else if (S.mode === "Similar")
    a.sort((x, y) => Math.abs(x.id - S.anchor) - Math.abs(y.id - S.anchor));
  else if (S.order === "Recently added" && S.mode === "Library") a.reverse();
  else if (S.order === "Date taken" && S.mode === "Library")
    a.sort((x, y) => ((y.id * 5) % 11) - ((x.id * 5) % 11));
  return a;
}
const onShelf = () => ["Library", "Collection"].includes(S.page),
  rank = () => ["Text search", "Similar", "Blend results"].includes(S.mode),
  searchLabel = () =>
    S.mode === "Text search"
      ? `Text search: ${S.query}`
      : S.mode === "Similar"
        ? `Similar to ${get(S.anchor)?.title || "reference"}`
        : S.mode === "Tag"
          ? `Tag: ${S.tag}`
          : S.mode;
function nav() {
  return `<header class="mast"><a class="identity" href="index.html" title="All design concepts"><span class="mark">${{ folio: "◩", register: "▦", bench: "⌘", reel: "◉" }[concept]}</span><span>${brand}<small>ATELIER / ${no}</small></span></a><nav aria-label="Main">${B("page", noun, "Library", onShelf() && S.page === "Library" ? "active" : "")}${B("page", "Collections", "Collections", S.page.includes("Collection") ? "active" : "")}${B("feed", "Random Feed")}${B("tools", "Tools ▾", "", "", `aria-haspopup="dialog"`)}</nav>${B("import", "＋ Import", "", "primary")}</header>`;
}
function search() {
  return `<form id="search" role="search"><label class="sr" for="query">Search library descriptions</label><span aria-hidden="true">⌕</span><input id="query" placeholder="Search descriptions…" value="${esc(S.mode === "Text search" ? S.query : "")}"><button>Search</button></form>`;
}
function toolbar() {
  return `<div class="toolbar">${search()}${B("blend", "Image / Blend" + (S.refs.length ? " · " + S.refs.length : "") + " ↗")}${B("filters", "Filters ▾")}${B("tags", "Tags ▾")}</div>`;
}
function status(count) {
  return `<div class="scope"><span>${small(S.page === "Collection" ? "Saved media" : esc(searchLabel()))} · ${Math.min(count, S.limit)} of ${count} ${rank() ? "top matches (not exhaustive)" : "visible"} · ${["Library", "Text search"].includes(S.mode) && S.page !== "Collection" ? esc(S.media) + " · " : ""}${S.mode === "Library" && S.page !== "Collection" ? esc(S.order) + " · " : ""}NSFW ${S.sensitive ? "shown" : "hidden"}${S.page === "Collection" ? " · " + shelfById(S.coll).ids.length + " saved" : ""}</span>${S.mode !== "Library" ? B("clear", "Clear search ×") : ""}</div>${rank() ? '<p class="ranknote">Match scores express relative rank, not probability.</p>' : ""}${S.mode === "Blend results" && S.applied ? `<p class="slip">Simulated ranking · Applied: ${S.applied.refs.map((r) => esc(r.role + " " + r.name)).join(" · ")}${S.applied.steer ? " · " + esc(S.applied.steer) + " · " + S.applied.weight + "% text" : ""}. ${B("blend", "Edit draft")}</p>` : ""}`;
}
function cap(x) {
  return `${small(code(x) + " / " + x.type + (x.type === "Video" ? " · 0:06" : "") + blendMark(x))}<strong>${esc(x.title)}</strong>`;
}
function card(x) {
  return `<article class="plate"><button class="art" data-a="inspect" data-v="${x.id}">${img(x)}${x.type === "Video" ? badge("▶ 00:06") : ""}</button><div class="caption"><div>${cap(x)}</div>${B("inspect", "↗", x.id, "icon", `aria-label="Inspect ${esc(x.title)}"`)}</div><div class="foot">${B("tag", "#" + esc(x.tags[0]), x.tags[0], "link")}${small(rank() ? (x.id === S.anchor && S.mode === "Similar" ? "Reference" : blendMark(x).slice(3) || "Relative match") : x.flag ? "NSFW" : x.annotation)}</div></article>`;
}
function plates(list) {
  return `<div class="plates">${list.map(card).join("")}</div>`;
}
function register(list) {
  const x = list.find((x) => x.id === S.sel) || list[0];
  return `<div class="register-layout"><div class="sheet"><div class="regrow head"><span>Accession</span><span>Record</span><span>Medium</span></div>${list.map((i) => `<button class="regrow ${i === x ? "chosen" : ""}" data-a="select" data-v="${i.id}"><span>${String(i.id).padStart(3, "0")}</span><span>${img(i)}<b>${esc(i.title)}</b></span><span>${i.type}${blendMark(i)}</span></button>`).join("")}</div><aside class="proof">${small("Proof / " + code(x))}${img(x)}<h2>${esc(x.title)}</h2><p>${esc(x.desc)}</p><div class="actions">${B("inspect", "Open record", x.id, "primary")}${B("similar", "Similar", x.id)}${B("save", "Save", x.id)}</div></aside></div>`;
}
function bench(list) {
  return `<div class="workbench"><aside class="recipe">${small("01 / Mixing desk")}<h2>Search recipe</h2>${[
    "Use",
    "Avoid",
  ]
    .map(
      (k) =>
        `<section><b>${k === "Use" ? "＋ Use" : "− Avoid"}</b><p>${k === "Use" ? "Look for these traits" : "Move away from these traits"}</p><div class="swatches">${
          S.refs
            .filter((r) => r.role === k)
            .map((r) => `<img src="${esc(r.url)}" alt="${esc(r.name)}">`)
            .join("") || "<span>Empty lane</span>"
        }</div></section>`,
    )
    .join(
      "",
    )}${B("blend", "Edit & apply recipe", "", "primary")}</aside><div><div class="sectionline">${small("02 / Source tray")}<span>Choose a reference</span></div><div class="tiles">${list.map((x) => `<article>${B("inspect", img(x) + cap(x), x.id, "tile")}<div class="pair">${B("use", "＋ Use", x.id)}${B("avoid", "− Avoid", x.id)}</div></article>`).join("")}</div></div></div>`;
}
function reel(list) {
  const k = Math.max(
      0,
      list.findIndex((x) => x.id === S.sel),
    ),
    x = list[k];
  return `<div class="screen"><div class="stage">${B("inspect", img(x), x.id, "stage-open", `aria-label="Open ${esc(x.title)}"`)}</div><div class="cue">${small("On screen / " + String(k + 1).padStart(2, "0") + " of " + list.length + blendMark(x))}<h2>${esc(x.title)}</h2><p>${esc(x.desc)}</p>${badge(x.type + (x.type === "Video" ? " · 00:06" : ""))}<div class="actions">${B("inspect", x.type === "Video" ? "Play & inspect" : "Inspect plate", x.id, "primary")}${B("save", "Save", x.id)}</div><div class="transport">${B("select", "← Previous", list[(k + list.length - 1) % list.length].id)}${B("select", "Next →", list[(k + 1) % list.length].id)}</div></div></div><div class="strip">${list.map((y, j) => B("select", img(y) + small(String(j + 1).padStart(2, "0") + " / " + esc(y.title)), y.id, y === x ? "current" : "")).join("")}</div>`;
}
// Bind the failure to one page of one result scope. Never replace its loaded rows.
let appendState = null;
function appendKey() {
  return [activeRoute, S.media, S.order, S.sensitive, S.limit].join("/");
}
function appendControl(total) {
  if (total <= S.limit || S.state !== "ready") return "";
  if (appendState?.key === appendKey() && appendState.failed)
    return `<div class="slip" role="alert">Next page unavailable. Showing the first ${S.limit} results. ${B("retryappend", "Retry next page")}</div>`;
  return B(
    "more",
    "Load more · " + (total - S.limit) + " remaining",
    "",
    "load",
  );
}
function shelf() {
  let a = results(),
    list = a.slice(0, S.limit);
  return `${S.page === "Collection" ? B("page", "← Collections", "Collections", "link") : ""}<div class="eyeline">${small(`Private archive / ${brand}`)}${small("Series 01 — Field studies")}</div><h1>${esc(S.page === "Collection" ? shelfById(S.coll)?.name : S.mode === "Library" ? home : searchLabel())}</h1>${toolbar()}${status(a.length)}${S.state === "loading" ? '<div class="state" role="status">Retrieving plates…<progress></progress></div>' : S.state === "error" ? `<div class="state" role="alert"><h2>Results could not load.</h2><p>Your filters and draft are still here.</p>${B("recover", "Retry results")}</div>` : !list.length ? `<div class="state"><h2>No visible media</h2><p>${S.page === "Collection" ? (shelfById(S.coll)?.ids.length ? "Saved items are hidden. Review global NSFW visibility." : "This collection is empty. Save items from the viewer or Feed.") : "Try another description or reset the type filter."}</p>${B("clear", "Browse all media")}${B("filters", "Review visibility")}</div>` : { folio: plates, register, bench, reel }[concept](list)}${appendControl(a.length)}`;
}
// Keep image recipe snapshots in this document only. History stores an opaque index.
const routes = [];
let activeRoute = -1,
  restore = false;
function recordRoute() {
  if (restore) return;
  const route = {
    page: S.page,
    mode: S.mode,
    query: S.query,
    tag: S.tag,
    anchor: S.anchor,
    coll: S.coll,
    applied: S.mode === "Blend results" ? S.applied : null,
  };
  const old = routes[activeRoute];
  if (old && Object.keys(route).every((k) => route[k] === old[k])) return;
  const first = activeRoute < 0;
  activeRoute = routes.push(route) - 1;
  history[first ? "replaceState" : "pushState"]({ route: activeRoute }, "");
}
addEventListener("popstate", (e) => {
  const r = routes[e.state?.route];
  if (!r) return;
  restore = true;
  activeRoute = e.state.route;
  shutAll();
  Object.assign(S, r);
  if (S.page === "Collection" && !shelfById(S.coll)) S.page = "Collections";
  S.limit = 6;
  S.state = "ready";
  draw();
  restore = false;
  $("#workspace").focus({ preventScroll: true });
});
function draw() {
  recordRoute();
  if (appendState && appendState.key !== appendKey()) appendState = null;
  const work = onShelf()
    ? shelf()
    : S.page === "Collections"
      ? collections()
      : S.page === "Duplicates"
        ? duplicates()
        : S.page === "Settings"
          ? settings()
          : health();
  $("#app").innerHTML =
    nav() +
    `<main id="workspace" tabindex="-1">${work}</main><footer><a href="index.html">← Design desk</a><span>${brand} / In-memory study · <kbd>/</kbd> search</span>${B("states", "Preview states", "", "link")}</footer>`;
}
let dialogs = [];
function panel(title, html, cls = "") {
  const trigger = document.activeElement;
  const d = document.createElement("dialog");
  d.className = cls;
  const n = dialogs.length + 1;
  d.setAttribute("aria-labelledby", "d" + n);
  d.innerHTML = `<div class="dhead"><span>${small(brand + " / workspace")}<h2 id="d${n}">${esc(title)}</h2></span>${B("close", "Close ×")}</div><div class="dbody">${html}</div>`;
  document.body.append(d);
  dialogs.push(d);
  d.addEventListener(
    "close",
    () => {
      dialogs = dialogs.filter((x) => x !== d);
      d.remove();
      if (!dialogs.length && document.activeElement === document.body) {
        const f = trigger?.dataset?.a;
        const dest =
          f &&
          $$("button[data-a]").find(
            (el) =>
              el.dataset.a === f &&
              el.dataset.v === trigger.dataset.v &&
              el.offsetWidth,
          );
        (dest || $("#workspace"))?.focus({ preventScroll: true });
      }
    },
    { once: true },
  );
  d.showModal();
  return d;
}
function shut() {
  const d = dialogs.pop();
  if (d) {
    d.close();
    d.remove();
  }
}
function shutAll() {
  while (dialogs.length) shut();
}
function page(name) {
  shutAll();
  S.page = name;
  S.mode = "Library";
  S.state = "ready";
  S.limit = 6;
  draw();
  scrollTo(0, 0);
  $("#workspace").focus({ preventScroll: true });
}
function searchMode(mode) {
  shutAll();
  S.page = "Library";
  S.state = "ready";
  S.mode = mode;
  S.limit = 6;
  draw();
  scrollTo(0, 0);
  $("#workspace").focus({ preventScroll: true });
}
function filterPanel() {
  const types =
    onShelf() &&
    S.page !== "Collection" &&
    ["Text search", "Library"].includes(S.mode);
  panel(
    "Scope & order",
    `${types ? pick("media", "Media type", ["All", "Image", "Video"], S.media) : "<p>Media type is fixed in this view.</p>"}${types && S.mode === "Library" ? pick("sort", "Order", ["Random", "Recently added", "Date taken"], S.order) : "<p>Library sorting does not apply here.</p>"}<label class="check"><input id="sensitive" type="checkbox" ${S.sensitive ? "checked" : ""}> Show media flagged NSFW</label><p>Applies across Library, saved media, Feed and duplicate review.</p>${B("filtersdone", "Done", "", "primary")}`,
  );
}
function viewer(id, order = results().map((x) => x.id)) {
  const x = get(id);
  if (!x) return;
  const k = order.indexOf(x.id),
    d = panel(
      x.title,
      `<div class="viewlayout"><div class="canvas">${x.type === "Video" ? `<video controls playsinline poster="${x.url}" src="${vid(x)}"></video>` : img(x)}</div><div>${small(code(x) + " · " + x.type)}<p>${esc(x.desc)}</p><details><summary>Description</summary><p>${esc(x.desc)} From the field studies print series, with fine diagonal marks across the surface.</p></details>${x.type === "Video" ? (x.id === 4 ? `<details><summary>Transcript · unavailable</summary><p>No transcript available for this clip.</p>${B("statsFor", "Review transcription health")}</details>` : "<details><summary>Transcript</summary><p>00:01 · Look where the light meets the shadow.</p></details>") : ""}<details><summary>File details</summary><p>${esc(x.file)} · 700 × 460 · ${x.type === "Video" ? "6 s · 5 sampled frames" : "PNG"} · annotation ${esc(x.annotation)}</p></details><div class="actions">${x.tags.map((t) => B("tag", "#" + esc(t), t, "link")).join("")}</div>${rank() ? badge(x.id === S.anchor && S.mode === "Similar" ? "Anchor" : (blendMark(x).slice(3) || "Relative match 82/100") + (x.type === "Video" ? " at 0:02" : "")) : ""}<div class="actions">${B("save", "Save to collection", id, "primary")}${B("similar", "Find similar", id)}${x.type === "Video" ? B("feed", "Related video Feed", id) : ""}</div><div class="pair">${B("use", "＋ Use " + (x.type === "Video" ? "frame" : "in Blend"), id)}${B("avoid", "− Avoid " + (x.type === "Video" ? "frame" : "in Blend"), id)}</div><details><summary>Manage this item</summary><div class="actions">${B("edit", "Edit title & tags", id)}${B("flag", x.flag ? "Unflag NSFW" : "Flag NSFW", id)}${B("annotate", "Re-annotate", id)}${B("delete", "Delete item…", id, "danger")}</div></details></div></div><div class="transport">${B("prevview", "← Previous", order[k - 1] || "", "", k <= 0 ? "disabled" : "")}${small(k < 0 ? "Comparison" : k + 1 + " / " + order.length)}${B("nextview", "Next →", order[k + 1] || "", "", k < 0 || k === order.length - 1 ? "disabled" : "")}</div>`,
      "wide",
    );
  d.dataset.viewer = id;
  d._order = order;
}
function confirmBox(title, detail, fn) {
  const d = panel(
    title,
    `<p>${esc(detail)}</p><div class="actions">${B("close", "Cancel")}${B("confirm", "Confirm", "", "danger")}</div>`,
  );
  d._confirm = fn;
}
function blend() {
  const html = () =>
    `<p>Draft · ${S.refs.length}/8 references. Uploads stay out of the library. Up to 64 MiB total.</p><div class="reflist">${S.refs.map((r, i) => `<div>${img({ url: r.url, desc: r.name })}<span>${esc(r.name)}${r.frame ? " · indexed frame" : ""}</span><select aria-label="Reference ${i + 1} role" data-role="${i}">${options(["Use", "Avoid"], r.role)}</select>${B("unref", "×", i, "icon", `aria-label="Remove reference ${i + 1}"`)}</div>`).join("")}</div><div class="drop" data-drop="refs">${field("Choose, paste or drop reference images", `<input type="file" id="refFiles" accept="image/*" multiple>`)}${B("browseRefs", "Return to source results")}</div><details><summary>Select from current results</summary><div class="refchoices">${results()
      .map((x) =>
        B(
          "addchoice",
          img(x) + esc(x.title) + (x.type === "Video" ? " · frame" : ""),
          x.id,
        ),
      )
      .join(
        "",
      )}</div></details>${field("Steering text", `<input id="steer" value="${esc(S.steer)}" placeholder="e.g. warm evening light">`)}${field("Image / text balance", `<input type="range" id="weight" min="0" max="100" step="5" value="${S.weight}" ${S.steer.trim() ? "" : "disabled"}><output id="weightLabel">${S.steer.trim() ? S.weight : 0}% text</output>`)}${S.lastApplied ? `<p class="slip">Last applied: ${S.lastApplied.refs.length} references · ${esc(S.lastApplied.steer || "images only")}</p>` : ""}<p id="blendHelp">Changes affect results only after Apply.</p><div class="actions">${B("apply", "Apply Blend", "", "primary")}${B("cancelBlend", "Discard draft")}</div>`;
  const d = panel("Blend recipe", html(), "recipe-sheet");
  d.dataset.blend = "";
  function sync() {
    const valid =
      S.refs.length && (S.steer.trim() || S.refs.some((r) => r.role === "Use"));
    d.querySelector("[data-a=apply]").disabled = !valid;
    d.querySelector("#weight").disabled = !S.steer.trim();
    d.querySelector("#blendHelp").textContent = valid
      ? "Changes affect results only after Apply."
      : S.refs.length
        ? "Add a Use reference or steering text."
        : "Choose at least one reference.";
  }
  d._update = () => {
    d.querySelector(".dbody").innerHTML = html();
    sync();
  };
  sync();
}
function addRef(id, role) {
  const x = get(id);
  if (!S.refs.length && role === "Avoid") {
    if (S.mode === "Text search") S.steer = S.query;
    if (S.mode === "Similar" && get(S.anchor) && id !== S.anchor) {
      const a = get(S.anchor);
      S.refs.push({
        id: a.id,
        name: a.title,
        url: a.url,
        role: "Use",
        frame: a.type === "Video",
      });
    }
  }
  const r = S.refs.find((r) => r.id === x.id);
  if (r) r.role = role;
  else if (S.refs.length === 8)
    return note("Eight references already selected. Remove one first.");
  else
    S.refs.push({
      id: x.id,
      role,
      name: x.title,
      url: x.url,
      frame: x.type === "Video",
    });
  shutAll();
  draw();
  note(
    `${role} reference in draft (${S.refs.length}). Pick another here or open Image / Blend.`,
  );
}
function addFiles(files) {
  const f = [...files].filter((f) => f.type.startsWith("image/"));
  if (
    !f.length ||
    S.refs.length + f.length > 8 ||
    [...S.refs, ...f].reduce((n, r) => n + (r.size || 0), 0) > 64 * 1024 ** 2
  )
    return panel(
      "References not added",
      "<p>Choose images only. Limit: 8 references and 64 MiB in total.</p>",
    );
  S.refs.push(
    ...f.map((f) => ({
      name: f.name,
      url: URL.createObjectURL(f),
      role: "Use",
      size: f.size,
    })),
  );
  dialogs.at(-1)?._update?.();
}
function collections() {
  return `${small("Saved media / shelves")}<h1>Collections</h1><div class="bar">${B("newcoll", "＋ New collection", "", "primary")}${B("filters", "Visibility · " + (S.sensitive ? "NSFW shown" : "NSFW hidden"))}</div><div class="albums">${
    S.collections
      .map((c) => {
        const visible = c.ids
          .map(get)
          .filter((x) => x && (S.sensitive || !x.flag));
        return `<article>${B(
          "collection",
          `<span class="covers">${
            visible
              .slice(0, 3)
              .map((x) => img(x))
              .join("") || small(c.ids.length ? "Hidden items" : "Empty shelf")
          }</span><strong>${esc(c.name)}</strong><small>${visible.length} visible / ${c.ids.length} saved</small>`,
          c.id,
          "album",
        )}<div class="actions">${B("rename", "Rename", c.id)}${B("delcoll", "Delete collection…", c.id)}</div></article>`;
      })
      .join("") || "<p>No shelves yet. Create one to save media.</p>"
  }</div>`;
}
function picker(id) {
  const x = get(id);
  panel(
    "Save to collection",
    `<p>${esc(x.title)} · Check to save, uncheck to remove. Original stays in the library.</p>${S.collections.map((c) => `<label class="check"><input type="checkbox" data-membership="${c.id}" data-id="${id}" ${c.ids.includes(x.id) ? "checked" : ""}>${esc(c.name)}</label>`).join("")}${B("newcoll", "Create & save here", id)} ${B("close", "Done", "", "primary")}`,
  );
}
function importPanel() {
  const d = panel("Import queue", "");
  d._update = () => {
    d.querySelector(".dbody").innerHTML =
      `<div class="drop" data-drop="queue"><b>Drop media here</b><p>Images ≤64 MiB · videos ≤2 GiB. Folder paths stay with their rows.</p>${field("Choose files", '<input type="file" id="queueFiles" multiple accept=".jpg,.jpeg,.png,.webp,.avif,.mp4,.mov,.webm,.mkv">')}${field("Choose folder", '<input type="file" id="folderFiles" multiple webkitdirectory>')}</div><p class="micro">${S.queue.length} files / simulated import</p><div class="queue">${S.queue.map((r, i) => `<div><span>${esc(r.path)}</span><b>${esc(r.state)}${r.state === "Failed" ? " · connection interrupted" : ""}</b>${r.state === "Ready" || r.state === "Failed" ? B("unqueue", "Remove", i) : ""}</div>`).join("") || "<p>No files queued.</p>"}</div><div class="actions">${B("runqueue", "Import ready", "", "primary", !queueTimers.size && S.queue.some((r) => r.state === "Ready") ? "" : "disabled")}${S.queue.some((r) => r.state === "Failed") ? B("retryrows", "Retry failed", "", "", queueTimers.size ? "disabled" : "") : ""}${S.queue.some((r) => r.state === "Processing") ? B("stopqueue", "Stop remaining") : ""}${B("samplequeue", "Try sample folder")}</div><p>${S.queue.filter((r) => r.state === "Added").length} added · ${S.queue.filter((r) => r.state === "Duplicate").length} duplicates · ${S.queue.filter((r) => r.state === "Failed").length} failed.</p><p>Close to keep this queue in the tab. Added files are simulation receipts, not new indexed records.</p>`;
  };
  d._update();
}
const queueTimers = new Map();
function updateQueue() {
  for (const d of dialogs) if (d.querySelector(".queue")) d._update();
}
function runRows(from) {
  if (queueTimers.size) return;
  S.queue
    .filter((r) => r.state === from)
    .forEach((r, i) => {
      r.state = "Processing";
      const timer = setTimeout(
        () => {
          queueTimers.delete(r);
          r.state = from === "Failed" ? "Added" : r.sampleOutcome || "Added";
          updateQueue();
        },
        650 + i * 220,
      );
      queueTimers.set(r, { timer, from });
    });
  updateQueue();
}
function stopRows() {
  for (const [r, { timer, from }] of queueTimers) {
    clearTimeout(timer);
    r.state = from;
  }
  queueTimers.clear();
  updateQueue();
}
async function dropImport(data) {
  const entries = [...data.items]
    .map((i) => i.webkitGetAsEntry?.())
    .filter(Boolean);
  if (!entries.some((e) => e.isDirectory)) return queueFiles(data.files);
  const out = [];
  async function walk(e, p = "") {
    if (e.name.startsWith(".")) return;
    if (e.isFile) {
      const f = await new Promise((ok, no) => e.file(ok, no));
      out.push({ file: f, path: p + f.name });
    } else {
      const reader = e.createReader();
      let batch;
      do {
        batch = await new Promise((ok, no) => reader.readEntries(ok, no));
        for (const sub of batch) await walk(sub, p + e.name + "/");
      } while (batch.length);
    }
  }
  try {
    for (const e of entries) await walk(e);
    queueFiles(out);
  } catch {
    note("Folder could not be read. Choose the folder again.");
  }
}
function queueFiles(fs) {
  for (const entry of fs) {
    const f = entry.file || entry,
      path = entry.path || f.webkitRelativePath || f.name,
      key = path + ":" + f.size;
    if (
      path.split("/").some((p) => p.startsWith(".")) ||
      S.queue.some((r) => r.key === key)
    )
      continue;
    const video = /\.(mp4|mov|webm|mkv)$/i.test(path);
    S.queue.push({
      key,
      path,
      state:
        !video && !/\.(jpe?g|avif|png|webp)$/i.test(path)
          ? "Skipped · type"
          : f.size > (video ? 2048 : 64) * 1024 ** 2
            ? "Skipped · too large"
            : "Ready",
    });
  }
  updateQueue();
}
function duplicates() {
  const a = get(1) || items[0];
  if (!a) return "<h1>Duplicates</h1><p>No candidates.</p>";
  return `${small("Library care / compare")}<h1>Duplicate review</h1><div class="bar">${pick("sensitivity", "Sensitivity", ["Identical visual hash", "Strict", "Normal", "Loose"], S.sensitivity)}${B("filters", "Visibility ▾")}</div><p>dHash compares shapes, not bytes or color. Groups can chain through other matches. Import policy is separate.</p>${
    S.dup || S.sensitivity === "Identical visual hash"
      ? '<div class="state"><h2>No matches at this sensitivity</h2></div>'
      : `<section class="block"><div class="sectionline">${small("Group 01 · 3 entries · 9 scanned · 0 unhashed")}</div><div class="actions">${[1, 2, 3].map((n, i) => `<label class="check"><input type="radio" name="keeper" value="${n}" ${S.keeper === n ? "checked" : ""}> Keep ${["master", "export", "crop"][i]}${n === 1 ? " · most pixels" : ""}</label>`).join("")}</div>${field(
          "Compare keeper with",
          `<select id="compare">${[1, 2, 3]
            .filter((n) => n !== S.keeper)
            .map(
              (n) =>
                `<option value="${n}" ${n === S.compare ? "selected" : ""}>${["master", "export", "crop"][n - 1]}</option>`,
            )
            .join("")}</select>`,
        )}<div class="actions">${B("flip", S.flip ? "Two-up instead" : "Flip comparison")}${S.flip ? B("flipother", S.other ? "Show keeper" : "Show comparison") : ""}</div><div class="comparison">${(S.flip ? [S.other ? S.compare || [1, 2, 3].find((n) => n !== S.keeper) : S.keeper] : [S.keeper, S.compare || [1, 2, 3].find((n) => n !== S.keeper)]).map((n) => `<figure>${B("dupzoom", `<img src="${a.url}" class="variant${n}" alt="Open full print, variant ${n}">`, n, "art")}<figcaption>${["Master · 2400 × 1600 · 4 MB", "Export · 1200 × 800 · 1 MB", "Crop · 1000 × 650 · 0.8 MB"][n - 1]}</figcaption></figure>`).join("")}</div><label class="check"><input id="conflict" type="checkbox" ${S.conflict ? "checked" : ""}> Preview metadata conflict</label>${S.conflict ? '<p role="status">Titles disagree. Resolve the metadata before consolidation.</p>' : ""}<div class="sectionline"><b>Keeping ${["master", "export", "crop"][S.keeper - 1]} · 2 other entries</b>${B("reviewdup", "Review consolidation", "", "primary")}</div></section>`
  }`;
}
const defaults = {
  backend: "Native",
  variant: "e4b · lower memory",
  url: "",
  key: "",
  clear: false,
  model: "",
  timeout: 60,
  parallel: 1,
  trans: "parakeet-onnx",
  video: "Frame descriptions",
  frames: 5,
  tokens: [512, 256, 384, 192, 768, 384],
};
let saved = structuredClone(defaults),
  draft = structuredClone(saved),
  modelList = false,
  probe = "",
  locked = false;
const dirty = () => JSON.stringify(draft) !== JSON.stringify(saved);
function input(key, t, type = "text", bounds = "") {
  return field(
    t,
    `<input id="cfg-${key}" data-cfg="${key}" type="${type}" value="${esc(draft[key])}" ${bounds}>`,
  );
}
function cfgSelect(key, t, opts, disabled = "") {
  return field(
    t,
    `<select data-cfg="${key}" ${disabled}>${options(opts, key === "video" && draft.backend === "Native" ? "Frame descriptions" : draft[key])}</select>`,
  );
}
function speechSettings() {
  const m = catalog.find((m) => m[0] === draft.trans);
  return (
    field(
      "Transcription model",
      `<select data-cfg="trans">${[...new Set(catalog.map((m) => m[1]))]
        .map(
          (f) =>
            `<optgroup label="${esc(f)}">${catalog
              .filter((m) => m[1] === f)
              .map(
                (r) =>
                  `<option value="${esc(r[0])}" ${r === m ? "selected" : ""}>${esc(r[0])}${r[2] ? " · Q8 · " + r[2] + " MB" : ""}</option>`,
              )
              .join("")}</optgroup>`,
        )
        .join("")}</select>`,
    ) +
    `<details><summary>Languages & runtime</summary><p>${esc(m[3])}</p><p>${m[0] === "parakeet-onnx" ? "Requires the worker ONNX bundle and runtime." : "transcribe.cpp downloads the selected weights on first job."}</p></details><p>${m[1] === "canary" ? "Canary defaults to English. " : ""}${m[4] !== "chunked-unbounded" && m[2] ? "Long clips can fail or produce incomplete text. " : ""}Changes apply to subsequent jobs, not existing transcripts.</p>`
  );
}
function settings() {
  if (S.settingsError)
    return `${small("Library care")}<h1>Settings unavailable</h1><p role="alert">Could not read the worker configuration. The draft is still in this tab.</p>${B("retryconfig", "Retry settings")}`;
  let tab = S.settingsTab;
  return `${small("Library care / configuration")}<h1>Settings</h1><div class="slip">Saved configuration · ${esc(saved.backend)} / ${esc(saved.backend === "Native" ? saved.variant : saved.model)}. Active worker: not confirmed by this prototype. Saving does not change an in-flight request.</div><div class="tabs">${["Annotation", "Transcription", "Video samples", "Token limits", "Maintenance"].map((t) => B("settab", t, t, t === tab ? "active" : "")).join("")}</div><form id="config"><section class="block"><h2>${tab}</h2>${tab === "Annotation" ? cfgSelect("backend", "Description backend", ["Native", "External API"]) + (draft.backend === "Native" ? cfgSelect("variant", "Bundled Gemma variant", ["e4b · lower memory", "26b · high memory"], locked ? "disabled" : "") + `<label class="check"><input id="lock" type="checkbox" ${locked ? "checked" : ""}> Preview model paths pinned by startup flags</label>` : input("url", "Base URL", "url", 'required placeholder="https://model.example/v1"') + input("key", "API key · blank keeps saved key", "password", 'autocomplete="off"') + `<label class="check"><input data-cfg="clear" type="checkbox" ${draft.clear ? "checked" : ""}> Clear stored key on save</label>` + input("model", "Model", "text", 'list="models" required') + `<datalist id="models">${modelList ? '<option value="studio-vision">' : ""}</datalist><div class="actions">${B("models", "Fetch models")}${B("probe", "Test connection")}</div><p role="status">${esc(probe)}</p>` + input("timeout", "Timeout (seconds)", "number", 'required min="1" max="3600"') + input("parallel", "Parallel annotations", "number", 'required min="1" max="64"')) : tab === "Transcription" ? speechSettings() : tab === "Video samples" ? cfgSelect("video", "External API input", ["Frame descriptions", "All sampled frames in one request"], draft.backend === "Native" ? "disabled" : "") + `<p>${draft.backend === "Native" ? "Native always uses frame descriptions." : "Direct mode needs a multi-image model and uses the video summary budget."}</p>` + input("frames", "Frames per new video", "number", 'required min="1" max="32"') + "<p>1–32 evenly spaced samples. Existing videos retain stored frames, even on re-annotation.</p>" : tab === "Token limits" ? `<p>Output tokens per request, not context size. 64–32768. Changes apply after worker refresh.</p>${["Image description", "Video frame", "Video summary"].map((t, i) => `<fieldset><legend>${t}</legend><div class="pair">${["First attempt", "Compact retry"].map((l, j) => field(l, `<input data-token="${i * 2 + j}" type="number" min="64" max="32768" required value="${esc(draft.tokens[i * 2 + j])}">`)).join("")}</div></fieldset>`).join("")}` : `<p>Queue fresh descriptions for every image and video using the saved backend. On a paid remote service, each request may cost money.</p>${B("alljobs", "Re-annotate all…", "", "danger")}`}</section><div class="savebar"><strong id="dirty">${dirty() ? "Unapplied draft" : "Saved"}</strong><button class="primary" id="saveconfig" ${dirty() ? "" : "disabled"}>Save changes</button>${B("discard", "Discard changes", "", "", dirty() ? "" : "disabled")}</div></form>`;
}
const kinds = [
  "Image embeddings",
  "Image descriptions",
  "Video descriptions",
  "Video transcription",
];
function health() {
  return `${small("Library care / Statistics")}<h1>Library health</h1><div class="bar">${B("refresh", "Refresh snapshot")}${pick("capability", "Worker configuration sample", ["Configured", "Unknown", "Disabled", "Not configured"], S.capability || "Configured")}${badge(S.stale ? "Stale snapshot" : "Snapshot · this tab")}</div>${S.stale ? '<p role="alert">Refresh failed. Counts below are from the last snapshot.</p>' : ""}<p>7 standalone images · 2 videos · 10 sampled frames. ${S.capability === "Unknown" ? "The API cannot confirm the separate worker. Check its logs." : ["Disabled", "Not configured"].includes(S.capability) ? "Historical counts only. Check startup configuration. Recovery is unavailable." : "Local configuration is not a worker heartbeat."}</p><div class="health">${kinds
    .map((t, i) => {
      const total = [17, 7, 2, 2][i],
        f = S.failed[i];
      return `<article class="block" id="step${i}">${small("Step 0" + (i + 1) + " / " + esc(S.capability || "Configured"))}<h2>${t}</h2><progress max="${total}" value="${total - 1}"></progress><p>${total - 1}/${total} complete · ${f} failed · ${1 - f} waiting · 0 processing</p>${i === 3 ? "<p>1 completed transcript returned no text. The cause is unknown.</p>" : ""}<details><summary>Scheduler details</summary><p>${1 - f} pending · ${1 - f} runnable · 0 leased · ${total} tracked · oldest ready 8 s · 0 missing. Counts overlap. Missing jobs are not created by retry.</p></details><div class="actions">${f && !["Disabled", "Not configured"].includes(S.capability) ? B("retryjob", "Retry failed " + t.toLowerCase(), i) : ""}${i ? B("settingsFor", "Open settings", i === 3 ? "Transcription" : "Annotation") : ""}</div></article>`;
    })
    .join(
      "",
    )}</div><section class="block"><h2>Recent failures</h2>${S.failed.some(Boolean) ? S.failed.map((f, i) => (f ? `<details><summary>${kinds[i]} · field sample</summary><p>Attempt 3 · worker runtime unavailable. Check logs before retrying. <a href="#step${i}">Review recovery</a></p></details>` : "")).join("") : "<p>No recent failures.</p>"}<p>Frequent tags · stone 3 · botany 3 · sand 2</p><details><summary>Build details</summary><p>Atelier / synthetic review build · b643e44 reference</p></details></section>`;
}
const feedList = () =>
  items.filter((x) => x.type === "Video" && (S.sensitive || !x.flag));
function feed(id) {
  const l = feedList();
  if (!l.length)
    return panel(
      "Feed",
      "<p>No visible videos. Review visibility or import a clip.</p>",
    );
  const start = id
    ? Math.max(
        0,
        l.findIndex((x) => x.id === +id),
      )
    : Math.floor(Math.random() * l.length);
  S.feedOrder = [...l.slice(start), ...l.slice(0, start)];
  S.feed = 0;
  S.feedState = "ready";
  S.feedOrigin = id ? "Related to " + l[start].title : "Random start";
  showFeed();
}
function showFeed() {
  const l = S.feedOrder,
    x = l[S.feed];
  const d = panel(
    "Similar-video Feed",
    `<div class="feedstage"><video src="${vid(x)}" poster="${x.url}" controls playsinline muted autoplay></video></div><div class="sectionline"><div>${small(`${S.feed + 1} / ${l.length} · ${esc(S.feedOrigin)}`)}<h3>${esc(x.title)}</h3></div>${B("save", "Save", x.id)}</div><div class="actions">${B("feedprev", "↑ Previous", "", "", S.feed ? "" : "disabled")}${B("feednext", "↓ Next")}${B("feedfail", "Playback error sample")}${B("feedqueuefail", "Queue error sample")}</div><div data-feed-status role="status"></div><p>Space: play/pause · ← → seek 5 s · ↑ ↓ switch · Esc returns to your place.</p>`,
    "wide",
  );
  d.dataset.feed = "";
  let y = 0;
  const stage = d.querySelector(".feedstage");
  stage.ontouchstart = (e) => {
    y = e.touches[0].clientY;
  };
  stage.ontouchend = (e) => {
    const dy = e.changedTouches[0].clientY - y;
    if (Math.abs(dy) > 65) moveFeed(dy < 0 ? 1 : -1);
  };
  d.querySelector("video").addEventListener("ended", () => {
    if (!d.open || dialogs.at(-1) !== d) return;
    if (S.feed === l.length - 1) feedEnd();
    else moveFeed(1);
  });
}
function feedStatus(state, html) {
  const d = dialogs.at(-1);
  if (!d?.hasAttribute("data-feed")) return;
  S.feedState = state;
  d.querySelector("[data-feed-status]").innerHTML = html;
  d.querySelector("[data-a=feednext]").disabled =
    state === "queue-error" ||
    state === "end" ||
    (state === "clip-error" && S.feed === S.feedOrder.length - 1);
  for (const a of ["feedfail", "feedqueuefail"])
    d.querySelector(`[data-a=${a}]`).disabled =
      state === "queue-error" || state === "clip-error";
}
function feedEnd() {
  if (S.feedState === "ready")
    feedStatus(
      "end",
      "Last clip. No more related videos in this sample. Replay or go back.",
    );
}
function moveFeed(by) {
  if (by > 0 && ["queue-error", "end"].includes(S.feedState)) return;
  if (S.feed + by >= S.feedOrder.length) {
    if (S.feedState === "clip-error") return;
    return feedEnd();
  }
  if (S.feed + by < 0) return;
  shut();
  S.feed += by;
  S.feedState = "ready";
  showFeed();
}
function cfgValid() {
  return (
    (!["External API"].includes(draft.backend) ||
      (/^https?:\/\/.+/.test(draft.url) &&
        draft.model.trim() &&
        draft.timeout >= 1 &&
        draft.timeout <= 3600 &&
        draft.parallel >= 1 &&
        draft.parallel <= 64)) &&
    draft.frames >= 1 &&
    draft.frames <= 32 &&
    Number.isInteger(+draft.frames) &&
    draft.tokens.every((t) => t >= 64 && t <= 32768 && Number.isInteger(+t))
  );
}
function changeCfg(el) {
  if (el.dataset.cfg) {
    draft[el.dataset.cfg] = el.type === "checkbox" ? el.checked : el.value;
    if (el.dataset.cfg === "url") {
      probe = "";
      modelList = false;
    }
  } else draft.tokens[+el.dataset.token] = el.value;
  if (["backend", "trans"].includes(el.dataset.cfg)) {
    draw();
    return;
  }
  $("#dirty").textContent = dirty() ? "Unapplied draft" : "Saved";
  $("#saveconfig").disabled = !dirty();
  $("[data-a=discard]").disabled = !dirty();
}
document.addEventListener("input", (e) => {
  const t = e.target;
  if (t.matches("[data-cfg],[data-token]")) changeCfg(t);
  if (t.id === "steer" || t.id === "weight") {
    S[t.id] = t.value;
    $("#weightLabel").textContent = (S.steer.trim() ? S.weight : 0) + "% text";
    $("#weight").disabled = !S.steer.trim();
    const valid =
      S.refs.length && (S.steer.trim() || S.refs.some((r) => r.role === "Use"));
    $("[data-a=apply]").disabled = !valid;
    $("#blendHelp").textContent = valid
      ? "Changes affect results only after Apply."
      : "Add a Use reference or steering text.";
  }
});
document.addEventListener("change", (e) => {
  const t = e.target;
  if (t.matches("[data-role]")) {
    S.refs[+t.dataset.role].role = t.value;
    dialogs.at(-1)._update();
  }
  if (t.id === "refFiles") addFiles(t.files);
  if (["queueFiles", "folderFiles"].includes(t.id)) queueFiles(t.files);
  if (t.matches("[data-membership]")) {
    const id = +t.dataset.id,
      c = shelfById(t.dataset.membership);
    c.ids = t.checked
      ? [...new Set([...c.ids, id])]
      : c.ids.filter((i) => i !== id);
    draw();
  }
  if (t.name === "keeper") {
    S.keeper = +t.value;
    S.compare = 0;
    S.other = false;
    draw();
  }
  if (t.id === "compare") {
    S.compare = +t.value;
    S.other = false;
    draw();
  }
  if (t.id === "sensitivity") {
    S.sensitivity = t.value;
    draw();
  }
  if (t.id === "lock") {
    locked = t.checked;
    draw();
  }
  if (t.id === "capability") {
    S.capability = t.value;
    draw();
  }
  if (t.id === "conflict") {
    S.conflict = t.checked;
    draw();
  }
});
document.addEventListener("submit", (e) => {
  e.preventDefault();
  const f = e.target;
  if (f.id === "search") {
    const q = $("#query").value.trim();
    S.query = q;
    searchMode(q ? "Text search" : "Library");
  }
  if (f.id === "config") {
    if (!cfgValid())
      return note(
        "Review backend, sample count and token limits before saving.",
      );
    saved = structuredClone(draft);
    saved.key = draft.key = "";
    saved.clear = draft.clear = false;
    draw();
    note("Configuration saved in this tab. Worker refresh not confirmed.");
  }
  if (f.id === "editItem") {
    const x = get(f.dataset.id);
    x.title = f.elements.title.value.trim() || x.title;
    x.tags = f.elements.tags.value
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    shutAll();
    draw();
    viewer(x.id);
    note("Metadata saved");
  }
  if (f.id === "collName") {
    const n = f.elements.label.value.trim();
    if (!n) return;
    const i = f.dataset.index,
      id = +f.dataset.id;
    if (i === "new")
      S.collections.push({ id: nextShelfId++, name: n, ids: id ? [id] : [] });
    else shelfById(i).name = n;
    shutAll();
    draw();
    if (id) picker(id);
    note("Collection saved");
  }
});
document.addEventListener("click", (e) => {
  const b = e.target.closest("button[data-a]");
  if (!b) return;
  const a = b.dataset.a,
    v = b.dataset.v,
    id = +v,
    d = dialogs.at(-1);
  switch (a) {
    case "page":
      page(v);
      break;
    case "close":
      shut();
      break;
    case "tools":
      panel(
        "Library tools",
        `<div class="toolmenu">${[
          ["Duplicates", "Compare similar images"],
          ["Settings", "Configure descriptions & transcripts"],
          ["Statistics", "Check queues & recover failed jobs"],
        ]
          .map(([n, s]) =>
            B("page", `<strong>${n}</strong><small>${s}</small>`, n),
          )
          .join("")}</div>`,
      );
      break;
    case "filters":
      filterPanel();
      break;
    case "filtersdone":
      if ($("#sort")?.value === "Random" && S.order !== "Random")
        items.sort(() => Math.random() - 0.5);
      if ($("#media")) S.media = $("#media").value;
      if ($("#sort")) S.order = $("#sort").value;
      S.sensitive = $("#sensitive").checked;
      shut();
      draw();
      break;
    case "tags":
      panel(
        "Browse by tag",
        `<p>Starts a new library search. Does not narrow the current results.</p><div class="actions">${[...new Set(items.flatMap((x) => x.tags))].map((t) => B("tag", "#" + esc(t), t)).join("")}</div>`,
      );
      break;
    case "tag":
      S.tag = v;
      searchMode("Tag");
      break;
    case "clear":
      S.query = "";
      S.media = "All";
      page("Library");
      break;
    case "appendfail":
      appendState = { key: appendKey(), failed: false };
      shut();
      draw();
      note("Sample armed. Load more to try the next page.");
      break;
    case "more":
      if (appendState?.key === appendKey() && !appendState.failed) {
        appendState.failed = true;
        draw();
        break;
      }
    // fall through to the normal page append
    case "retryappend":
      appendState = null;
      S.limit += 6;
      draw();
      break;
    case "select":
      S.sel = id;
      draw();
      if (concept === "register" && innerWidth <= 700) viewer(id);
      break;
    case "inspect":
      viewer(id);
      break;
    case "prevview":
    case "nextview": {
      const order = d._order;
      shut();
      viewer(id, order);
      break;
    }
    case "similar":
      S.anchor = id;
      searchMode("Similar");
      break;
    case "edit": {
      const x = get(id);
      panel(
        "Edit metadata",
        `<form id="editItem" data-id="${id}">${field("Title", `<input name="title" value="${esc(x.title)}" required>`)}${field("Tags · comma separated", `<input name="tags" value="${esc(x.tags.join(", "))}">`)}<button class="primary">Save metadata</button> ${B("close", "Cancel")}</form>`,
      );
      break;
    }
    case "flag": {
      const x = get(id);
      x.flag = !x.flag;
      shutAll();
      draw();
      note(
        x.flag
          ? "Flagged NSFW. Hidden when visibility is off."
          : "NSFW flag removed",
      );
      break;
    }
    case "annotate":
      get(id).annotation = "Waiting";
      shutAll();
      draw();
      note("Description job queued. Current text retained.");
      break;
    case "delete": {
      const x = get(id);
      confirmBox(
        "Delete " + x.title + "?",
        `Removes ${x.file} from the library and all saved collections. Stored files remain on disk. Library removal cannot be undone.`,
        () => {
          items = items.filter((i) => i !== x);
          S.collections.forEach((c) => (c.ids = c.ids.filter((i) => i !== id)));
          shutAll();
          draw();
          note("Item deleted in this tab");
        },
      );
      break;
    }
    case "confirm": {
      const cb = d._confirm;
      shut();
      cb();
      break;
    }
    case "addchoice": {
      const x = get(id);
      if (S.refs.some((r) => r.id === id) || S.refs.length >= 8) {
        panel(
          "Reference not added",
          "<p>Already selected or eight references are in use. Change the role or remove a reference.</p>",
        );
        break;
      }
      S.refs.push({
        id,
        name: x.title,
        role: "Use",
        url: x.url,
        frame: x.type === "Video",
      });
      d._update();
      break;
    }
    case "blend":
      blend();
      break;
    case "use":
    case "avoid":
      addRef(id, a === "use" ? "Use" : "Avoid");
      break;
    case "unref":
      S.refs.splice(id, 1);
      d._update();
      break;
    case "browseRefs":
      shut();
      draw();
      note("Draft retained. Choose a source and select Use or Avoid.");
      break;
    case "apply":
      S.lastApplied = S.applied = {
        refs: S.refs.map((r) => ({ ...r })),
        steer: S.steer,
        weight: S.weight,
      };
      searchMode("Blend results");
      break;
    case "cancelBlend":
      S.refs = S.lastApplied?.refs.map((r) => ({ ...r })) || [];
      S.steer = S.lastApplied?.steer || "";
      S.weight = S.lastApplied?.weight ?? 50;
      shut();
      draw();
      break;
    case "save":
      picker(id);
      break;
    case "newcoll":
    case "rename":
      panel(
        a === "rename" ? "Rename collection" : "New collection",
        `<form id="collName" data-index="${a === "rename" ? id : "new"}" data-id="${a === "newcoll" ? id : 0}">${field("Collection name", `<input name="label" required maxlength="80" value="${a === "rename" ? esc(shelfById(id).name) : ""}">`)}<button class="primary">Save collection</button></form>`,
      );
      break;
    case "delcoll":
      confirmBox(
        "Delete " + shelfById(id).name + "?",
        "Removes the collection and memberships only. Original files stay in the library.",
        () => {
          S.collections = S.collections.filter((c) => c.id !== id);
          draw();
        },
      );
      break;
    case "collection":
      S.coll = id;
      page("Collection");
      break;
    case "import":
      importPanel();
      break;
    case "samplequeue":
      for (const [path, outcome] of [
        ["Field/arcade.mp4", "Added"],
        ["Field/A/print.png", "Duplicate"],
        ["Field/B/print.png", "Failed"],
        ["Field/notes.txt", "Skipped · type"],
      ]) {
        const key = "sample:" + path;
        if (!S.queue.some((r) => r.key === key))
          S.queue.push({
            key,
            path,
            sampleOutcome: outcome,
            state: outcome.startsWith("Skipped") ? outcome : "Ready",
          });
      }
      d._update();
      break;
    case "retryrows":
      runRows("Failed");
      break;
    case "unqueue":
      S.queue.splice(id, 1);
      d._update();
      break;
    case "runqueue":
      runRows("Ready");
      break;
    case "stopqueue":
      stopRows();
      break;
    case "feed":
      feed(id);
      break;
    case "feedprev":
      moveFeed(-1);
      break;
    case "feednext":
      moveFeed(1);
      break;
    case "leavefeed":
      shutAll();
      break;
    case "feedqueuefail":
      feedStatus(
        "queue-error",
        `Could not load the next clip. The current clip is still available. ${B("retryfeedqueue", "Retry next page")}`,
      );
      break;
    case "retryfeedqueue":
      feedStatus("ready", "");
      moveFeed(1);
      break;
    case "feedfail": {
      const video = d.querySelector("video");
      video.pause();
      video.removeAttribute("src");
      video.load();
      feedStatus(
        "clip-error",
        `Playback interrupted. ${B("feedretry", "Retry playback")}`,
      );
      break;
    }
    case "feedretry": {
      const video = d.querySelector("video");
      video.src = vid(S.feedOrder[S.feed]);
      video.load();
      feedStatus("ready", "Retrying this clip…");
      video
        .play()
        .then(() => {
          if (d === dialogs.at(-1) && S.feedState === "ready")
            feedStatus("ready", "Playback resumed.");
        })
        .catch(() => {
          if (d === dialogs.at(-1) && S.feedState === "ready")
            feedStatus(
              "clip-error",
              `Could not restart this clip. ${B("feedretry", "Retry playback")}`,
            );
        });
      break;
    }
    case "dupzoom":
      panel(
        "Variant " + id,
        `<img class="variant${id}" src="assets/plate-1.svg" alt="Full dune print"><p>Full uncropped image · ${["master", "export", "crop"][id - 1]}</p>`,
        "wide",
      );
      break;
    case "flip":
      S.flip = !S.flip;
      S.other = false;
      draw();
      break;
    case "flipother":
      S.other = !S.other;
      draw();
      break;
    case "reviewdup":
      if (S.conflict) {
        panel(
          "Resolve metadata conflict",
          `<p>Nothing changed. The export has a different title. Edit metadata, then review again.</p>${B("resolve", "Keep master title on export")}`,
        );
        break;
      }
      confirmBox(
        "Keep " + ["master", "export", "crop"][S.keeper - 1] + "?",
        "Remove two library entries. Preserve membership in two collections on the keeper. Stored files and thumbnails stay on disk. No space is freed. Compatible manual metadata merges; generated text stays with the keeper. No undo.",
        () => {
          S.dup = true;
          draw();
          note("Two duplicate entries consolidated");
        },
      );
      break;
    case "resolve":
      S.conflict = false;
      shut();
      draw();
      break;
    case "settab":
      S.settingsTab = v;
      draw();
      break;
    case "models":
      modelList = true;
      probe = "One sample model available: studio-vision.";
      draw();
      break;
    case "probe":
      probe =
        draft.url && draft.model
          ? "Simulated connection OK. Multi-image support not tested."
          : "Enter a base URL and model first.";
      draw();
      break;
    case "discard":
      draft = structuredClone(saved);
      draw();
      break;
    case "alljobs":
      confirmBox(
        "Queue all descriptions?",
        "Saved settings apply. Existing text stays until replaced. Paid external APIs may bill per item.",
        () => note("Descriptions queued. Active jobs not interrupted."),
      );
      break;
    case "statsFor":
      page("Statistics");
      $("#step3").scrollIntoView();
      break;
    case "cfgerror":
      S.settingsError = true;
      page("Settings");
      break;
    case "retryconfig":
      S.settingsError = false;
      draw();
      break;
    case "settingsFor":
      S.settingsTab = v;
      page("Settings");
      break;
    case "retryjob":
      S.failed[id] = 0;
      draw();
      note("Failed job returned to Waiting; no missing jobs created.");
      break;
    case "refresh":
      S.stale = false;
      draw();
      note("Health snapshot refreshed");
      break;
    case "states":
      panel(
        "State samples",
        `<p>Local fixtures, not live errors.</p><div class="toolmenu">${B("appendfail", "Fail next Load more (current scope)", "", "", onShelf() && S.state === "ready" && results().length > S.limit ? "" : "disabled")}${B("loadstate", "Slow library response")}${B("errstate", "Library request failed")}${B("emptystate", "No matching descriptions")}${B("stale", "Health refresh failed")}${B("cfgerror", "Settings read failed")}</div>`,
      );
      break;
    case "recover":
      S.state = "ready";
      draw();
      break;
    case "loadstate":
    case "errstate":
      page("Library");
      S.state = a === "loadstate" ? "loading" : "error";
      draw();
      if (a === "loadstate")
        setTimeout(() => {
          if (S.state === "loading") {
            S.state = "ready";
            draw();
          }
        }, 1600);
      break;
    case "emptystate":
      S.query = "no such plate";
      searchMode("Text search");
      break;
    case "stale":
      S.stale = true;
      page("Statistics");
      break;
  }
});
document.addEventListener("dragover", (e) => {
  if (e.target.closest("[data-drop]")) e.preventDefault();
});
document.addEventListener("drop", (e) => {
  const z = e.target.closest("[data-drop]");
  if (!z) return;
  e.preventDefault();
  if (z.dataset.drop === "refs") addFiles(e.dataTransfer.files);
  else dropImport(e.dataTransfer);
});
document.addEventListener("paste", (e) => {
  if (
    dialogs.at(-1)?.hasAttribute("data-blend") &&
    e.clipboardData.files.length
  ) {
    e.preventDefault();
    addFiles(e.clipboardData.files);
  }
});
document.addEventListener("keydown", (e) => {
  const d = dialogs.at(-1);
  if (
    e.target.matches("input,textarea,select,video") ||
    e.altKey ||
    e.ctrlKey ||
    e.metaKey
  )
    return;
  if (d?.dataset.viewer) {
    const el = d.querySelector(
      `[data-a="${e.key === "ArrowLeft" ? "prevview" : "nextview"}"]`,
    );
    if (["ArrowLeft", "ArrowRight"].includes(e.key) && !el.disabled) {
      e.preventDefault();
      el.click();
    }
  }
  if (d?.hasAttribute("data-feed")) {
    const v = d.querySelector("video");
    if (
      ["ArrowDown", "ArrowUp", "ArrowLeft", "ArrowRight", "k", " "].includes(
        e.key,
      ) &&
      !(e.key === " " && e.target.matches("button"))
    ) {
      e.preventDefault();
      if (e.key === "ArrowDown" || e.key === "ArrowUp")
        moveFeed(e.key === "ArrowDown" ? 1 : -1);
      else if (e.key.startsWith("Arrow"))
        v.currentTime = Math.max(
          0,
          Math.min(
            v.duration || 0,
            v.currentTime + (e.key === "ArrowLeft" ? -5 : 5),
          ),
        );
      else v.paused ? v.play().catch(() => {}) : v.pause();
    }
  }
  if (!d && e.key === "/") {
    e.preventDefault();
    if (!onShelf()) page("Library");
    $("#query")?.focus();
  }
  if (
    !d &&
    onShelf() &&
    concept === "reel" &&
    ["ArrowLeft", "ArrowRight"].includes(e.key)
  ) {
    e.preventDefault();
    document
      .querySelectorAll(".transport button")
      [e.key === "ArrowLeft" ? 0 : 1]?.click();
  }
});
draw();
