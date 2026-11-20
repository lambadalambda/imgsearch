// Shared mock data helpers for the image-first mockups. No backend: search and
// similarity are faked from titles and tags so the flows can be clicked through.
(() => {
  const STOP = new Set("a an the of on in at with and to is by from for".split(" "));
  const words = (s) => (s.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => !STOP.has(w));

  // Fixed shuffle so "Random" order mixes subjects but stays stable across reloads.
  const mixed = window.CATALOG.map((it, i) => [((i * 17 + 5) % 42) + i / 100, it]).sort((a, b) => a[0] - b[0]).map((x) => x[1]);
  const items = mixed.map((it, i) => ({
    kind: "image",
    desc: (window.DESCRIPTIONS || {})[it.id] || "",
    ...it,
    src: `media/${it.id}.webp`,
    ar: it.w / it.h,
    added: new Date(Date.UTC(2026, 10, 19) - i * 37 * 3600e3).toISOString().slice(0, 10),
    size: `${(0.4 + ((i * 7) % 23) / 6).toFixed(1)} MB`,
  }));
  const byId = Object.fromEntries(items.map((it) => [it.id, it]));

  // Weighted word bags: tag words count more than title words, rare words more than common ones.
  const df = {};
  for (const it of items) for (const w of new Set([...it.tags.flatMap(words), ...words(it.title)])) df[w] = (df[w] || 0) + 1;
  for (const it of items) {
    it.bag = new Map();
    for (const w of words(it.title)) it.bag.set(w, 0.5 * Math.log(items.length / df[w]));
    for (const w of it.tags.flatMap(words)) it.bag.set(w, Math.log(items.length / df[w]));
    it.bag.set(`#${it.id.split("-")[0]}`, 3); // subject group from the id, e.g. "coffee-pour"
  }
  const sim = (a, b) => {
    let shared = 0;
    let all = 0;
    for (const [w, x] of a.bag) { const y = b.bag.get(w) || 0; shared += Math.min(x, y); all += Math.max(x, y); }
    for (const [w, y] of b.bag) if (!a.bag.has(w)) all += y;
    return shared / all;
  };

  const textScore = (it, text) => {
    const q = words(text);
    if (!q.length) return 0;
    const tagWords = new Set(it.tags.flatMap(words));
    const title = new Set(words(it.title));
    const summary = new Set(words(it.summary));
    const desc = new Set(words(it.desc));
    const hit = (w) => (tagWords.has(w) ? 1 : title.has(w) ? 0.8 : summary.has(w) ? 0.5 : desc.has(w) ? 0.35 : 0);
    return (q.reduce((sum, w) => sum + hit(w), 0) / q.length) * (0.82 + (it.title.length % 9) / 50);
  };

  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / (xs.length || 1);

  // query: { text, use: [id], avoid: [id], tag, media: "all"|"image"|"video", balance: 0..1 }
  // Returns [{ item, score }] where score is null for plain library browsing.
  function run(query = {}) {
    const { text = "", use = [], avoid = [], tag = "", media = "all", balance = 0.5 } = query;
    const pool = items.filter(
      (it) => (media === "all" || it.kind === media) && (!tag || it.tags.includes(tag)),
    );
    const hasText = words(text).length > 0;
    if (!hasText && !use.length) return pool.map((item) => ({ item, score: null }));
    const useItems = use.map((id) => byId[id]);
    const avoidItems = avoid.map((id) => byId[id]);
    const skip = new Set([...use, ...avoid]);
    return pool
      .filter((it) => !skip.has(it.id))
      .map((item) => {
        const img = useItems.length ? Math.min(1, mean(useItems.map((u) => sim(item, u))) * 3) : 0;
        const txt = textScore(item, text);
        const pos = useItems.length && hasText ? (1 - balance) * img + balance * txt : useItems.length ? img : txt;
        const neg = avoidItems.length ? Math.min(1, mean(avoidItems.map((a) => sim(item, a))) * 3) : 0;
        return { item, score: pos - 0.5 * neg };
      })
      .sort((a, b) => b.score - a.score)
      .filter((r, i) => r.score > 0.1 || (useItems.length && i < 14 && r.score > 0));
  }

  const similar = (id, n = 18) => run({ use: [id] }).slice(0, n);
  const pct = (score) => `${Math.round(46 + 50 * Math.min(1, score))}%`;

  const tagCounts = {};
  for (const it of items) for (const t of it.tags) tagCounts[t] = (tagCounts[t] || 0) + 1;
  const topTags = Object.entries(tagCounts).sort((a, b) => b[1] - a[1]).slice(0, 12).map(([t]) => t);

  const collections = [
    { name: "Coffee corner", ids: ["coffee-cafe", "coffee-pour", "coffee-beans", "barista-video"] },
    { name: "Reaction images", ids: ["cat-meme", "anime-meme", "screenshot-chat", "cat-box"] },
    { name: "Old photographs", ids: ["historic-camel", "historic-boy", "historic-street", "historic-portrait"] },
    { name: "Places to go", ids: ["mountain-lake", "street-neon", "forest-fog", "street-market"] },
  ].map((c, i) => ({ ...c, count: [38, 112, 64, 27][i] }));

  const P = {
    search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
    image: '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="m4 18 5-5 4 4 3-3 4 4"/>',
    grid: '<rect x="4" y="4" width="7" height="7" rx="1"/><rect x="13" y="4" width="7" height="7" rx="1"/><rect x="4" y="13" width="7" height="7" rx="1"/><rect x="13" y="13" width="7" height="7" rx="1"/>',
    folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    play: '<path d="M7 5v14l12-7z"/>',
    upload: '<path d="M12 16V4m0 0-4 4m4-4 4 4M5 20h14"/>',
    settings: '<circle cx="12" cy="12" r="3"/><path d="M12 3v3m0 12v3M3 12h3m12 0h3M5.6 5.6l2.1 2.1m8.6 8.6 2.1 2.1m0-12.8-2.1 2.1m-8.6 8.6-2.1 2.1"/>',
    chart: '<path d="M5 20V10m7 10V4m7 16v-7"/>',
    copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
    plus: '<path d="M12 5v14M5 12h14"/>',
    minus: '<path d="M5 12h14"/>',
    x: '<path d="m6 6 12 12M18 6 6 18"/>',
    save: '<path d="M6 4h12v16l-6-4-6 4z"/>',
    similar: '<rect x="3" y="3" width="11" height="11" rx="2"/><rect x="10" y="10" width="11" height="11" rx="2"/>',
    more: '<circle cx="5" cy="12" r="1.4"/><circle cx="12" cy="12" r="1.4"/><circle cx="19" cy="12" r="1.4"/>',
    expand: '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>',
    eyeoff: '<path d="M3 3l18 18M10.6 6.2A9.6 9.6 0 0 1 12 6c5 0 9 6 9 6a15 15 0 0 1-2.6 3.1M6.5 7.6A15.6 15.6 0 0 0 3 12s4 6 9 6c1.3 0 2.5-.3 3.6-.8"/>',
    left: '<path d="m14 6-6 6 6 6"/>',
    right: '<path d="m10 6 6 6-6 6"/>',
    edit: '<path d="M4 20h4L19 9l-4-4L4 16zM13 7l4 4"/>',
    trash: '<path d="M5 7h14M10 7V4h4v3m-7 0 1 13h8l1-13"/>',
    undo: '<path d="M9 5 4 10l5 5M4 10h10a5 5 0 0 1 0 10h-3"/>',
    sliders: '<path d="M4 7h10m4 0h2M4 17h4m4 0h8"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/>',
  };
  const icon = (name, size = 18) =>
    `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${P[name]}</svg>`;

  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

  // Justified rows: returns [{ item, w, h }] sized to fill `width` at about `target` row height.
  function justify(list, width, target, gap) {
    const out = [];
    let row = [];
    let arSum = 0;
    const flush = (h) => {
      for (const r of row) out.push({ ...r, w: Math.floor(r.item.ar * h), h: Math.floor(h) });
      row = [];
      arSum = 0;
    };
    for (const r of list) {
      row.push(r);
      arSum += r.item.ar;
      const h = (width - gap * (row.length - 1)) / arSum;
      if (h <= target) flush(h);
    }
    if (row.length) flush(target);
    return out;
  }

  document.querySelectorAll("[data-icon]").forEach((el) => {
    el.innerHTML = icon(el.dataset.icon, Number(el.dataset.size) || 18) + el.innerHTML;
  });

  window.IMG = { words, items, byId, run, similar, pct, topTags, collections, icon, esc, justify, totals: { images: 3457, videos: 1243 } };
})();
