#!/usr/bin/env node
/**
 * Browser smoke test for the Atelier SPA.
 *
 * Boots an in-process HTTP server that serves the embedded Atelier build
 * (and a tiny stub API) so the test does not require the real backend or a
 * populated database. We exercise just the core flows the MVP must support:
 *
 *   1. Library mode renders a masonry of pins with titles and tag chips.
 *   2. Typing a query into the search bar puts the SPA into search mode and
 *      shows match badges on result pins.
 *   3. Clicking a tag chip moves to ?tag=foo and runs a tag-restricted
 *      search (no similarity badges).
 *   4. Clicking "Similar" on a pin switches to similar mode keyed on its id
 *      and scrolls back to the first result.
 *   5. The lightbox opens when a pin is clicked and closes via Escape.
 *   6. The pin overflow menu exposes Flag NSFW / Re-annotate / Delete and
 *      Delete optimistically removes the pin from the masonry.
 *   7. "Load more" pulls the next offset and appends pins.
 *
 * Requires a real Atelier build; missing or incomplete dist is a failure.
 */

import { validateAtelierBuild } from "./validate_atelier_build.mjs";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { join, dirname, extname, sep } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = join(here, "..");
const distRoot = process.env.ATELIER_DIST || join(repoRoot, "internal", "webui", "atelier", "dist");

await validateAtelierBuild(distRoot);
const { healthChecks } = await import("./atelier_health_test.mjs");
const { settingsDraftChecks } = await import("./settings_draft_smoke.mjs");
const { navigationChecks } = await import("./atelier_navigation_test.mjs");
const { replacementScopeChecks } = await import("./atelier_scope_test.mjs");
const { chromium } = await import("playwright");
const { lightboxChecks } = await import("./atelier_lightbox_test.mjs");
const { feedChecks, holdFeedMedia } = await import("./atelier_feed_test.mjs");

const contentTypes = new Map([
  [".html", "text/html; charset=utf-8"],
  [".css", "text/css; charset=utf-8"],
  [".js", "application/javascript; charset=utf-8"],
  [".svg", "image/svg+xml"],
  [".webp", "image/webp"],
  [".png", "image/png"],
  [".jpg", "image/jpeg"],
  [".jpeg", "image/jpeg"],
]);

// Narrow tiles keep Similar, Save and Feed in the More menu.
async function clickPinAction(pin, name) {
  const action = pin.locator(`[data-pin-action="${name}"]`);
  await pin.hover();
  if (!(await action.isVisible())) await pin.locator('[data-pin-action="more"]').click();
  await action.click();
}

function jsonResponse(res, status, payload) {
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(JSON.stringify(payload));
}

const PAGE_SIZE = 48;

const sampleImages = Array.from({ length: 144 }, (_, i) => ({
  image_id: 1000 + i,
  original_name: `sample-${i}.jpg`,
  storage_path: `images/sample-${i}`,
  thumbnail_path: `images/thumbnails/${1000 + i}.webp`,
  mime_type: "image/jpeg",
  width: 800 + (i % 4) * 80,
  height: 600 + (i % 5) * 60,
  // The first pin carries a deliberately long title that wraps to multiple
  // lines in the lightbox's narrow description column, so the desktop test
  // can prove the close button never overlaps the wrapped title.
  title:
    i === 0
      ? "Image card title that intentionally wraps across two lines in the lightbox side panel"
      : `Image card title ${i}`,
  summary: `Image overview summary ${i} for the card preview.`,
  index_state: "done",
  description: `Image overview summary ${i} for the card preview.`,
  full_description:
    i % 2 === 0
      ? `Full generated annotation ${i}: a close-up of a tabby cat looking at the camera with detailed visible context.`
      : `Full generated annotation ${i}: a studio portrait against a warm beige backdrop with detailed visible context.`,
  tags: ["portrait", "cat", "indoor", "warm-tone", "test"],
}));

// Synthetic videos that the Feed flow can use as seeds. We expose them via
// /api/videos for the Rail launcher and as search/similar-videos results for
// the per-pin Feed flow. One record intentionally carries a WebM MIME type;
// the test stubs canPlayType() to return a mobile-style false negative for
// WebM, but a Feed seed only needs a video_id and should not disappear.
const sampleVideos = Array.from({ length: 6 }, (_, i) => ({
  image_id: 5000 + i,
  video_id: 200 + i,
  original_name: i === 2 ? `clip-${i}.webm` : `clip-${i}.mp4`,
  storage_path: `videos/clip-${i}`,
  preview_path: `images/clip-${i}-frame`,
  mime_type: i === 2 ? "video/webm" : "video/mp4",
  width: 720,
  height: 1280,
  duration_ms: 8500,
  title: `Video card title ${i}`,
  summary: `Video overview summary ${i} for the card preview.`,
  description: `Video overview summary ${i} for the card preview.`,
  full_description: `Full generated annotation video ${i}: a short cinematic clip of cats playing in warm light with detailed visible context.`,
  tags: i === 0 ? ["seed-only"] : i === 1 || i === 4 ? ["cat", "warm-tone", "rerank-target"] : ["video", `clip-${i}`],
}));

// Match libraryorder.Rank and the list API's unseen/rank/numeric-ID ordering.
function fixtureLibraryPage(items, params, mediaType) {
  const id = item => mediaType === "image" ? item.image_id : item.video_id;
  const order = params.get("order");
  const recent = new Set((params.get("recent_ids") || "").split(",").filter(Boolean).map(Number));
  const seed = BigInt(params.get("seed") || 0);
  const salt = mediaType === "image" ? 0x13579bdfn : 0x2468acen;
  const mask = 2147483647n;
  const rank = item => {
    const x = (BigInt(id(item)) * 1103515245n + ((seed + salt) & mask)) & mask;
    return Number(((x | (x >> 16n)) * 1103515245n + 12345n) & mask);
  };
  const rows = items.map(item => ({ ...item, random_rank: rank(item), recent: recent.has(id(item)) }));
  rows.sort(order === "random"
    ? (a, b) => Number(a.recent) - Number(b.recent) || a.random_rank - b.random_rank || id(a) - id(b)
    : (a, b) => id(b) - id(a));
  const offset = Number(params.get("offset") || 0), limit = Number(params.get("limit") || 24);
  return rows.slice(offset, offset + limit);
}

const OVERLAP_PAGE_TWO_SIZE = 4;

function overlapSearchHits(start, count) {
  return liveImages().slice(start, start + count).map((image, i) => ({
    image_id: image.image_id,
    media_type: "image",
    preview_path: image.storage_path,
    storage_path: image.storage_path,
    thumbnail_path: image.thumbnail_path,
    mime_type: image.mime_type,
    width: image.width,
    height: image.height,
    distance: 0.1 + (start + i) * 0.002,
    original_name: image.original_name,
    title: image.title,
    summary: image.summary,
    description: image.description,
    full_description: image.full_description,
    tags: image.tags,
  }));
}

function searchResults(seedOffset = 0) {
  const imageHits = sampleImages.slice(0, 10).filter((image) => !deletedImageIds.has(image.image_id)).map((image, i) => ({
    image_id: image.image_id,
    media_type: "image",
    preview_path: image.storage_path,
    storage_path: image.storage_path,
    thumbnail_path: image.thumbnail_path,
    mime_type: image.mime_type,
    width: image.width,
    height: image.height,
    distance: 0.1 + (i + seedOffset) * 0.04,
    original_name: image.original_name,
    title: image.title,
    summary: image.summary,
    description: image.description,
    full_description: image.full_description,
    tags: image.tags,
  }));
  const videoHits = sampleVideos.slice(0, 2).filter((video) => !deletedVideoIds.has(video.video_id)).map((video, i) => ({
    image_id: video.image_id,
    video_id: video.video_id,
    media_type: "video",
    preview_path: video.preview_path,
    storage_path: video.storage_path,
    mime_type: video.mime_type,
    width: video.width,
    height: video.height,
    duration_ms: video.duration_ms,
    distance: 0.05 + (i + seedOffset) * 0.04,
    original_name: video.original_name,
    title: video.title,
    summary: video.summary,
    description: video.description,
    full_description: video.full_description,
    tags: video.tags,
  }));
  return [...videoHits, ...imageHits];
}

function similarVideoResults(excludeIds) {
  const exclude = new Set(excludeIds);
  return liveVideos()
    .filter((v) => !exclude.has(v.video_id))
    .map((video, i) => ({
      image_id: video.image_id,
      video_id: video.video_id,
      media_type: "video",
      preview_path: video.preview_path,
      storage_path: video.storage_path,
      mime_type: video.mime_type,
      width: video.width,
      height: video.height,
      duration_ms: video.duration_ms,
      distance: video.video_id === 204 ? 0.13 : 0.1 + i * 0.04,
      original_name: video.original_name,
      title: video.title,
      summary: video.summary,
      description: video.description,
      full_description: video.full_description,
      tags: video.tags,
    }));
}

async function serveDist(res, pathname) {
  const rel = pathname === "/" ? "index.html" : pathname.replace(/^\//, "");
  const filePath = join(distRoot, rel);
  if (filePath !== distRoot && !filePath.startsWith(distRoot + sep)) {
    res.writeHead(404);
    res.end("not found");
    return;
  }
  try {
    const body = await readFile(filePath);
    res.writeHead(200, { "Content-Type": contentTypes.get(extname(filePath)) || "application/octet-stream" });
    res.end(body);
  } catch {
    res.writeHead(404);
    res.end("not found");
  }
}

let nsfwToggleCount = 0;
const metadataPatches = [];
const duplicateRequests = [];
const consolidationRequests = [];
const byImageRequests = [];
let statusPolls = 0;
let annotationPhase = "queued";
const deletedImageIds = new Set();
const deletedVideoIds = new Set();
const liveImages = () => sampleImages.filter((image) => !deletedImageIds.has(image.image_id));
const liveVideos = () => sampleVideos.filter((video) => !deletedVideoIds.has(video.video_id));

function fixtureSearchPage(res, params, results) {
  const offset = Number(params.get("offset") || 0);
  const limit = Number(params.get("limit") || 24);
  jsonResponse(res, 200, { results: results.slice(offset, offset + limit), total: results.length, debug: { duration_ms: 12 } });
}
let statsServed = 0;
let reannotateCount = 0;
let deleteCount = 0;
const tagSearchRequests = [];
const imagesRequests = [];
const videosRequests = [];
const uploadRequests = [];
const similarVideoRequests = [];
const requestOrder = [];
let similarVideoFailuresRemaining = 0;
let similarVideoDelayMs = 0;
let expectedFetchFailureConsoleMessages = 0;


// Settings stub state (meta/issues/119). PUT merges like the real handler:
// a blank api_key keeps the stored key, clear_api_key drops it.
const defaultOutputTokens = { image: 1024, image_retry: 512, video_frame: 320, video_frame_retry: 256, video: 1200, video_retry: 640 };
const transcriptionModels = JSON.parse(await readFile(join(repoRoot, "internal/transcribe/catalog/models.json"), "utf8"));
const settingsState = {
  transcription_models: [{ id: "parakeet-onnx", name: "Parakeet ONNX — current startup configuration", size_bytes: 0 }, ...transcriptionModels],
  version: 0,
  annotation: {
    backend: "native",
    native_variant: "e4b",
    output_tokens: { ...defaultOutputTokens },
    video_mode: "frame_descriptions", video_frame_count: 5,
    openai: { base_url: "", api_key_set: false, model: "", timeout_seconds: 120, concurrency: 2 },
  },
  native_variant_locked: false,
  annotations_disabled: false,
  active: { backend: "native", model: "e4b", settings_version: 0, source: "worker" },
};
const settingsPuts = [];
const reannotateAllCalls = [];

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on("data", (chunk) => chunks.push(chunk));
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

function applySettingsUpdate(body) {
  const next = body.annotation || {};
  const openai = next.openai || {};
  const prev = settingsState.annotation.openai;
  settingsState.annotation = {
    backend: next.backend || "native",
    native_variant: next.native_variant || "e4b",
    output_tokens: { ...settingsState.annotation.output_tokens, ...next.output_tokens },
    video_mode: next.video_mode ?? settingsState.annotation.video_mode,
    video_frame_count: next.video_frame_count ?? settingsState.annotation.video_frame_count,
    openai: {
      base_url: (openai.base_url || "").replace(/\/+$/, ""),
      api_key_set: body.clear_api_key ? false : openai.api_key ? true : prev.api_key_set,
      model: openai.model || "",
      timeout_seconds: openai.timeout_seconds || 120,
      concurrency: openai.concurrency || 2,
    },
  };
  settingsState.version += 1;
  const a = settingsState.annotation;
  settingsState.active =
    a.backend === "openai"
      ? { backend: "openai", model: a.openai.model, detail: a.openai.base_url, settings_version: settingsState.version, source: "worker" }
      : { backend: "native", model: a.native_variant, settings_version: settingsState.version, source: "worker" };
}

// Stateful collection contract: membership mutations never touch media records.
let collections = [];
let nextCollectionId = 1;
const memberships = new Map();
const collectionRequests = [];
let collectionFailure = false;
let collectionDelayMs = 0;
function visibleMemberships(id, includeNSFW) {
  return memberships.get(id).map((m) => m.kind === "image"
    ? { media_type: "image", image: sampleImages.find((i) => i.image_id === m.id) }
    : { media_type: "video", video: sampleVideos.find((v) => v.video_id === m.id) })
    .filter((item) => item.image ? !deletedImageIds.has(item.image.image_id) : item.video && !deletedVideoIds.has(item.video.video_id))
    .filter((item) => includeNSFW || !(item.image ?? item.video).tags?.some((tag) => tag.toLowerCase() === "nsfw"));
}
async function collectionAPI(req, res, url) {
  collectionRequests.push({ method: req.method, path: url.pathname, query: url.search });
  if (collectionFailure === true || collectionFailure === url.pathname) {
    collectionFailure = false;
    jsonResponse(res, 503, { error: "Collection service unavailable" });
    return;
  }
  if (collectionDelayMs) await new Promise((resolve) => setTimeout(resolve, collectionDelayMs));
  const parts = url.pathname.split("/").filter(Boolean);
  const id = Number(parts[2]);
  const readBody = async () => {
    let body = "";
    for await (const chunk of req) body += chunk;
    return JSON.parse(body || "{}");
  };
  const noContent = () => { res.writeHead(204); res.end(); };
  if (parts.length === 2) {
    if (req.method === "POST") {
      const { name } = await readBody();
      const item = { id: nextCollectionId++, name: name.trim(), created_at: new Date().toISOString() };
      collections.unshift(item);
      memberships.set(item.id, []);
      jsonResponse(res, 201, item);
    } else {
      const kind = url.searchParams.get("media_type");
      const mediaId = Number(url.searchParams.get("media_id"));
      const summary = url.searchParams.get("summary") === "true";
      const includeNSFW = url.searchParams.get("include_nsfw") === "true";
      jsonResponse(res, 200, { collections: summary ? collections.map((c) => {
        const visible = visibleMemberships(c.id, includeNSFW);
        return { ...c, item_count: memberships.get(c.id).length, visible_count: visible.length,
          covers: visible.slice(0, 4).map((item) => ({ media_type: item.media_type,
            media_id: item.image?.image_id ?? item.video.video_id,
            thumbnail_path: (item.image ?? item.video).thumbnail_path })) };
      }) : kind ? collections.filter((c) => memberships.get(c.id).some((m) => m.kind === kind && m.id === mediaId)) : collections });
    }
    return;
  }
  const collection = collections.find((c) => c.id === id);
  if (!collection) { jsonResponse(res, 404, { error: "Collection not found" }); return; }
  if (parts.length === 3) {
    if (req.method === "DELETE") {
      collections = collections.filter((c) => c.id !== id);
      memberships.delete(id);
      noContent();
    } else {
      if (req.method === "PATCH") collection.name = (await readBody()).name.trim();
      jsonResponse(res, 200, collection);
    }
    return;
  }
  if (parts.length === 4) {
    const includeNSFW = ["true", "1"].includes(url.searchParams.get("include_nsfw"));
    const all = visibleMemberships(id, includeNSFW);
    const offset = Number(url.searchParams.get("offset") || 0);
    const limit = Number(url.searchParams.get("limit") || 50);
    jsonResponse(res, 200, { items: all.slice(offset, offset + limit), total: all.length, item_count: memberships.get(id).length });
    return;
  }
  const kind = parts[4], mediaId = Number(parts[5]);
  const items = memberships.get(id);
  const remaining = items.filter((m) => m.kind !== kind || m.id !== mediaId);
  if (req.method === "DELETE") memberships.set(id, remaining);
  else if (remaining.length === items.length) memberships.set(id, [{ kind, id: mediaId }, ...items]);
  noContent();
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url || "/", "http://127.0.0.1");
  try {
    if (url.pathname.startsWith("/api/collections")) { await collectionAPI(req, res, url); return; }
    if (url.pathname === "/api/stats") {
      statsServed += 1;
      jsonResponse(res, 200, {
        images_total: sampleImages.length + 18,
        standalone_images_total: liveImages().length,
        video_frame_images_total: 18,
        videos_total: 7,
        queue: {
          total: 162,
          tracked: 147,
          missing: 15,
          annotations_missing: 9,
          runnable: 14,
          pending: 21,
          leased: 3,
          done: 72,
          failed: 2,
          oldest_runnable_age_seconds: 3600,
        },
        image_annotation_expected: sampleImages.length,
        image_annotation_missing: sampleImages.length - 100,
        video_annotation_expected: 7,
        video_annotation_missing: 1,
        video_transcription_expected: 7,
        video_transcription_missing: 2,
        job_kinds: {
          embed_image: {
            tracked: 147,
            runnable: 14,
            // Changes on every fetch so the smoke test can prove the stats
            // pane refreshes itself while open (meta/issues/081).
            pending: 21 + statsServed,
            leased: 3,
            done: 72,
            failed: 2,
            oldest_runnable_age_seconds: 3600,
          },
          annotate_image: {
            tracked: 100,
            runnable: 8,
            pending: 12,
            leased: 1,
            done: 85,
            failed: 2,
            oldest_runnable_age_seconds: 1200,
          },
          annotate_video: {
            tracked: 6,
            runnable: 2,
            pending: 2,
            leased: 0,
            done: 4,
            failed: 0,
            oldest_runnable_age_seconds: 600,
          },
          transcribe_video: {
            tracked: 5,
            runnable: 1,
            pending: 2,
            leased: 0,
            done: 3,
            failed: 1,
            oldest_runnable_age_seconds: 800,
          },
        },
        recent_failures: [
          {
            job_id: 9991,
            kind: "embed_image",
            media_type: "image",
            image_id: 1234,
            original_name: "broken-decode.jpg",
            attempts: 3,
            last_error: "decode error: invalid JPEG",
            updated_at: "2026-06-05T15:23:00Z",
          },
          {
            job_id: 9992,
            kind: "transcribe_video",
            media_type: "video",
            video_id: 42,
            original_name: "silent-track.mp4",
            attempts: 3,
            last_error: "no audio track found",
            updated_at: "2026-06-05T15:10:00Z",
          },
        ],
      });
      return;
    }
    if (url.pathname === "/api/search/tag-cloud") {
      requestOrder.push("tag-cloud");
      jsonResponse(res, 200, {
        // Enough tags to fill the quick-row past its container width so the
        // overflow affordance (meta/issues/082) and the mobile single-line
        // layout (meta/issues/077) are exercised.
        tags: [
          { tag: "portrait", count: 24 },
          { tag: "cat", count: 22 },
          { tag: "warm-tone", count: 18 },
          { tag: "indoor", count: 16 },
          { tag: "studio-light", count: 14 },
          { tag: "close-up", count: 12 },
          { tag: "illustration", count: 11 },
          { tag: "landscape", count: 9 },
        ],
      });
      return;
    }
    if (url.pathname === "/api/images") {
      requestOrder.push("images");
      const limit = Number(url.searchParams.get("limit") || 24);
      const offset = Number(url.searchParams.get("offset") || 0);
      const order = url.searchParams.get("order") || "";
      const seed = url.searchParams.get("seed") || "";
      imagesRequests.push({ limit, offset, order, seed });
      jsonResponse(res, 200, {
        images: fixtureLibraryPage(liveImages(), url.searchParams, "image").map((image) => ({
          ...image,
          annotation_state: image.image_id === 1007 ? "queued" : "done",
          annotation_updated_at: image.image_id === 1007 ? "" : "2026-01-01 00:00:00",
        })),
        total: liveImages().length,
      });
      return;
    }
    if (url.pathname === "/api/videos") {
      const limit = Number(url.searchParams.get("limit") || 24);
      const offset = Number(url.searchParams.get("offset") || 0);
      const order = url.searchParams.get("order") || "";
      const seed = url.searchParams.get("seed") || "";
      videosRequests.push({ limit, offset, order, seed });
      jsonResponse(res, 200, {
        videos: fixtureLibraryPage(liveVideos(), url.searchParams, "video"),
        total: liveVideos().length,
      });
      return;
    }
    if (url.pathname === "/api/search/text") {
      // A query with no matches, for the indexing-progress empty state
      // (meta/issues/080). The stub stats report incomplete embedding.
      if (url.searchParams.get("q") === "tofu") {
        jsonResponse(res, 200, { results: [], total: 0, debug: { duration_ms: 4 } });
        return;
      }
      // Offset paging that shifts between pages (meta/issues/095): page 2
      // repeats the last hit of page 1. The grid must show it once.
      if (url.searchParams.get("q") === "overlap") {
        const offset = Number(url.searchParams.get("offset") || 0);
        const page = offset === 0 ? overlapSearchHits(0, PAGE_SIZE) : overlapSearchHits(PAGE_SIZE - 1, OVERLAP_PAGE_TWO_SIZE + 1);
        jsonResponse(res, 200, { results: page, total: PAGE_SIZE + OVERLAP_PAGE_TWO_SIZE, debug: { duration_ms: 3 } });
        return;
      }
      fixtureSearchPage(res, url.searchParams, searchResults());
      return;
    }
    if (url.pathname === "/api/search/similar-videos") {
      const videoId = Number(url.searchParams.get("video_id") || 0);
      const seenIds = (url.searchParams.get("seen") || "")
        .split(",")
        .map(Number)
        .filter((n) => !Number.isNaN(n) && n > 0);
      const preferTags = (url.searchParams.get("prefer_tags") || "")
        .split(",")
        .filter(Boolean);
      const avoidTags = (url.searchParams.get("avoid_tags") || "")
        .split(",")
        .filter(Boolean);
      const positiveImageIds = (url.searchParams.get("positive_image_ids") || "")
        .split(",")
        .map(Number)
        .filter((n) => !Number.isNaN(n) && n > 0);
      const softNegativeImageIds = (url.searchParams.get("soft_negative_image_ids") || "")
        .split(",")
        .map(Number)
        .filter((n) => !Number.isNaN(n) && n > 0);
      const limit = Number(url.searchParams.get("limit") || 12);
      similarVideoRequests.push({
        videoId,
        seenIds,
        preferTags,
        avoidTags,
        positiveImageIds,
        softNegativeImageIds,
        limit,
      });
      if (similarVideoFailuresRemaining > 0) {
        similarVideoFailuresRemaining -= 1;
        jsonResponse(res, 503, { error: "temporary similar-video outage" });
        return;
      }
      const candidates = similarVideoResults([videoId, ...seenIds]).slice(0, limit);
      if (similarVideoDelayMs > 0) {
        await new Promise((r) => setTimeout(r, similarVideoDelayMs));
      }
      jsonResponse(res, 200, {
        results: candidates,
        total: candidates.length,
      });
      return;
    }
    if (url.pathname === "/api/search/by-image" && req.method === "POST") {
      let bytes = 0;
      for await (const chunk of req) bytes += chunk.length;
      byImageRequests.push({ bytes, limit: url.searchParams.get("limit") });
      fixtureSearchPage(res, url.searchParams, searchResults().slice(0, 5));
      return;
    }
    if (url.pathname === "/api/search/similar") {
      const seed = Number(url.searchParams.get("image_id") || 0);
      fixtureSearchPage(res, url.searchParams, searchResults().slice(0, 6).map((r, idx) => ({
        ...r,
        is_anchor: idx === 0,
        image_id: idx === 0 ? seed : r.image_id,
      })));
      return;
    }
    if (url.pathname === "/api/search/tags") {
      const tags = url.searchParams.getAll("tag");
      const mode = url.searchParams.get("tag_mode") || "any";
      const offset = Number(url.searchParams.get("offset") || 0);
      const limit = Number(url.searchParams.get("limit") || 24);
      tagSearchRequests.push({ tags, mode, offset, limit });
      fixtureSearchPage(res, url.searchParams, searchResults().map((r) => ({
        ...r,
        search_source: "tag",
        distance: 0,
        tags: Array.from(new Set([...(r.tags || []), ...tags])),
      })));
      return;
    }
    if (url.pathname === "/api/media/status") {
      statusPolls += 1;
      const ids = (url.searchParams.get("images") || "").split(",").filter(Boolean).map(Number);
      // Image 1007 progresses queued -> annotating -> done with fresh text.
      const phase = annotationPhase;
      const images = ids.map((id) => {
        if (id === 1007) {
          if (phase === "annotating") return { image_id: id, index_state: "done", annotation_state: "annotating", annotation_updated_at: "" };
          if (phase === "done") return { image_id: id, index_state: "done", annotation_state: "done", annotation_updated_at: "2026-09-22 10:00:00" };
          return { image_id: id, index_state: "done", annotation_state: "queued", annotation_updated_at: "" };
        }
        return { image_id: id, index_state: "done", annotation_state: "done", annotation_updated_at: "2026-01-01 00:00:00" };
      });
      jsonResponse(res, 200, { images, videos: [] });
      return;
    }
    if (/^\/api\/images\/\d+$/.test(url.pathname) && req.method === "GET") {
      const imageId = Number(url.pathname.split("/").pop());
      const image = liveImages().find((entry) => entry.image_id === imageId);
      if (!image) {
        jsonResponse(res, 404, { error: "image not found" });
        return;
      }
      const fresh = imageId === 1007 && annotationPhase === "done" ? { title: "Freshly annotated cat", tags: ["fresh", "cat"], annotation_updated_at: "2026-09-22 10:00:00" } : {};
      jsonResponse(res, 200, { ...image, index_state: "done", annotation_state: "done", ...fresh });
      return;
    }
    if (url.pathname === "/api/duplicates" && req.method === "POST") {
      let raw = "";
      for await (const chunk of req) raw += chunk;
      const request = JSON.parse(raw);
      consolidationRequests.push(request);
      const removed = request.group_ids.filter(id => id !== request.keeper_id);
      if (request.confirm) {
        for (const id of removed) deletedImageIds.add(id);
      }
      jsonResponse(res, 200, { keeper_id: request.keeper_id, removed_ids: removed, affected_collections: 2, file_policy: "retained", conflicts: [], preview_token: "smoke-preview" });
      return;
    }
    if (url.pathname === "/api/duplicates") {
      duplicateRequests.push({ distance: url.searchParams.get("distance") });
      const record = (i, width, height) => ({ ...sampleImages[i], width, height, index_state: "done" });
      const groups = [
        { items: [record(12, 1200, 900), record(13, 300, 200), record(14, 300, 200)] },
        { items: [record(10, 1000, 800), record(11, 500, 400)] },
      ].map((group) => ({ items: group.items.filter((item) => !deletedImageIds.has(item.image_id)) })).filter((group) => group.items.length > 1);
      jsonResponse(res, 200, { groups, max_distance: 4, scanned: 144, unhashed: 0 });
      return;
    }
    if (/^\/api\/images\/\d+$/.test(url.pathname) && req.method === "PATCH") {
      const imageId = Number(url.pathname.split("/").pop());
      const image = liveImages().find((entry) => entry.image_id === imageId);
      if (!image) {
        jsonResponse(res, 404, { error: "image not found" });
        return;
      }
      let raw = "";
      for await (const chunk of req) raw += chunk;
      const patch = JSON.parse(raw);
      metadataPatches.push({ imageId, patch });
      if (typeof patch.title === "string") image.title = patch.title;
      if (Array.isArray(patch.tags)) image.tags = patch.tags;
      jsonResponse(res, 200, { ...image, index_state: "done" });
      return;
    }
    if (/^\/api\/(images|videos)\/\d+\/toggle-nsfw$/.test(url.pathname) && req.method === "POST") {
      nsfwToggleCount += 1;
      jsonResponse(res, 200, { ok: true });
      return;
    }
    if (/^\/api\/(images|videos)\/\d+\/reannotate$/.test(url.pathname) && req.method === "POST") {
      reannotateCount += 1;
      jsonResponse(res, 200, { ok: true });
      return;
    }
    if (/^\/api\/(images|videos)\/\d+$/.test(url.pathname) && req.method === "DELETE") {
      deleteCount += 1;
      const kind = url.pathname.startsWith("/api/images/") ? "image" : "video";
      const mediaId = Number(url.pathname.split("/").pop());
      for (const [id, items] of memberships) {
        memberships.set(id, items.filter((item) => item.kind !== kind || item.id !== mediaId));
      }
      (kind === "image" ? deletedImageIds : deletedVideoIds).add(mediaId);
      res.writeHead(204);
      res.end();
      return;
    }
    if (url.pathname === "/api/upload" && req.method === "POST") {
      // We don't need to fully parse multipart; counting the per-part
      // `name="file"; filename="..."` headers is enough for the smoke test
      // to know what filenames the client sent.
      const chunks = [];
      try {
        for await (const chunk of req) chunks.push(chunk);
      } catch {
        // The dialog can cancel an upload mid-flight; that is a valid test flow.
        return;
      }
      const body = Buffer.concat(chunks).toString("binary");
      const filenames = Array.from(
        body.matchAll(/name="file";\s*filename="([^"]*)"/g),
        (m) => m[1] || "unknown",
      );
      // A `slow-` file holds the request open so the smoke test can cancel it.
      if (filenames.some((name) => name.startsWith("slow-"))) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        if (res.destroyed || req.destroyed) return;
      }
      uploadRequests.push({ filenames });
      const uploads = filenames.map((name, i) => {
        // A `fail-` file reports a per-file failure, the second file is a
        // duplicate (row-state mapping), the rest are "created".
        if (name.startsWith("fail-")) {
          return { filename: name, media_type: "image", error: "upload failed" };
        }
        const duplicate = i === 1;
        return {
          filename: name,
          media_type: "image",
          image_id: 9000 + i,
          sha256: `deadbeef${i.toString(16).padStart(2, "0")}`,
          duplicate,
        };
      });
      const duplicates = uploads.filter((u) => u.duplicate).length;
      const failed = uploads.filter((u) => u.error).length;
      jsonResponse(res, uploads.length === 1 ? 201 : 207, {
        uploads,
        created: uploads.length - duplicates - failed,
        duplicates,
        failed,
      });
      return;
    }
    if (url.pathname === "/api/tokens" && req.method === "GET") {
      jsonResponse(res, 200, { tokens: [], auth_required: false, env_key: false });
      return;
    }
    if (url.pathname === "/api/settings" && req.method === "GET") {
      jsonResponse(res, 200, settingsState);
      return;
    }
    if (url.pathname === "/api/settings" && req.method === "PUT") {
      const body = JSON.parse((await readBody(req)) || "{}");
      settingsPuts.push(body);
      if (body.annotation?.backend === "openai" && !body.annotation.openai?.model) {
        jsonResponse(res, 400, { error: "openai.model is required" });
        return;
      }
      if (Object.values(body.annotation?.output_tokens || {}).some((value) => !Number.isInteger(value) || value < 64 || value > 32768)) {
        jsonResponse(res, 400, { error: "output tokens must be integers from 64 to 32768" });
        return;
      }
      applySettingsUpdate(body);
      jsonResponse(res, 200, settingsState);
      return;
    }
    if (url.pathname === "/api/settings/annotation/test" && req.method === "POST") {
      const body = JSON.parse((await readBody(req)) || "{}");
      const baseUrl = body.annotation?.openai?.base_url || "";
      if (baseUrl.includes("good")) {
        jsonResponse(res, 200, { ok: true });
      } else {
        jsonResponse(res, 200, { ok: false, error: "connection refused" });
      }
      return;
    }
    if (url.pathname === "/api/settings/annotation/models" && req.method === "POST") {
      await readBody(req);
      jsonResponse(res, 200, { models: ["vision-a", "vision-b"] });
      return;
    }
    if (url.pathname === "/api/jobs/reannotate-all" && req.method === "POST") {
      reannotateAllCalls.push(url.searchParams.get("media") || "all");
      jsonResponse(res, 200, { queued_images: 144, queued_videos: 7, skipped_leased: 1 });
      return;
    }
    // A corrupt derivative exercises image-error fallback without a failing API.
    if (url.pathname === "/media/images/thumbnails/1013.webp") {
      res.writeHead(200, { "Content-Type": "image/webp" });
      res.end("invalid thumbnail");
      return;
    }
    if (url.pathname.startsWith("/media/")) {
      const png = Buffer.from(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
        "base64",
      );
      res.writeHead(200, { "Content-Type": "image/png" });
      res.end(png);
      return;
    }
    await serveDist(res, url.pathname);
  } catch (err) {
    res.writeHead(500, { "Content-Type": "text/plain" });
    res.end(String(err && err.stack ? err.stack : err));
  }
});

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const address = server.address();
const baseURL = `http://127.0.0.1:${address.port}`;

// Assert both the rendered source and actual browser requests (not just API fields).
async function assertImageThumbnail(page, container, image, requestedMedia, originalNotYetRequested = false) {
  const thumb = `/media/${image.thumbnail_path}`;
  const original = `/media/${image.storage_path}`;
  const img = container.locator("img").first();
  await img.scrollIntoViewIfNeeded();
  if ((await img.getAttribute("src")) !== thumb) {
    throw new Error(`expected grid thumbnail ${thumb}, got ${await img.getAttribute("src")}`);
  }
  await page.waitForFunction((src) => [...document.images].some((img) => img.getAttribute("src") === src && img.complete && img.naturalWidth > 0), thumb);
  if (!requestedMedia.has(thumb)) throw new Error(`grid did not request thumbnail ${thumb}`);
  if (originalNotYetRequested && requestedMedia.has(original)) {
    throw new Error(`grid requested original before opening lightbox: ${original}`);
  }
  await container.getByRole("button", { name: `Open ${image.original_name}`, exact: true }).click();
  const lightbox = page.locator("[data-lightbox]");
  await lightbox.waitFor({ state: "visible", timeout: 5000 });
  await lightbox.locator("[data-lightbox-more]").click();
  if ((await lightbox.locator("img").getAttribute("src")) !== original ||
      (await lightbox.getByRole("link", { name: "Open original" }).getAttribute("href")) !== original) {
    throw new Error(`lightbox and Open original must use ${original}`);
  }
  await page.waitForFunction((src) => [...document.querySelectorAll("[data-lightbox] img")].some((img) => img.getAttribute("src") === src && img.complete && img.naturalWidth > 0), original);
  if (!requestedMedia.has(original)) throw new Error(`lightbox did not request original ${original}`);
  await page.keyboard.press("Escape"); // More
  await page.keyboard.press("Escape");
  await lightbox.waitFor({ state: "hidden", timeout: 5000 });
}

async function assertThumbnailFallback(page, selector, requestedMedia) {
  const img = page.locator(`${selector} img`);
  await img.scrollIntoViewIfNeeded();
  await page.waitForFunction((selector) => {
    const img = document.querySelector(`${selector} img`);
    return img?.getAttribute("src") === "/media/images/sample-13" && img.complete && img.naturalWidth > 0;
  }, selector, { timeout: 5000 });
  if (!requestedMedia.has("/media/images/thumbnails/1013.webp") || !requestedMedia.has("/media/images/sample-13")) {
    throw new Error("expected failed thumbnail request followed by original fallback");
  }
}

let browser;
try {
  browser = await chromium.launch();
  if (process.env.ATELIER_SAFETY_ONLY) {
    const { safetyChecks } = await import("./atelier_safety_test.mjs");
    await safetyChecks(browser, baseURL);
    const { detailsPanelChecks } = await import("./atelier_details_panel_test.mjs");
    await detailsPanelChecks(browser, baseURL);
    const { apiAccessChecks } = await import("./atelier_api_access_test.mjs");
    await apiAccessChecks(browser, baseURL);
  } else if (process.env.ATELIER_RESULTS_ONLY) {
    const { resultStateChecks } = await import("./atelier_result_state_test.mjs");
    await resultStateChecks(browser, baseURL);
  } else if (process.env.ATELIER_SETTINGS_ONLY) {
    await settingsDraftChecks(browser, baseURL, settingsState);
  } else if (process.env.ATELIER_API_ACCESS_ONLY) {
    const { apiAccessChecks } = await import("./atelier_api_access_test.mjs");
    await apiAccessChecks(browser, baseURL);
  } else if (process.env.ATELIER_PANEL_ONLY) {
    const { detailsPanelChecks } = await import("./atelier_details_panel_test.mjs");
    await detailsPanelChecks(browser, baseURL);
    const { apiAccessChecks } = await import("./atelier_api_access_test.mjs");
    await apiAccessChecks(browser, baseURL);
  } else if (process.env.ATELIER_LIGHTBOX_ONLY) {
    await lightboxChecks(browser, baseURL, sampleImages);
  } else {
    if (!process.env.ATELIER_SCOPE_ONLY) {
      if (!process.env.ATELIER_NAV_ONLY) {
        await settingsDraftChecks(browser, baseURL, settingsState);
        await smokeChecks(browser);
      }
      await navigationChecks(browser, baseURL, liveImages().length + liveVideos().length);
    }
    await healthChecks(browser, baseURL);
    await replacementScopeChecks(browser, baseURL);
    const { resultStateChecks } = await import("./atelier_result_state_test.mjs");
    await resultStateChecks(browser, baseURL);
    const { safetyChecks } = await import("./atelier_safety_test.mjs");
    await safetyChecks(browser, baseURL);
    const { detailsPanelChecks } = await import("./atelier_details_panel_test.mjs");
    await detailsPanelChecks(browser, baseURL);
    const { apiAccessChecks } = await import("./atelier_api_access_test.mjs");
    await apiAccessChecks(browser, baseURL);
  }
} finally {
  if (browser) await browser.close();
  server.close();
}

async function smokeChecks(browser) {
  const page = await browser.newPage();
  const requestedMedia = new Set();
  page.on("request", (request) => {
    const pathname = new URL(request.url()).pathname;
    if (pathname.startsWith("/media/")) requestedMedia.add(pathname);
  });
  await page.addInitScript(() => {
    const originalCanPlayType = HTMLMediaElement.prototype.canPlayType;
    HTMLMediaElement.prototype.canPlayType = function canPlayType(type) {
      if (String(type).toLowerCase().startsWith("video/webm")) return "";
      return originalCanPlayType.call(this, type);
    };
  });
  page.on("pageerror", (err) => {
    throw new Error(`atelier pageerror: ${err.message}`);
  });
  page.on("console", (msg) => {
    if (msg.type() === "error") {
      if (
        expectedFetchFailureConsoleMessages > 0 &&
        msg.text().includes("Failed to load resource") &&
        msg.text().includes("status of 503")
      ) {
        expectedFetchFailureConsoleMessages -= 1;
        return;
      }
      throw new Error(`atelier console error: ${msg.text()}`);
    }
  });

  await page.goto(`${baseURL}/`, { waitUntil: "networkidle" });

  assert.equal(await page.locator('a[href^="/legacy"]').count(), 0, "no retired shell navigation");

  // 1. Library shell renders.
  await page.locator("[data-pin]").first().waitFor({ state: "visible", timeout: 10000 });
  const pinCount = await page.locator("[data-pin]").count();
  if (pinCount < 12) {
    throw new Error(`expected initial 48-page library to render at least 12 pins, got ${pinCount}`);
  }
  // Tiles show the image only; the title is the image's accessible name and tooltip.
  const firstPinText = (await page.locator("[data-pin] [data-pin-media]").first().getAttribute("title") || "").trim();
  if (!firstPinText.includes("card title")) {
    throw new Error(`expected explicit annotation title on first pin, got ${JSON.stringify(firstPinText)}`);
  }
  const visibleCardText = (await page.locator("[data-pin] [data-pin-media]").first().innerText()).trim();
  if (/card title|overview summary/.test(visibleCardText)) {
    throw new Error(`expected image-only tiles without card text, got ${JSON.stringify(visibleCardText)}`);
  }
  const headline = (await page.locator("h1").first().textContent() || "").trim();
  if (headline !== "Library") {
    throw new Error(`expected library headline, got ${JSON.stringify(headline)}`);
  }

  const firstImagePin = page.locator('[data-pin-media-type="image"]').first();
  const firstImageId = Number((await firstImagePin.getAttribute("data-pin-key")).split(":")[1]);
  await assertImageThumbnail(page, firstImagePin, sampleImages.find((image) => image.image_id === firstImageId), requestedMedia, true);

  await page.evaluate(() => window.scrollTo(0, 0));

  // 1a*. The quick-row signals horizontal overflow and supports wheel
  //      scrolling, instead of clipping chips with a hidden scrollbar
  //      (meta/issues/082).
  await page.setViewportSize({ width: 768, height: 720 });
  const quickRow = page.locator('nav[aria-label="Browse tags"]');
  await page.waitForFunction(
    () => document.querySelectorAll('nav[aria-label="Browse tags"] button').length >= 9,
    {},
    { timeout: 5000 },
  );
  const quickOverflows = await quickRow.evaluate((el) => el.scrollWidth > el.clientWidth);
  if (!quickOverflows) {
    throw new Error("expected the stub's nine quick-row chips to overflow the container");
  }
  await page.locator("[data-quick-overflow]").waitFor({ state: "visible", timeout: 5000 });
  await quickRow.hover();
  await page.mouse.wheel(0, 240);
  await page.waitForFunction(
    () => (document.querySelector('nav[aria-label="Browse tags"]')?.scrollLeft ?? 0) > 0,
    {},
    { timeout: 5000 },
  );

  await page.setViewportSize({ width: 1280, height: 720 });

  // 1a. Results meta is a live region so assistive tech hears search/filter
  //     updates (meta/issues/088).
  const resultsMetaRole = await page.locator("[data-results-meta]").getAttribute("role");
  if (resultsMetaRole !== "status") {
    throw new Error(`expected results meta to be a role=status live region, got ${JSON.stringify(resultsMetaRole)}`);
  }
  const firstImagesRequest = requestOrder.indexOf("images");
  const firstTagCloudRequest = requestOrder.indexOf("tag-cloud");
  if (firstImagesRequest < 0) {
    throw new Error(`expected initial /api/images request, got order ${JSON.stringify(requestOrder)}`);
  }
  if (firstTagCloudRequest >= 0 && firstTagCloudRequest < firstImagesRequest) {
    throw new Error(
      `expected first /api/images request before tag-cloud bootstrap, got order ${JSON.stringify(requestOrder)}`,
    );
  }
  const initialImagesRequest = imagesRequests[0];
  if (initialImagesRequest.order !== "random" || !initialImagesRequest.seed) {
    throw new Error(
      `expected initial library request to use seeded random order, got ${JSON.stringify(initialImagesRequest)}`,
    );
  }
  const mediaSelect = page.locator("[data-library-media]");
  const initialMedia = await mediaSelect.inputValue();
  if (initialMedia !== "all") {
    throw new Error(`expected library media filter to default to all, got ${JSON.stringify(initialMedia)}`);
  }
  const initialVideosRequest = videosRequests[0];
  if (!initialVideosRequest || initialVideosRequest.order !== "random" || !initialVideosRequest.seed) {
    throw new Error(
      `expected initial library request to include seeded random videos, got ${JSON.stringify(initialVideosRequest)}`,
    );
  }

  // The corrupt thumbnail is a named fixture, not a guaranteed shuffle hit.
  await page.goto(`${baseURL}/?q=overlap`, { waitUntil: "networkidle" });
  await assertThumbnailFallback(page, '[data-pin-key="image:1013"]', requestedMedia);
  await page.goto(baseURL, { waitUntil: "networkidle" });

  // Library view no longer renders the stats pane inline — it now lives on
  // its own page reachable from the Rail.
  if ((await page.locator("[data-stats-pane]").count()) > 0) {
    throw new Error("expected library view not to render the stats pane inline");
  }

  // Stats page renders all sections in the new dedicated view.
  await page.locator('button[aria-label="Statistics"]').click();
  await page.waitForURL(/view=stats/, { timeout: 5000 });
  const statsPane = page.locator("[data-stats-pane]");
  await statsPane.waitFor({ state: "visible", timeout: 5000 });
  // Breadcrumb must name the stats view, not fall through to "Similar"
  // (meta/issues/075).
  const statsCrumb = (await page.locator("header p").first().textContent() || "").trim();
  if (!statsCrumb.includes("Statistics") || statsCrumb.includes("Similar")) {
    throw new Error(`expected stats breadcrumb to name Statistics, got ${JSON.stringify(statsCrumb)}`);
  }
  const statsText = (await statsPane.textContent()) || "";
  for (const expected of [
    "Statistics",
    "Media ingested",
    "144",
    "standalone images",
    "7",
    "videos",
    "18",
    "video frames",
    "Image embedding",
    "72 / 162 Complete",
    "Image annotation",
    "85 / 144 Complete",
    "Video annotation",
    "4 / 7 Complete",
    "Video transcription",
    "3 / 7 Complete",
    "Recent failures",
    "broken-decode.jpg",
    "silent-track.mp4",
    "Most frequent tags",
    "portrait",
    "cat",
  ]) {
    if (!statsText.includes(expected)) {
      throw new Error(`expected stats page to include ${JSON.stringify(expected)}, got ${JSON.stringify(statsText)}`);
    }
  }
  // The pane refreshes itself while open: the stub bumps the embed queue's
  // pending count on every /api/stats fetch, so the rendered number must
  // change without a reload (meta/issues/081).
  const queuedBefore = await statsPane.evaluate((el) => {
    const match = (el.textContent || "").match(/(\d+) Waiting/);
    return match ? Number(match[1]) : -1;
  });
  if (queuedBefore < 0) {
    throw new Error("expected an embed queued count on the stats pane");
  }
  await page.waitForFunction(
    (before) => {
      const pane = document.querySelector("[data-stats-pane]");
      const match = (pane?.textContent || "").match(/(\d+) Waiting/);
      return match ? Number(match[1]) > before : false;
    },
    queuedBefore,
    { timeout: 10000 },
  );

  // Returning to library clears the stats pane and the view= URL param.
  await page.locator('button[aria-label="Library"]').click();
  await page.waitForFunction(
    () => !window.location.search.includes("view=stats"),
    {},
    { timeout: 5000 },
  );
  if ((await page.locator("[data-stats-pane]").count()) > 0) {
    throw new Error("expected library view not to render the stats pane after returning from stats");
  }
  // Polling must stop once the stats view is left (meta/issues/081).
  const statsServedAfterLeave = statsServed;
  await new Promise((resolve) => setTimeout(resolve, 3500));
  if (statsServed > statsServedAfterLeave) {
    throw new Error(
      `expected stats polling to stop after leaving the view, served ${statsServed - statsServedAfterLeave} more`,
    );
  }

  const imageOnlyStart = imagesRequests.length;
  await mediaSelect.selectOption("images");
  const imageOnlyDeadline = Date.now() + 5000;
  while (imagesRequests.length <= imageOnlyStart && Date.now() < imageOnlyDeadline) {
    await new Promise((r) => setTimeout(r, 50));
  }
  await page.waitForFunction(
    () => {
      const pins = Array.from(document.querySelectorAll("[data-pin]"));
      return pins.length > 0 && pins.every((pin) => pin.getAttribute("data-pin-media-type") === "image");
    },
    {},
    { timeout: 5000 },
  );
  const imageOnlyTypes = await page
    .locator("[data-pin]")
    .evaluateAll((pins) => pins.map((pin) => pin.getAttribute("data-pin-media-type")));
  if (imageOnlyTypes.length === 0 || imageOnlyTypes.some((type) => type !== "image")) {
    throw new Error(`expected image-only library pins, got ${JSON.stringify(imageOnlyTypes)}`);
  }

  const videoOnlyStart = videosRequests.length;
  await mediaSelect.selectOption("videos");
  const videoOnlyDeadline = Date.now() + 5000;
  while (videosRequests.length <= videoOnlyStart && Date.now() < videoOnlyDeadline) {
    await new Promise((r) => setTimeout(r, 50));
  }
  await page.waitForFunction(
    () => {
      const pins = Array.from(document.querySelectorAll("[data-pin]"));
      return pins.length > 0 && pins.every((pin) => pin.getAttribute("data-pin-media-type") === "video");
    },
    {},
    { timeout: 5000 },
  );
  const videoOnlyTypes = await page
    .locator("[data-pin]")
    .evaluateAll((pins) => pins.map((pin) => pin.getAttribute("data-pin-media-type")));
  if (videoOnlyTypes.length === 0 || videoOnlyTypes.some((type) => type !== "video")) {
    throw new Error(`expected video-only library pins, got ${JSON.stringify(videoOnlyTypes)}`);
  }
  const videoFeedActions = await page.locator('[data-pin-media-type="video"] [data-pin-action="feed"]').count();
  const videoPlayFallbacks = await page.locator('[data-pin-media-type="video"] [aria-label="Play video"]').count();
  if (videoFeedActions !== videoOnlyTypes.length || videoPlayFallbacks !== 0) {
    throw new Error(
      `expected every video pin to expose Feed, got feed=${videoFeedActions} play=${videoPlayFallbacks} videos=${videoOnlyTypes.length}`,
    );
  }

  // All six fixture videos were just displayed. Clear recent history and use a
  // known seed for this mixed-page check; All media need not mix every page.
  await page.evaluate(() => {
    localStorage.removeItem("atelier.library.recent.v1");
    const original = crypto.getRandomValues.bind(crypto);
    crypto.getRandomValues = array => {
      crypto.getRandomValues = original;
      array[0] = 12345;
      return array;
    };
  });
  const allMediaImageStart = imagesRequests.length;
  const allMediaVideoStart = videosRequests.length;
  await mediaSelect.selectOption("all");
  const allMediaDeadline = Date.now() + 5000;
  while (
    (imagesRequests.length <= allMediaImageStart || videosRequests.length <= allMediaVideoStart) &&
    Date.now() < allMediaDeadline
  ) {
    await new Promise((r) => setTimeout(r, 50));
  }
  await page.waitForFunction(
    () => {
      const types = new Set(
        Array.from(document.querySelectorAll("[data-pin]")).map((pin) => pin.getAttribute("data-pin-media-type")),
      );
      return types.has("image") && types.has("video");
    },
    {},
    { timeout: 5000 },
  );
  const allMediaTypes = await page
    .locator("[data-pin]")
    .evaluateAll((pins) => Array.from(new Set(pins.map((pin) => pin.getAttribute("data-pin-media-type")))));
  if (!allMediaTypes.includes("image") || !allMediaTypes.includes("video")) {
    throw new Error(`expected mixed image/video library pins, got ${JSON.stringify(allMediaTypes)}`);
  }

  const sortSelect = page.locator("[data-library-sort]");
  const initialSort = await sortSelect.inputValue();
  if (initialSort !== "random") {
    throw new Error(`expected library sort to default to random, got ${JSON.stringify(initialSort)}`);
  }
  const requestsBeforeNewestSort = imagesRequests.length;
  await sortSelect.selectOption("newest");
  const newestSortDeadline = Date.now() + 5000;
  while (imagesRequests.length <= requestsBeforeNewestSort && Date.now() < newestSortDeadline) {
    await new Promise((r) => setTimeout(r, 50));
  }
  const newestSortRequest = imagesRequests[imagesRequests.length - 1];
  if (newestSortRequest.offset !== 0 || newestSortRequest.order !== "newest" || newestSortRequest.seed) {
    throw new Error(`expected recently-added sort to request newest first page, got ${JSON.stringify(newestSortRequest)}`);
  }
  // "Date taken" asks the API for the captured order (meta/issues/109).
  const requestsBeforeCapturedSort = imagesRequests.length;
  await sortSelect.selectOption("captured");
  const capturedSortDeadline = Date.now() + 5000;
  while (imagesRequests.length <= requestsBeforeCapturedSort && Date.now() < capturedSortDeadline) {
    await new Promise((r) => setTimeout(r, 50));
  }
  const capturedSortRequest = imagesRequests[imagesRequests.length - 1];
  if (capturedSortRequest.offset !== 0 || capturedSortRequest.order !== "captured" || capturedSortRequest.seed) {
    throw new Error(`expected date-taken sort to request the captured order, got ${JSON.stringify(capturedSortRequest)}`);
  }
  const requestsBeforeRandomSort = imagesRequests.length;
  await sortSelect.selectOption("random");
  const randomSortDeadline = Date.now() + 5000;
  while (imagesRequests.length <= requestsBeforeRandomSort && Date.now() < randomSortDeadline) {
    await new Promise((r) => setTimeout(r, 50));
  }
  const randomSortRequest = imagesRequests[imagesRequests.length - 1];
  if (randomSortRequest.offset !== 0 || randomSortRequest.order !== "random" || !randomSortRequest.seed) {
    throw new Error(`expected random sort to request seeded random first page, got ${JSON.stringify(randomSortRequest)}`);
  }

  // 1b. Rail Feed launcher — starts from a random video.
  const baselineRailSimilarVideos = similarVideoRequests.length;
  const baselineRailVideos = videosRequests.length;
  await page.locator('button[aria-label^="Feed"]').click();
  await page.locator("[data-feed-overlay]").waitFor({ state: "visible", timeout: 5000 });
  await page.waitForFunction(
    () => {
      const overlay = document.querySelector("[data-feed-overlay]");
      const size = Number(overlay?.getAttribute("data-feed-queue-size") || 0);
      return size > 1;
    },
    {},
    { timeout: 5000 },
  );
  if (videosRequests.length <= baselineRailVideos) {
    throw new Error("expected Rail Feed click to request /api/videos");
  }
  const railFeedRequest = similarVideoRequests[baselineRailSimilarVideos];
  if (!railFeedRequest || railFeedRequest.videoId < 200 || railFeedRequest.videoId > 205) {
    throw new Error(
      `expected Rail Feed to seed one sample video, got ${JSON.stringify(railFeedRequest)}`,
    );
  }
  await page.keyboard.press("Escape");
  await page.locator("[data-feed-overlay]").waitFor({ state: "hidden", timeout: 5000 });

  // 1c. A transient similar-video fetch error must not present as true
  //     exhaustion. It should keep the Feed session open and expose a retry
  //     path that can fetch the first successful batch.
  similarVideoFailuresRemaining = 1;
  expectedFetchFailureConsoleMessages = 1;
  const baselineErroredFeedRequests = similarVideoRequests.length;
  await page.locator('button[aria-label^="Feed"]').click();
  await page.locator("[data-feed-overlay]").waitFor({ state: "visible", timeout: 5000 });
  await page.locator("[data-feed-error]").waitFor({ state: "visible", timeout: 5000 });
  const erroredFeedExhausted = await page.locator("[data-feed-overlay]").getAttribute("data-feed-exhausted");
  if (erroredFeedExhausted === "true") {
    throw new Error("expected transient Feed fetch error not to mark the feed exhausted");
  }
  if ((await page.locator("[data-feed-end]").count()) > 0) {
    throw new Error("expected transient Feed fetch error not to render the end-of-feed state");
  }
  if (similarVideoRequests.length !== baselineErroredFeedRequests + 1) {
    throw new Error(
      `expected one failing similar-videos request, got ${JSON.stringify(similarVideoRequests.slice(baselineErroredFeedRequests))}`,
    );
  }
  await page.locator("[data-feed-error-retry]").click();
  await page.waitForFunction(
    () => {
      const overlay = document.querySelector("[data-feed-overlay]");
      const size = Number(overlay?.getAttribute("data-feed-queue-size") || 0);
      return size > 1;
    },
    {},
    { timeout: 5000 },
  );
  if (similarVideoRequests.length < baselineErroredFeedRequests + 2) {
    throw new Error(
      `expected retry to issue another similar-videos request, got ${JSON.stringify(similarVideoRequests.slice(baselineErroredFeedRequests))}`,
    );
  }
  await page.keyboard.press("Escape");
  await page.locator("[data-feed-overlay]").waitFor({ state: "hidden", timeout: 5000 });

  // 1d. Keyboard and advance conflicts (meta/issues/101).
  //     - Initial focus lands on play/pause, so Space right after opening
  //       toggles playback instead of activating the focused close button.
  //     - "Next" at the tail while a lookahead fetch is in flight waits for
  //       that fetch and advances, instead of silently no-op'ing.
  await page.locator('button[aria-label^="Feed"]').click();
  await page.locator("[data-feed-overlay]").waitFor({ state: "visible", timeout: 5000 });
  await page.waitForFunction(
    () => Number(document.querySelector("[data-feed-overlay]")?.getAttribute("data-feed-queue-size") || 0) === 5,
    {},
    { timeout: 5000 },
  );
  const feedInitialFocus = await page.evaluate(() => {
    const el = document.activeElement;
    return el instanceof HTMLElement && el.hasAttribute("data-feed-title");
  });
  if (!feedInitialFocus) {
    throw new Error("expected Feed initial focus on the title");
  }
  await page.keyboard.press("Space");
  await page.waitForTimeout(150);
  if (!(await page.locator("[data-feed-overlay]").isVisible())) {
    throw new Error("expected Space right after opening the Feed to not close it");
  }
  similarVideoDelayMs = 1500;
  for (let step = 1; step <= 4; step += 1) {
    await page.keyboard.press("ArrowDown");
    await page.waitForFunction(
      (idx) => Number(document.querySelector("[data-feed-overlay]")?.getAttribute("data-feed-current-index") || 0) === idx,
      step,
      { timeout: 5000 },
    );
  }
  // At the tail (index 4 of 5) with the lookahead still in flight.
  await page.locator("[data-feed-next]").click();
  await page.waitForFunction(
    () => Number(document.querySelector("[data-feed-overlay]")?.getAttribute("data-feed-current-index") || 0) === 5,
    {},
    { timeout: 5000 },
  );
  similarVideoDelayMs = 0;
  await page.keyboard.press("Escape");
  await page.locator("[data-feed-overlay]").waitFor({ state: "hidden", timeout: 5000 });

  // 2. Search flow.
  await page.locator("#atelier-search").fill("warm portrait");
  const searchInputType = await page.locator("#atelier-search").getAttribute("type");
  if (searchInputType !== "text") {
    throw new Error(`expected Atelier search input to avoid the native browser clear button, got type=${JSON.stringify(searchInputType)}`);
  }
  const searchInputRole = await page.locator("#atelier-search").getAttribute("role");
  if (searchInputRole !== "searchbox") {
    throw new Error(`expected Atelier search input to preserve searchbox semantics, got role=${JSON.stringify(searchInputRole)}`);
  }
  const searchInputLabel = await page.locator("#atelier-search").getAttribute("aria-label");
  if (searchInputLabel !== "Search library") {
    throw new Error(`expected Atelier search input to have an accessible label, got aria-label=${JSON.stringify(searchInputLabel)}`);
  }
  const clearButtonCount = await page.locator('button[aria-label="Clear search"]').count();
  if (clearButtonCount !== 1) {
    throw new Error(`expected one custom clear search button, got ${clearButtonCount}`);
  }
  const valueAfterComposingEscape = await page.locator("#atelier-search").evaluate((input) => {
    const event = new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true });
    Object.defineProperty(event, "isComposing", { value: true });
    input.dispatchEvent(event);
    return input.value;
  });
  if (valueAfterComposingEscape !== "warm portrait") {
    throw new Error(`expected composing Escape to preserve search input, got ${JSON.stringify(valueAfterComposingEscape)}`);
  }
  await page.keyboard.press("Escape");
  await page.waitForFunction(
    () => window.location.search === "" && document.querySelector("#atelier-search")?.value === "",
    {},
    { timeout: 5000 },
  );
  const clearButtonCountAfterEscape = await page.locator('button[aria-label="Clear search"]').count();
  if (clearButtonCountAfterEscape !== 0) {
    throw new Error(`expected Escape to hide the clear search button, got ${clearButtonCountAfterEscape}`);
  }
  await page.locator("#atelier-search").fill("warm portrait");
  await page.locator('button[aria-label="Clear search"]').click();
  await page.waitForFunction(() => document.querySelector("#atelier-search")?.value === "", {}, { timeout: 5000 });
  const clearButtonCountAfterClick = await page.locator('button[aria-label="Clear search"]').count();
  if (clearButtonCountAfterClick !== 0) {
    throw new Error(`expected clicking clear to hide the clear search button, got ${clearButtonCountAfterClick}`);
  }
  await page.locator("#atelier-search").fill("warm portrait");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => /\?q=/.test(window.location.search), {}, { timeout: 5000 });
  await page.locator("[data-pin-match]").first().waitFor({ state: "visible", timeout: 5000 });
  await assertImageThumbnail(page, page.locator('[data-pin-key="image:1000"]'), sampleImages[0], requestedMedia);
  const searchHeadline = (await page.locator("h1").first().textContent() || "").trim();
  if (searchHeadline !== "warm portrait") {
    throw new Error(`expected search headline to mirror query, got ${JSON.stringify(searchHeadline)}`);
  }

  const visualTopRowMatches = await page.locator("[data-pin]").evaluateAll((pins) =>
    pins
      .map((pin) => {
        const rect = pin.getBoundingClientRect();
        const match = pin.querySelector("[data-pin-match]")?.textContent?.trim() || "";
        return { left: rect.left, top: rect.top, match };
      })
      .filter((pin) => pin.match)
      .sort((a, b) => a.top - b.top || a.left - b.left)
      .slice(0, 4)
      .map((pin) => pin.match),
  );
  const expectedTopRowMatches = ["Match 95/100", "Match 91/100", "Match 90/100", "Match 86/100"];
  if (JSON.stringify(visualTopRowMatches) !== JSON.stringify(expectedTopRowMatches)) {
    throw new Error(
      `expected visual top row to preserve search rank ${JSON.stringify(expectedTopRowMatches)}, got ${JSON.stringify(visualTopRowMatches)}`,
    );
  }

  await page.locator("#atelier-search").focus();
  await page.keyboard.press("Escape");
  await page.waitForFunction(
    () => window.location.search === "" && document.querySelector("#atelier-search")?.value === "",
    {},
    { timeout: 5000 },
  );
  const clearedSearchHeadline = (await page.locator("h1").first().textContent() || "").trim();
  if (clearedSearchHeadline !== "Library") {
    throw new Error(`expected Escape to return to library mode, got ${JSON.stringify(clearedSearchHeadline)}`);
  }
  await page.locator("#atelier-search").fill("warm portrait");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => /\?q=/.test(window.location.search), {}, { timeout: 5000 });
  await page.locator("[data-pin-match]").first().waitFor({ state: "visible", timeout: 5000 });

  // 2b. Feed flow — search results include video pins; clicking the Feed
  //     corner action on one opens the fullscreen overlay, kicks a
  //     /api/search/similar-videos fetch with the seed video_id, and
  //     responds to keyboard navigation + Escape close.
  const releaseFeedMedia = await holdFeedMedia(page);
  const feedPin = page.locator('[data-pin]:has([data-pin-action="feed"])').first();
  await feedPin.waitFor({ state: "visible", timeout: 5000 });
  const baselineSimilarVideos = similarVideoRequests.length;
  await clickPinAction(feedPin, "feed");
  await page.locator("[data-feed-overlay]").waitFor({ state: "visible", timeout: 5000 });

  await page.waitForFunction(
    (baseline) => {
      const overlay = document.querySelector("[data-feed-overlay]");
      const size = Number(overlay?.getAttribute("data-feed-queue-size") || 0);
      return size > 1; // seed + at least one similar candidate
    },
    baselineSimilarVideos,
    { timeout: 5000 },
  );

  if (similarVideoRequests.length <= baselineSimilarVideos) {
    throw new Error(
      `expected at least one /api/search/similar-videos request, got ${similarVideoRequests.length}`,
    );
  }
  const firstFeedRequest = similarVideoRequests[baselineSimilarVideos];
  if (!firstFeedRequest.videoId || firstFeedRequest.videoId < 200) {
    throw new Error(
      `expected similar-videos request to carry the seed video_id (>=200), got ${JSON.stringify(firstFeedRequest)}`,
    );
  }
  if (!firstFeedRequest.seenIds.includes(firstFeedRequest.videoId)) {
    throw new Error(
      `expected seen list to include the seed videoId, got ${JSON.stringify(firstFeedRequest)}`,
    );
  }
  if (firstFeedRequest.positiveImageIds.length !== 0 || firstFeedRequest.softNegativeImageIds.length !== 0) {
    throw new Error(
      `expected initial Feed request to have no vector feedback ids, got ${JSON.stringify(firstFeedRequest)}`,
    );
  }

  // Transport controls use directional glyphs and a stateful play/pause icon
  // (meta/issues/076).
  const prevIconName = await page.locator("[data-feed-prev] svg").getAttribute("data-icon");
  const nextIconName = await page.locator("[data-feed-next] svg").getAttribute("data-icon");
  if (prevIconName !== "chevron-up" || nextIconName !== "chevron-down") {
    throw new Error(`expected directional feed nav icons, got prev=${prevIconName} next=${nextIconName}`);
  }
  const pausedIconName = await page.locator("[data-feed-playpause] svg").getAttribute("data-icon");
  if (pausedIconName !== "play") {
    throw new Error(`expected play glyph while feed video is not playing, got ${pausedIconName}`);
  }

  // The progress bar is a scrubber with a time display: clicking the middle
  // seeks the active video to ~50% (meta/issues/089).
  await page.evaluate(() => {
    const video = document.querySelector('video[data-feed-current="true"]');
    if (!video) throw new Error("current Feed video missing");
    Object.defineProperty(video, "duration", { value: 10, configurable: true });
    // Explicit metadata success rather than an apparently usable 0:00 transport.
    video.dispatchEvent(new Event("loadedmetadata"));
  });
  const feedTimeText = (await page.locator("[data-feed-time]").textContent() || "").trim();
  if (!/\d+:\d{2}\s*\/\s*\d+:\d{2}/.test(feedTimeText)) {
    throw new Error(`expected an elapsed/total time display in the feed, got ${JSON.stringify(feedTimeText)}`);
  }
  const scrubberBox = await page.locator("[data-feed-scrubber]").boundingBox();
  if (!scrubberBox) throw new Error("feed scrubber missing");
  await page.mouse.click(scrubberBox.x + scrubberBox.width * 0.5, scrubberBox.y + scrubberBox.height / 2);
  const seekedTime = await page.evaluate(
    () => document.querySelector('video[data-feed-current="true"]')?.currentTime ?? -1,
  );
  if (seekedTime < 3.5 || seekedTime > 6.5) {
    throw new Error(`expected scrubber click at 50% to seek to ~5s of 10s, got ${seekedTime}`);
  }
  // Reset so the seed's later metrics stay neutral for the feedback checks.
  await page.evaluate(() => {
    const video = document.querySelector('video[data-feed-current="true"]');
    if (video) video.currentTime = 0;
  });

  // ArrowDown advances. Read the data-feed-current-index attr before/after.
  const overlayHandle = await page.locator("[data-feed-overlay]").elementHandle();
  if (!overlayHandle) throw new Error("feed overlay handle missing");
  const beforeIdx = Number(await overlayHandle.getAttribute("data-feed-current-index"));
  await page.keyboard.press("ArrowDown");
  await page.waitForFunction(
    (before) => {
      const overlay = document.querySelector("[data-feed-overlay]");
      const idx = Number(overlay?.getAttribute("data-feed-current-index") || 0);
      return idx === before + 1;
    },
    beforeIdx,
    { timeout: 5000 },
  );
  const firstCandidateSrc = await page.locator('video[data-feed-current="true"]').evaluate(async (video) => {
    // pause() queues its event. Wait before the synthetic play below, otherwise
    // a late native pause races and overwrites the simulated playing state.
    if (!video.paused) {
      await new Promise((resolve) => {
        video.addEventListener("pause", resolve, { once: true });
        video.pause();
      });
    }
    return video.getAttribute("src") || "";
  });
  if (!firstCandidateSrc.includes("/media/videos/clip-1")) {
    throw new Error(`expected first Feed advance to land on clip-1, got ${JSON.stringify(firstCandidateSrc)}`);
  }

  // pause() can reject the pending native play() while media is held. Recover
  // through the public Retry action with a successful play fixture before
  // asserting synthetic playing state; a play event alone is not recovery.
  await page.locator('video[data-feed-current="true"]').evaluate((video) => {
    video.play = () => Promise.resolve();
  });
  await page.locator("[data-feed-playback-retry]").click();

  // Synthetic playback events classify the current item as positive and should
  // affect only a later lookahead request, not the current/next queue entries.
  await page.evaluate(() => {
    const video = document.querySelector('video[data-feed-current="true"]');
    if (!video) throw new Error("current Feed video missing");
    Object.defineProperty(video, "duration", { value: 1, configurable: true });
    video.dispatchEvent(new Event("loadedmetadata"));
    video.currentTime = 0.9;
    video.dispatchEvent(new Event("play"));
  });
  // The play/pause glyph reflects playback state (meta/issues/076).
  await page.waitForFunction(
    () => document.querySelector("[data-feed-playpause] svg")?.getAttribute("data-icon") === "pause",
    {},
    { timeout: 5000 },
  );
  await page.keyboard.press("ArrowDown");
  await page.waitForFunction(
    () => Number(document.querySelector("[data-feed-overlay]")?.getAttribute("data-feed-current-index") || 0) === 2,
    {},
    { timeout: 5000 },
  );
  const rerankedBufferedSrc = await page.locator('video[data-feed-current="true"]').getAttribute("src");
  if (!rerankedBufferedSrc?.includes("/media/videos/clip-4")) {
    throw new Error(`expected buffered future queue to promote clip-4 after feedback, got ${JSON.stringify(rerankedBufferedSrc)}`);
  }
  const vectorFeedbackDeadline = Date.now() + 5000;
  while (similarVideoRequests.length <= baselineSimilarVideos + 1 && Date.now() < vectorFeedbackDeadline) {
    await new Promise((r) => setTimeout(r, 50));
  }
  const vectorFeedbackRequest = similarVideoRequests.slice(baselineSimilarVideos + 1).find((request) => request.positiveImageIds.length > 0);
  if (!vectorFeedbackRequest) {
    throw new Error(
      `expected a later Feed request to include positive_image_ids, got ${JSON.stringify(similarVideoRequests.slice(baselineSimilarVideos))}`,
    );
  }
  const expectedPositiveImageId = sampleVideos.find((video) => video.video_id !== firstFeedRequest.videoId)?.image_id;
  if (
    !expectedPositiveImageId ||
    vectorFeedbackRequest.positiveImageIds.length !== 1 ||
    !vectorFeedbackRequest.positiveImageIds.includes(expectedPositiveImageId) ||
    vectorFeedbackRequest.softNegativeImageIds.includes(expectedPositiveImageId)
  ) {
    throw new Error(
      `expected positive vector feedback for image ${expectedPositiveImageId} without cross-list overlap, got ${JSON.stringify(vectorFeedbackRequest)}`,
    );
  }
  await page.keyboard.press("Escape");
  await page.locator("[data-feed-overlay]").waitFor({ state: "hidden", timeout: 5000 });

  await releaseFeedMedia();

  // 3. Tag chip flow — clicks the "Tag · portrait" quick-row chip and
  //    expects to land on ?tag=portrait with no similarity badges (tag
  //    search results have search_source="tag" / distance=0).
  const searchBeforeTag = await page.evaluate(() => window.location.search);
  await page.getByRole("button", { name: "Browse tag portrait", exact: true }).click();
  await page.waitForFunction(
    () => /\?tag=portrait/.test(window.location.search),
    {},
    { timeout: 5000 },
  );
  await page.waitForFunction(
    () => document.querySelectorAll("[data-pin-match]").length === 0,
    {},
    { timeout: 5000 },
  );
  const tagHeadline = (await page.locator("h1").first().textContent() || "").trim();
  if (tagHeadline !== "portrait") {
    throw new Error(`expected tag headline, got ${JSON.stringify(tagHeadline)}`);
  }
  if (tagSearchRequests.length === 0 || tagSearchRequests[0].tags[0] !== "portrait") {
    throw new Error(`expected /api/search/tags request for "portrait", got ${JSON.stringify(tagSearchRequests)}`);
  }

  // 3a. Arrow keys and on-screen chevrons flip through the surrounding
  //     results without closing the lightbox (meta/issues/078). Tag results
  //     are deterministic and settled here, so navigate by index.
  await page.waitForFunction(
    () => document.querySelectorAll("[data-pin]").length >= 12,
    {},
    { timeout: 5000 },
  );
  await page.locator('[data-pin][data-pin-key="image:1000"] [data-pin-media]').click();
  await page.locator("[data-lightbox]").waitFor({ state: "visible", timeout: 5000 });
  const lightboxStartIndex = Number(
    await page.locator("[data-lightbox]").getAttribute("data-lightbox-index"),
  );
  await page.keyboard.press("ArrowRight");
  await page.waitForFunction(
    (start) =>
      Number(document.querySelector("[data-lightbox]")?.getAttribute("data-lightbox-index")) ===
      start + 1,
    lightboxStartIndex,
    { timeout: 5000 },
  );
  await page.locator("[data-lightbox-prev]").click();
  await page.waitForFunction(
    (start) =>
      Number(document.querySelector("[data-lightbox]")?.getAttribute("data-lightbox-index")) ===
      start,
    lightboxStartIndex,
    { timeout: 5000 },
  );
  if (await page.locator("[data-lightbox-next]").isDisabled()) {
    throw new Error("expected next control to be enabled mid-list");
  }
  for (let index = lightboxStartIndex; index > 0; index -= 1) {
    await page.locator("[data-lightbox-prev]").click();
    await page.waitForFunction(
      (expected) => Number(document.querySelector("[data-lightbox]")?.getAttribute("data-lightbox-index")) === expected,
      index - 1,
    );
  }
  assert(await page.locator("[data-lightbox-prev]").isDisabled(), "Previous is disabled on the first result");
  await page.keyboard.press("Escape");
  await page.locator("[data-lightbox]").waitFor({ state: "hidden", timeout: 5000 });

  // 3a'. Arrow keys on a focused <video controls> seek the video instead of
  //      flipping to the neighbouring pin (meta/issues/101).
  await page.locator('[data-pin][data-pin-key="video:200"] [data-pin-media]').click();
  await page.locator("[data-lightbox]").waitFor({ state: "visible", timeout: 5000 });
  const videoLightboxIndex = await page.locator("[data-lightbox]").getAttribute("data-lightbox-index");
  await page.locator("[data-lightbox] video").focus();
  await page.keyboard.press("ArrowRight");
  await page.waitForTimeout(200);
  if ((await page.locator("[data-lightbox]").getAttribute("data-lightbox-index")) !== videoLightboxIndex) {
    throw new Error("expected ArrowRight on a focused lightbox video to not navigate to the next pin");
  }
  await page.keyboard.press("Escape");
  await page.locator("[data-lightbox]").waitFor({ state: "hidden", timeout: 5000 });

  // 3b. In-app navigation creates history entries: Back returns to the view
  //     before the tag click instead of leaving the site, Forward restores
  //     the tag view (meta/issues/074).
  await page.goBack();
  await page.waitForFunction(
    (prev) => window.location.search === prev && window.location.port !== "",
    searchBeforeTag,
    { timeout: 5000 },
  );
  await page.goForward();
  await page.waitForFunction(
    () => /\?tag=portrait/.test(window.location.search),
    {},
    { timeout: 5000 },
  );
  const tagHeadlineAfterForward = (await page.locator("h1").first().textContent() || "").trim();
  if (tagHeadlineAfterForward !== "portrait") {
    throw new Error(`expected tag headline after history forward, got ${JSON.stringify(tagHeadlineAfterForward)}`);
  }

  // Reset to library before similar/lightbox/menu checks.
  await page.locator('button[data-rail-item="library"]').click();
  await page.waitForFunction(() => window.location.search === "", {}, { timeout: 5000 });
  await page.locator("[data-pin]").first().waitFor({ state: "visible", timeout: 5000 });

  // 4. Similar flow via the corner action. Trigger from a lower card to prove
  //    the new result set scrolls back to its first image.
  const similarSeedPin = page.locator("[data-pin]").nth(20);
  await similarSeedPin.scrollIntoViewIfNeeded();
  const scrollBeforeSimilar = await page.evaluate(() => window.scrollY);
  if (scrollBeforeSimilar < 100) {
    throw new Error(`expected test page to be scrolled before Similar, got ${scrollBeforeSimilar}`);
  }
  await similarSeedPin.hover();
  await clickPinAction(similarSeedPin, "similar");
  await page.waitForFunction(() => /\?similar=/.test(window.location.search), {}, { timeout: 5000 });
  await page.locator("[data-pin-anchor]").waitFor({ state: "visible", timeout: 5000 });
  await page.waitForFunction(
    () => {
      const firstPin = document.querySelector("[data-results-grid] [data-pin]");
      if (!firstPin) return false;
      const top = firstPin.getBoundingClientRect().top;
      return top >= 0 && top < Math.min(260, window.innerHeight * 0.4);
    },
    {},
    { timeout: 5000 },
  );
  const similarFirstIsAnchor = await page.locator("[data-pin]").first().getAttribute("data-pin-anchor");
  if (similarFirstIsAnchor !== "true") {
    throw new Error("expected similar search to keep the search image as the first anchored pin");
  }
  const anchorLabel = (await page.locator("[data-pin-anchor-label]").first().textContent() || "").trim();
  if (anchorLabel !== "Search image") {
    throw new Error(`expected clear similar-search anchor label, got ${JSON.stringify(anchorLabel)}`);
  }
  const similarHeadline = (await page.locator("h1").first().textContent() || "").trim();
  if (similarHeadline !== "Similar in your library") {
    throw new Error(`expected similar headline, got ${JSON.stringify(similarHeadline)}`);
  }

  // Back to library for lightbox / menu / load-more.
  await page.locator('button[data-rail-item="library"]').click();
  await page.waitForFunction(() => window.location.search === "", {}, { timeout: 5000 });
  await page.locator("[data-pin]").first().waitFor({ state: "visible", timeout: 5000 });

  // 5. Lightbox exposes full descriptions and clickable tags.
  await page.locator('[data-pin-media]').first().click();
  await page.locator("[data-lightbox]").waitFor({ state: "visible", timeout: 5000 });
  const lightboxDescription = (await page.locator("[data-lightbox-description]").textContent() || "").trim();
  if (!lightboxDescription.includes("Full generated annotation")) {
    throw new Error(`expected full generated annotation in lightbox, got ${JSON.stringify(lightboxDescription)}`);
  }
  const lightboxTag = (await page.locator("[data-lightbox-tag]").first().textContent() || "").trim();
  if (!lightboxTag) {
    throw new Error("expected at least one clickable lightbox tag");
  }

  await page.locator("[data-lightbox-tag]").first().click();
  await page.waitForFunction(
    (tag) => new URLSearchParams(window.location.search).getAll("tag").includes(tag),
    lightboxTag,
    { timeout: 5000 },
  );
  await page.locator("[data-lightbox]").waitFor({ state: "hidden", timeout: 5000 });
  const lightboxTagHeadline = (await page.locator("h1").first().textContent() || "").trim();
  if (lightboxTagHeadline !== lightboxTag) {
    throw new Error(`expected lightbox tag headline ${JSON.stringify(lightboxTag)}, got ${JSON.stringify(lightboxTagHeadline)}`);
  }

  // Back to library and keep the Escape-close path covered. Along the way,
  // dialogs must take focus, trap Tab, and restore focus to their opener on
  // close (meta/issues/086).
  await page.locator('button[data-rail-item="library"]').click();
  await page.waitForFunction(() => window.location.search === "", {}, { timeout: 5000 });
  // Wait for the full library page so the opener pin is not replaced by an
  // in-flight refetch while the dialog is open (focus must return to it).
  await page.waitForFunction(
    () => document.querySelectorAll("[data-pin]").length >= 40,
    {},
    { timeout: 5000 },
  );
  const focusOpener = page.locator("[data-pin-media]").first();
  await focusOpener.click();
  await page.locator("[data-lightbox]").waitFor({ state: "visible", timeout: 5000 });
  const focusInsideOnOpen = await page.evaluate(
    () => Boolean(document.querySelector("[data-lightbox]")?.contains(document.activeElement)),
  );
  if (!focusInsideOnOpen) {
    throw new Error("expected focus to move into the details panel on open");
  }
  // On desktop the panel is docked and not modal, so Tab may leave it; the
  // phone sheet's focus trap is covered in atelier_details_panel_test.mjs.
  await page.keyboard.press("Escape");
  await page.locator("[data-lightbox]").waitFor({ state: "hidden", timeout: 5000 });
  const focusRestored = await focusOpener.evaluate((opener) => opener === document.activeElement);
  if (!focusRestored) {
    throw new Error("expected focus to return to the opening pin after the lightbox closes");
  }

  // 5b. Mobile lightbox layout — on a phone-sized viewport the description
  //     must stay inside the modal card and must not render on top of the
  //     media. The image must also be visually contained within the dark
  //     media cell, not overflowing into the description area.
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('button[data-rail-item="library"]').click();
  await page.waitForFunction(() => window.location.search === "", {}, { timeout: 5000 });
  // 5b*. Mobile chrome stays compact: the quick-row keeps to a single
  //      scrollable line and the first pin starts within the top third of
  //      the viewport (meta/issues/077).
  await page.getByRole("button", { name: "Browse tags", exact: true }).click();
  const mobileQuickRowHeight = await page
    .locator('nav[aria-label="Browse tags"]')
    .evaluate((el) => el.getBoundingClientRect().height);
  if (mobileQuickRowHeight > 60) {
    throw new Error(`expected a single-line mobile quick-row, got height ${mobileQuickRowHeight}px`);
  }
  await page.getByRole("button", { name: "Browse tags", exact: true }).click();
  // Measure the chrome via the static results-section offset; pin positions
  // churn while the masonry re-measures and would make this flaky.
  const resultsTop = await page.evaluate(() => {
    const el = document.querySelector("[data-results]");
    return el ? el.getBoundingClientRect().top + window.scrollY : Infinity;
  });
  if (resultsTop > 844 / 3) {
    throw new Error(`expected results to start within the top third of a phone viewport, got top ${resultsTop}px`);
  }

  // image:1000 carries the deliberately long title. Use a stable search
  // scope for this named fixture rather than assuming it is in the shuffle.
  await page.goto(`${baseURL}/?q=cat`, { waitUntil: "networkidle" });
  await page.locator('[data-pin][data-pin-key="image:1000"]').waitFor({ state: "attached", timeout: 5000 });
  await page.locator('[data-pin][data-pin-key="image:1000"] [data-pin-media]').click();
  await page.locator("[data-lightbox]").waitFor({ state: "visible", timeout: 5000 });
  const lightboxMetrics = await page.evaluate(() => {
    const lightbox = document.querySelector("[data-lightbox]");
    const card = lightbox?.querySelector(":scope > div");
    const description = document.querySelector("[data-lightbox-description]");
    const media = lightbox?.querySelector("img, video");
    if (!lightbox || !card || !description || !media) {
      throw new Error("lightbox structure missing required nodes");
    }
    const cardRect = card.getBoundingClientRect();
    const descRect = description.getBoundingClientRect();
    const mediaRect = media.getBoundingClientRect();
    return {
      card: { top: cardRect.top, bottom: cardRect.bottom, left: cardRect.left, right: cardRect.right },
      desc: { top: descRect.top, bottom: descRect.bottom, left: descRect.left, right: descRect.right },
      media: { top: mediaRect.top, bottom: mediaRect.bottom, left: mediaRect.left, right: mediaRect.right },
    };
  });
  if (lightboxMetrics.desc.top < lightboxMetrics.card.top - 1) {
    throw new Error(
      `mobile lightbox: description extends above modal card (desc top ${lightboxMetrics.desc.top}, card top ${lightboxMetrics.card.top})`,
    );
  }
  if (lightboxMetrics.desc.bottom > lightboxMetrics.card.bottom + 1) {
    throw new Error(
      `mobile lightbox: description extends below modal card (desc bottom ${lightboxMetrics.desc.bottom}, card bottom ${lightboxMetrics.card.bottom})`,
    );
  }
  if (lightboxMetrics.desc.left < lightboxMetrics.card.left - 1 || lightboxMetrics.desc.right > lightboxMetrics.card.right + 1) {
    throw new Error(
      `mobile lightbox: description extends outside modal card horizontally (desc ${JSON.stringify(lightboxMetrics.desc)}, card ${JSON.stringify(lightboxMetrics.card)})`,
    );
  }
  if (lightboxMetrics.media.bottom > lightboxMetrics.desc.top + 1) {
    throw new Error(
      `mobile lightbox: media overlaps description (media bottom ${lightboxMetrics.media.bottom}, desc top ${lightboxMetrics.desc.top})`,
    );
  }
  // 5b'. Sentence-length derived titles must not balloon into a huge
  //      multi-line headline on phones (meta/issues/091).
  const titleMetrics = await page.locator("[data-lightbox] h2").evaluate((el) => {
    const styles = getComputedStyle(el);
    return { height: el.clientHeight, lineHeight: parseFloat(styles.lineHeight) };
  });
  if (titleMetrics.height > titleMetrics.lineHeight * 3.5) {
    throw new Error(
      `mobile lightbox: title taller than 3 lines (${JSON.stringify(titleMetrics)})`,
    );
  }
  await page.keyboard.press("Escape");
  await page.locator("[data-lightbox]").waitFor({ state: "hidden", timeout: 5000 });
  // Reset the viewport for the remaining desktop checks.
  await page.setViewportSize({ width: 1280, height: 720 });
  await page.locator("[data-pin]").first().waitFor({ state: "visible", timeout: 5000 });

  // 5c. Desktop lightbox close button must not overlap the title even when
  //     the title wraps to multiple lines in the narrow description column.
  await page.locator('[data-pin-key="image:1000"] [data-pin-media]').click();
  await page.locator("[data-lightbox]").waitFor({ state: "visible", timeout: 5000 });
  const desktopOverlap = await page.evaluate(() => {
    const lightbox = document.querySelector("[data-lightbox]");
    const card = lightbox?.querySelector(":scope > div");
    const closeBtn = lightbox?.querySelector('button[aria-label="Close"]');
    const heading = card?.querySelector("h2");
    if (!lightbox || !card || !closeBtn || !heading) {
      throw new Error("desktop lightbox: missing required nodes");
    }
    const closeRect = closeBtn.getBoundingClientRect();
    // Use Range.getClientRects() so we measure the actual rendered text glyphs
    // across every wrapped line, not the heading's full padded box.
    const range = document.createRange();
    range.selectNodeContents(heading);
    const lineRects = Array.from(range.getClientRects());
    if (lineRects.length === 0) {
      throw new Error("desktop lightbox: heading produced no client rects");
    }
    const textLeft = Math.min(...lineRects.map((r) => r.left));
    const textRight = Math.max(...lineRects.map((r) => r.right));
    const textTop = Math.min(...lineRects.map((r) => r.top));
    const textBottom = Math.max(...lineRects.map((r) => r.bottom));
    // The close button is positioned in the modal's top-right corner and the
    // title text must never run underneath it.
    const horizontallyOverlapping = closeRect.left < textRight && closeRect.right > textLeft;
    const verticallyOverlapping = closeRect.top < textBottom && closeRect.bottom > textTop;
    return {
      close: { left: closeRect.left, right: closeRect.right, top: closeRect.top, bottom: closeRect.bottom },
      text: { left: textLeft, right: textRight, top: textTop, bottom: textBottom },
      horizontallyOverlapping,
      verticallyOverlapping,
      lineCount: lineRects.length,
    };
  });
  if (desktopOverlap.horizontallyOverlapping && desktopOverlap.verticallyOverlapping) {
    throw new Error(
      `desktop lightbox: close button overlaps wrapped title (close ${JSON.stringify(desktopOverlap.close)}, text ${JSON.stringify(desktopOverlap.text)}, lines ${desktopOverlap.lineCount})`,
    );
  }
  if (desktopOverlap.overlapsHorizontally) {
    throw new Error(
      `desktop lightbox: close button overlaps wrapped title (close ${JSON.stringify(desktopOverlap.close)}, heading ${JSON.stringify(desktopOverlap.heading)})`,
    );
  }
  await page.keyboard.press("Escape");
  await page.locator("[data-lightbox]").waitFor({ state: "hidden", timeout: 5000 });

  // Use a stable search scope for the named media action checks, not the
  // shuffled library's first page. Keep image 1000/1001 for later checks.
  await page.goto(`${baseURL}/?q=actions`, { waitUntil: "networkidle" });

  // 6. Pin overflow menu — Re-annotate hits the API; Delete drops the pin.
  const targetPin = page.locator('[data-pin-key="image:1009"]');
  const beforeFirst = await targetPin.evaluate((el) => el.getAttribute("data-pin-anchor"));
  if (beforeFirst === "true") {
    throw new Error("smoke test assumed first library pin is not an anchor");
  }
  const initialCount = await page.locator("[data-pin]").count();

  // 6a. Clicking outside an open overflow menu closes it (meta/issues/083).
  await targetPin.hover();
  await targetPin.locator('[data-pin-action="more"]').click();
  await targetPin.locator('[data-pin-menu="reannotate"]').waitFor({ state: "visible", timeout: 5000 });
  await page.locator("h1").first().click({ position: { x: 4, y: 4 } });
  await page.waitForFunction(
    () => !document.querySelector("[data-pin] details[open]"),
    {},
    { timeout: 5000 },
  );

  await targetPin.hover();
  await targetPin.locator('[data-pin-action="more"]').click();
  await targetPin.locator('[data-pin-menu="reannotate"]').click();
  // Wait for the in-flight POST to settle so menu items become enabled
  // again before the next interaction.
  const reannotateDeadline = Date.now() + 5000;
  while (reannotateCount !== 1 && Date.now() < reannotateDeadline) {
    await new Promise((r) => setTimeout(r, 50));
  }
  if (reannotateCount !== 1) {
    throw new Error(`expected one re-annotate POST, got ${reannotateCount}`);
  }
  await page.waitForFunction(
    () =>
      Array.from(document.querySelectorAll("[data-pin-menu]")).every(
        (el) => !el.disabled,
      ),
    {},
    { timeout: 5000 },
  );

  // Delete asks via the in-app confirmation dialog, not window.confirm
  // (meta/issues/090). Cancel leaves the pin untouched...
  const targetKey = await targetPin.getAttribute("data-pin-key");
  const targetPin2 = page.locator(`[data-pin-key="${targetKey}"]`);
  await targetPin2.hover();
  await targetPin2.locator('[data-pin-action="more"]').click();
  await targetPin2.locator('[data-pin-menu="delete"]').click();
  await page.locator("[data-confirm-dialog]").waitFor({ state: "visible", timeout: 5000 });
  await page.locator("[data-confirm-cancel]").click();
  await page.locator("[data-confirm-dialog]").waitFor({ state: "hidden", timeout: 5000 });
  if ((await page.locator("[data-pin]").count()) !== initialCount) {
    throw new Error("expected cancelling the delete dialog to keep the pin");
  }
  if (deleteCount !== 0) {
    throw new Error(`expected no DELETE after cancel, got ${deleteCount}`);
  }
  // ...and confirming removes it.
  await targetPin2.hover();
  await targetPin2.locator('[data-pin-action="more"]').click();
  await targetPin2.locator('[data-pin-menu="delete"]').click();
  await page.locator("[data-confirm-dialog]").waitFor({ state: "visible", timeout: 5000 });
  const refreshedCards = page.waitForResponse((response) => response.url().includes("/api/search/text?") && response.request().method() === "GET");
  await page.locator("[data-confirm-accept]").click();
  await refreshedCards;
  await targetPin2.waitFor({ state: "detached", timeout: 5000 });
  await page.waitForFunction((n) => document.querySelectorAll("[data-pin]").length === n, searchResults().length);
  assert(deletedImageIds.has(Number(targetKey.split(":")[1])), "card Delete must remove the actual server record");
  if (deleteCount !== 1) {
    throw new Error(`expected one DELETE, got ${deleteCount}`);
  }

  // 6b. The lightbox exposes the same media actions as the card menu
  //     (meta/issues/084): NSFW toggle reflects on the card, re-annotate
  //     posts, delete confirms and removes the pin.
  await page.locator('[data-pin][data-pin-key="image:1002"]').waitFor({ state: "attached", timeout: 5000 });
  await page.locator('[data-pin][data-pin-key="image:1002"] [data-pin-media]').click();
  await page.locator("[data-lightbox]").waitFor({ state: "visible", timeout: 5000 });
  await page.locator("[data-lightbox-more]").click();
  const nsfwBefore = nsfwToggleCount;
  await page.locator('[data-lightbox-action="nsfw"]').click();
  const nsfwDeadline = Date.now() + 5000;
  while (nsfwToggleCount !== nsfwBefore + 1 && Date.now() < nsfwDeadline) {
    await new Promise((r) => setTimeout(r, 50));
  }
  if (nsfwToggleCount !== nsfwBefore + 1) {
    throw new Error(`expected lightbox NSFW toggle to POST, got ${nsfwToggleCount - nsfwBefore}`);
  }
  const reannotateBefore = reannotateCount;
  await page.locator('[data-lightbox-action="reannotate"]').click();
  const reannotateDeadline2 = Date.now() + 5000;
  while (reannotateCount !== reannotateBefore + 1 && Date.now() < reannotateDeadline2) {
    await new Promise((r) => setTimeout(r, 50));
  }
  if (reannotateCount !== reannotateBefore + 1) {
    throw new Error(`expected lightbox re-annotate to POST, got ${reannotateCount - reannotateBefore}`);
  }
  await page.keyboard.press("Escape"); // More
  await page.keyboard.press("Escape");
  await page.locator("[data-lightbox]").waitFor({ state: "hidden", timeout: 5000 });
  const cardNSFW = await page
    .locator('[data-pin][data-pin-key="image:1002"]')
    .getAttribute("data-pin-nsfw");
  if (cardNSFW !== "true") {
    throw new Error("expected the lightbox NSFW flag to reflect on the underlying card");
  }
  const lightboxDeleteKey = "image:1003";
  await page.locator('[data-pin][data-pin-key="image:1003"] [data-pin-media]').click();
  await page.locator("[data-lightbox]").waitFor({ state: "visible", timeout: 5000 });
  await page.locator("[data-lightbox-more]").click();
  await page.locator('[data-lightbox-action="delete"]').click();
  await page.locator("[data-confirm-dialog]").waitFor({ state: "visible", timeout: 5000 });
  const refreshedLightboxCards = page.waitForResponse((response) => response.url().includes("/api/search/text?") && response.request().method() === "GET");
  await page.locator("[data-confirm-accept]").click();
  await page.locator("[data-lightbox]").waitFor({ state: "hidden", timeout: 5000 });
  await refreshedLightboxCards;
  await page.locator(`[data-pin-key="${lightboxDeleteKey}"]`).waitFor({ state: "detached", timeout: 5000 });
  await page.waitForFunction((n) => document.querySelectorAll("[data-pin]").length === n, searchResults().length);
  assert(deletedImageIds.has(1003), "lightbox Delete must remove the server record");
  if (deleteCount !== 2) {
    throw new Error(`expected a second DELETE from the lightbox, got ${deleteCount}`);
  }

  // 6c. NSFW state is shared between the card and the lightbox
  //     (meta/issues/096): flag from the card menu, the lightbox shows the
  //     flagged state, unflag from the lightbox, the card follows.
  const sharedPin = page.locator('[data-pin][data-pin-key="image:1005"]');
  await sharedPin.hover();
  await sharedPin.locator('[data-pin-action="more"]').click();
  const nsfwBeforeCard = nsfwToggleCount;
  await sharedPin.locator('[data-pin-menu="nsfw"]').click();
  await page.waitForFunction(
    () => document.querySelector('[data-pin][data-pin-key="image:1005"]')?.getAttribute("data-pin-nsfw") === "true",
    {},
    { timeout: 5000 },
  );
  await sharedPin.locator("[data-pin-media]").click();
  await page.locator("[data-lightbox]").waitFor({ state: "visible", timeout: 5000 });
  await page.locator("[data-lightbox-more]").click();
  const lightboxNsfwLabel = (await page.locator('[data-lightbox-action="nsfw"]').textContent() || "").trim();
  if (lightboxNsfwLabel !== "Unflag NSFW") {
    throw new Error(`expected the lightbox to show the card's NSFW flag, got ${JSON.stringify(lightboxNsfwLabel)}`);
  }
  await page.locator('[data-lightbox-action="nsfw"]').click();
  await page.waitForFunction(
    () => document.querySelector('[data-pin][data-pin-key="image:1005"]')?.getAttribute("data-pin-nsfw") !== "true",
    {},
    { timeout: 5000 },
  );
  if (nsfwToggleCount !== nsfwBeforeCard + 2) {
    throw new Error(`expected two NSFW toggle POSTs (card, then lightbox), got ${nsfwToggleCount - nsfwBeforeCard}`);
  }
  await page.keyboard.press("Escape"); // More
  await page.keyboard.press("Escape");
  await page.locator("[data-lightbox]").waitFor({ state: "hidden", timeout: 5000 });

  // 6d. Manual title and tag editing in the lightbox (meta/issues/110):
  //     the PATCH carries the full tag list, the chips update, and the edit
  //     survives a reload because the stub keeps the record.
  await page.locator('[data-pin][data-pin-key="image:1006"] [data-pin-media]').click();
  await page.locator("[data-lightbox]").waitFor({ state: "visible", timeout: 5000 });
  await page.locator('[data-lightbox-action="edit"]').click();
  await page.locator("[data-lightbox-title-input]").fill("Handpicked title");
  await page.locator('[data-lightbox-tag-remove="cat"]').click();
  await page.locator("[data-lightbox-tag-input]").fill("handpicked");
  await page.keyboard.press("Enter");
  await page.locator('[data-lightbox-draft-tag="handpicked"]').waitFor({ state: "visible", timeout: 5000 });
  await page.locator("[data-lightbox-edit-save]").click();
  await page.locator("[data-lightbox-edit-save]").waitFor({ state: "hidden", timeout: 5000 });
  const editPatch = metadataPatches.find((entry) => entry.imageId === 1006);
  if (!editPatch || editPatch.patch.title !== "Handpicked title" || !Array.isArray(editPatch.patch.tags)) {
    throw new Error(`expected a PATCH with title and tags for image 1006, got ${JSON.stringify(metadataPatches)}`);
  }
  if (editPatch.patch.tags.includes("cat") || !editPatch.patch.tags.includes("handpicked")) {
    throw new Error(`expected the PATCH tag list to drop "cat" and add "handpicked", got ${JSON.stringify(editPatch.patch.tags)}`);
  }
  const savedTags = await page.locator("[data-lightbox-tag]").evaluateAll((nodes) => nodes.map((n) => (n.textContent || "").trim()));
  if (!savedTags.includes("handpicked") || savedTags.includes("cat")) {
    throw new Error(`expected saved chips to reflect the edit, got ${JSON.stringify(savedTags)}`);
  }
  const savedTitle = (await page.locator("[data-lightbox] h2").first().textContent() || "").trim();
  if (savedTitle !== "Handpicked title") {
    throw new Error(`expected the saved title in the lightbox, got ${JSON.stringify(savedTitle)}`);
  }
  await page.keyboard.press("Escape");
  await page.locator("[data-lightbox]").waitFor({ state: "hidden", timeout: 5000 });
  await page.reload({ waitUntil: "networkidle" });
  await page.locator('[data-pin][data-pin-key="image:1006"]').waitFor({ state: "attached", timeout: 5000 });
  const reloadedTitle = (await page.locator('[data-pin][data-pin-key="image:1006"] [data-pin-media]').getAttribute("title") || "").trim();
  if (reloadedTitle !== "Handpicked title") {
    throw new Error(`expected the edited title after reload, got ${JSON.stringify(reloadedTitle)}`);
  }

  // 6f. Annotation progress on cards updates live (meta/issues/121): the
  //     queued badge turns into "Annotating…", then the card title and tags
  //     refresh in place once the status poll reports new text.
  // Poll fast only for this step; the default 3s cadence would otherwise
  //     keep the network from ever going idle for later waits.
  await page.evaluate(() => {
    window.__imgsearchAnnotationPollMs = 200;
  });
  const liveCard = page.locator('[data-pin][data-pin-key="image:1007"]');
  await liveCard.waitFor({ state: "attached", timeout: 5000 });
  if ((await liveCard.locator("[data-pin-annotation]").getAttribute("data-pin-annotation")) !== "queued") {
    throw new Error("expected the queued badge from the list response");
  }
  annotationPhase = "annotating";
  await page.waitForFunction(
    () => document.querySelector('[data-pin][data-pin-key="image:1007"] [data-pin-annotation]')?.getAttribute("data-pin-annotation") === "annotating",
    {},
    { timeout: 10000 },
  );
  annotationPhase = "done";
  await page.waitForFunction(
    () => (document.querySelector('[data-pin][data-pin-key="image:1007"] [data-pin-media]')?.getAttribute("title") || "").trim() === "Freshly annotated cat",
    {},
    { timeout: 10000 },
  );
  await page.evaluate(() => {
    window.__imgsearchAnnotationPollMs = 30000;
  });
  if ((await liveCard.locator("[data-pin-annotation]").count()) !== 0) {
    throw new Error("expected no badge once the annotation is done");
  }
  if (statusPolls < 2) {
    throw new Error(`expected repeated status polls, got ${statusPolls}`);
  }

  // 6e. Manual cleanup previews and consolidates a selected keeper in one
  // request, never a loop of per-image DELETEs. Detailed mobile/conflict and
  // comparison regressions live in duplicates_ui_test.mjs.
  const deletesBeforeDuplicates = deleteCount;
  await page.locator('button[aria-label="Duplicates"]').click();
  await page.waitForURL(/view=duplicates/, { timeout: 5000 });
  await page.locator('[data-duplicate-group="1"]').waitFor({ state: "visible", timeout: 5000 });
  const firstDuplicate = page.locator("[data-duplicate-item]").first();
  const duplicateId = Number(await firstDuplicate.getAttribute("data-duplicate-item"));
  await assertImageThumbnail(page, firstDuplicate, sampleImages.find((image) => image.image_id === duplicateId), requestedMedia);
  await assertThumbnailFallback(page, '[data-duplicate-item="1013"]', requestedMedia);
  await page.getByRole("radio", { name: "Keep sample-11.jpg", exact: true }).check();
  await page.locator('[data-duplicate-group="1"] [data-duplicate-review]').click();
  await page.locator("[data-confirm-dialog]").waitFor({ state: "visible", timeout: 5000 });
  assert.match(await page.locator("[data-confirm-dialog]").innerText(), /files.*retained/i);
  await page.locator("[data-confirm-accept]").click();
  await page.waitForFunction(() => document.querySelectorAll("[data-duplicate-group]").length === 1, {}, { timeout: 5000 });
  await page.locator('[data-duplicate-group="0"] [data-duplicate-review]').click();
  await page.locator("[data-confirm-accept]").click();
  await page.locator("[data-duplicates-empty]").waitFor({ state: "visible", timeout: 5000 });
  assert.equal(deleteCount, deletesBeforeDuplicates, "duplicate cleanup must not use per-image DELETE");
  assert.deepEqual(consolidationRequests.filter(r => r.confirm).map(r => r.keeper_id), [1011, 1012]);
  assert.ok(consolidationRequests.filter(r => r.confirm).every(r => r.preview_token === "smoke-preview"));
  if (duplicateRequests.length === 0 || duplicateRequests[0].distance !== "4") {
    throw new Error(`expected the duplicates request to carry the default distance, got ${JSON.stringify(duplicateRequests)}`);
  }
  await page.locator('button[aria-label="Library"]').click();
  await page.waitForFunction(() => window.location.search === "", {}, { timeout: 5000 });
  await page.locator("[data-pin]").first().waitFor({ state: "visible", timeout: 5000 });

  // 7. Load more — ensure clicking it grows the masonry.
  const beforeLoadMore = await page.locator("[data-pin]").count();
  const libraryRequestBeforeLoadMore = imagesRequests[imagesRequests.length - 1];
  const videoRequestBeforeLoadMore = videosRequests[videosRequests.length - 1];
  await page.locator("[data-load-more]").click();
  await page.waitForFunction(
    (before) => document.querySelectorAll("[data-pin]").length > before,
    beforeLoadMore,
    { timeout: 5000 },
  );
  if (imagesRequests.length < 2 || videosRequests.length < 2) {
    throw new Error(`expected image and video requests after load-more, got images=${imagesRequests.length} videos=${videosRequests.length}`);
  }
  const lastRequest = imagesRequests[imagesRequests.length - 1];
  const lastVideoRequest = videosRequests[videosRequests.length - 1];
  if (lastRequest.offset !== 0 || lastVideoRequest.offset !== 0) {
    throw new Error(`expected mixed-media load-more to fetch from offset 0 for merging, got images=${JSON.stringify(lastRequest)} videos=${JSON.stringify(lastVideoRequest)}`);
  }
  if (lastRequest.limit <= libraryRequestBeforeLoadMore.limit || lastVideoRequest.limit <= videoRequestBeforeLoadMore.limit) {
    throw new Error(`expected mixed-media load-more to grow request limits, got images=${JSON.stringify(lastRequest)} videos=${JSON.stringify(lastVideoRequest)}`);
  }
  if (lastRequest.order !== "random" || lastRequest.seed !== libraryRequestBeforeLoadMore.seed || lastVideoRequest.order !== "random" || lastVideoRequest.seed !== videoRequestBeforeLoadMore.seed) {
    throw new Error(
      `expected load-more to keep seeded random order images=${JSON.stringify(libraryRequestBeforeLoadMore)} videos=${JSON.stringify(videoRequestBeforeLoadMore)}, got images=${JSON.stringify(lastRequest)} videos=${JSON.stringify(lastVideoRequest)}`,
    );
  }

  // 7a. Mode change after Load More must replace, not append. Regression
  //     coverage for meta/issues/056: clicking a tag chip after the user
  //     has already paged the library must reset the offset to 0 and
  //     replace the rendered pins instead of appending onto a stale
  //     library page.
  const pinsAfterLoadMore = await page.locator("[data-pin]").count();
  if (pinsAfterLoadMore <= PAGE_SIZE) {
    throw new Error(`expected Load More to grow past PAGE_SIZE, got ${pinsAfterLoadMore}`);
  }
  const tagSearchesBefore = tagSearchRequests.length;
  await page.getByRole("button", { name: "Browse tag portrait", exact: true }).click();
  await page.waitForFunction(
    () => /\?tag=portrait/.test(window.location.search),
    {},
    { timeout: 5000 },
  );
  if (tagSearchRequests.length <= tagSearchesBefore) {
    throw new Error(
      `expected /api/search/tags after mode switch, got ${tagSearchRequests.length} (was ${tagSearchesBefore})`,
    );
  }
  const tagAfterLoadMore = tagSearchRequests[tagSearchRequests.length - 1];
  if (tagAfterLoadMore.offset !== 0) {
    throw new Error(
      `expected tag search after Load More to reset offset to 0, got ${JSON.stringify(tagAfterLoadMore)}`,
    );
  }
  // Wait for the tag response to actually replace the rendered pins, not
  // just be issued. If the bug regresses, the count stays at the
  // post-Load-More number and this wait times out.
  await page.waitForFunction(
    (before) => document.querySelectorAll("[data-pin]").length < before,
    pinsAfterLoadMore,
    { timeout: 5000 },
  );
  const pinsAfterModeSwitch = await page.locator("[data-pin]").count();
  if (pinsAfterModeSwitch >= pinsAfterLoadMore) {
    throw new Error(
      `expected mode switch to replace pins, got ${pinsAfterModeSwitch} (>= ${pinsAfterLoadMore} from Load More)`,
    );
  }
  const tagHeadlineAfterSwitch = (await page.locator("h1").first().textContent() || "").trim();
  if (tagHeadlineAfterSwitch !== "portrait") {
    throw new Error(`expected tag headline after mode switch, got ${JSON.stringify(tagHeadlineAfterSwitch)}`);
  }
  // Return to library so the rest of the smoke flow (Upload, etc.) starts
  // from a clean offset.
  await page.locator('button[data-rail-item="library"]').click();
  await page.waitForFunction(() => window.location.search === "", {}, { timeout: 5000 });
  await page.waitForFunction(
    (pageSize) => {
      const pins = document.querySelectorAll("[data-pin]").length;
      return pins > 0 && pins <= pageSize;
    },
    PAGE_SIZE,
    { timeout: 5000 },
  );
  const pinsAfterReturn = await page.locator("[data-pin]").count();
  if (pinsAfterReturn > PAGE_SIZE) {
    throw new Error(`expected Library return to reset to a single page, got ${pinsAfterReturn} pins`);
  }

  // 7b. Upload flow — open modal via header trigger, attach two files, submit,
  //     verify per-file row states (created + duplicate), summary, and that
  //     the library re-fetches via the dataEpoch bump.
  const imagesRequestsBeforeUpload = imagesRequests.length;
  const libraryRequestBeforeUpload = imagesRequests[imagesRequests.length - 1];
  await page.locator('[data-upload-trigger]').first().click();
  await page.locator("[data-upload-modal]").waitFor({ state: "visible", timeout: 5000 });

  await page.locator("[data-upload-input]").setInputFiles([
    {
      name: "alpha.png",
      mimeType: "image/png",
      buffer: Buffer.from(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
        "base64",
      ),
    },
    {
      name: "beta.png",
      mimeType: "image/png",
      buffer: Buffer.from(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
        "base64",
      ),
    },
  ]);
  await page.waitForFunction(
    () => document.querySelectorAll("[data-upload-row]").length === 2,
    {},
    { timeout: 5000 },
  );

  await page.locator("[data-upload-submit]").click();
  await page.waitForFunction(
    () =>
      Array.from(document.querySelectorAll("[data-upload-row]")).every((row) => {
        const s = row.getAttribute("data-upload-state");
        return s === "created" || s === "duplicate" || s === "failed";
      }),
    {},
    { timeout: 5000 },
  );

  if (uploadRequests.length !== 1) {
    throw new Error(`expected one /api/upload request, got ${uploadRequests.length}`);
  }
  const sentNames = uploadRequests[0].filenames;
  if (sentNames.length !== 2 || sentNames[0] !== "alpha.png" || sentNames[1] !== "beta.png") {
    throw new Error(`unexpected upload filenames: ${JSON.stringify(sentNames)}`);
  }

  const states = await page
    .locator("[data-upload-row]")
    .evaluateAll((rows) => rows.map((r) => r.getAttribute("data-upload-state")));
  if (states[0] !== "created" || states[1] !== "duplicate") {
    throw new Error(`expected [created, duplicate] row states, got ${JSON.stringify(states)}`);
  }

  await page.locator("[data-upload-summary]").waitFor({ state: "visible", timeout: 2000 });

  // dataEpoch bump should have triggered a fresh /api/images call.
  if (imagesRequests.length <= imagesRequestsBeforeUpload) {
    throw new Error(
      `expected library to re-fetch after upload, /api/images count stayed at ${imagesRequests.length}`,
    );
  }
  const uploadRefreshRequest = imagesRequests[imagesRequests.length - 1];
  if (uploadRefreshRequest.offset !== 0 || uploadRefreshRequest.order !== "random" || !uploadRefreshRequest.seed) {
    throw new Error(
      `expected upload refresh after ${JSON.stringify(libraryRequestBeforeUpload)} to replace with seeded random first page, got ${JSON.stringify(uploadRefreshRequest)}`,
    );
  }
  await page.waitForFunction(
    () => document.querySelectorAll("[data-pin]").length <= 48,
    {},
    { timeout: 5000 },
  );
  const postUploadPinCount = await page.locator("[data-pin]").count();
  if (postUploadPinCount > 48) {
    throw new Error(`expected upload refresh to replace pins, got ${postUploadPinCount} rendered pins`);
  }

  await page.locator("[data-upload-close]").click();
  await page.locator("[data-upload-modal]").waitFor({ state: "hidden", timeout: 5000 });

  // 7c. A selection larger than one request goes out as sequential batches
  //     (meta/issues/upload-arbitrary-batches-and-folders.md): no 32-file
  //     ceiling, and every row still ends in a terminal state.
  const pngBuffer = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
    "base64",
  );
  const batchRequestsBefore = uploadRequests.length;
  await page.locator('[data-upload-trigger]').first().click();
  await page.locator("[data-upload-modal]").waitFor({ state: "visible", timeout: 5000 });
  await page.locator("[data-upload-input]").setInputFiles(
    Array.from({ length: 34 }, (_, i) => ({
      name: `batch-${String(i).padStart(2, "0")}.png`,
      mimeType: "image/png",
      buffer: pngBuffer,
    })),
  );
  await page.waitForFunction(
    () => document.querySelectorAll("[data-upload-row]").length === 34,
    {},
    { timeout: 10000 },
  );
  const oversizeNotice = await page.locator("[data-upload-error]").count();
  if (oversizeNotice !== 0) {
    throw new Error("expected a 34-file selection to be accepted without a size warning");
  }
  await page.locator("[data-upload-submit]").click();
  await page.waitForFunction(
    () =>
      Array.from(document.querySelectorAll("[data-upload-row]")).every((row) => {
        const s = row.getAttribute("data-upload-state");
        return s === "created" || s === "duplicate" || s === "failed";
      }),
    {},
    { timeout: 20000 },
  );
  const batchRequestSizes = uploadRequests.slice(batchRequestsBefore).map((r) => r.filenames.length);
  if (JSON.stringify(batchRequestSizes) !== JSON.stringify([8, 8, 8, 8, 2])) {
    throw new Error(`expected sequential batches [8,8,8,8,2], got ${JSON.stringify(batchRequestSizes)}`);
  }
  const batchSummary = (await page.locator("[data-upload-summary]").textContent()) || "";
  if (!/29 queued/.test(batchSummary) || !/5 already existed/.test(batchSummary) || !/0 failed/.test(batchSummary)) {
    throw new Error(`unexpected multi-request upload summary: ${JSON.stringify(batchSummary)}`);
  }
  const batchProgress = (await page.locator("[data-upload-progress]").textContent()) || "";
  if (!/34 files selected/.test(batchProgress)) {
    throw new Error(`expected the footer to report all 34 queued files, got ${JSON.stringify(batchProgress)}`);
  }
  await page.locator("[data-upload-close]").click();
  await page.locator("[data-upload-modal]").waitFor({ state: "hidden", timeout: 5000 });

  // 7d. Picking a folder enqueues its supported media with relative paths and
  //     sends only base names to the API.
  const folderRoot = await mkdtemp(join(tmpdir(), "imgsearch-upload-"));
  try {
    await mkdir(join(folderRoot, "trip", "day1"), { recursive: true });
    await mkdir(join(folderRoot, "trip", "day2"), { recursive: true });
    await writeFile(join(folderRoot, "trip", "day1", "alpha.png"), pngBuffer);
    await writeFile(join(folderRoot, "trip", "day2", "beta.png"), pngBuffer);
    await writeFile(join(folderRoot, "trip", "notes.txt"), "not media");

    const folderRequestsBefore = uploadRequests.length;
    await page.locator('[data-upload-trigger]').first().click();
    await page.locator("[data-upload-modal]").waitFor({ state: "visible", timeout: 5000 });
    await page.locator("[data-upload-folder-input]").setInputFiles(join(folderRoot, "trip"));
    await page.waitForFunction(
      () => document.querySelectorAll("[data-upload-row]").length === 2,
      {},
      { timeout: 10000 },
    );
    const folderPaths = await page
      .locator("[data-upload-row]")
      .evaluateAll((rows) => rows.map((row) => (row.querySelector("p")?.textContent || "").trim()));
    if (JSON.stringify(folderPaths) !== JSON.stringify(["trip/day1/alpha.png", "trip/day2/beta.png"])) {
      throw new Error(`expected folder-relative row paths, got ${JSON.stringify(folderPaths)}`);
    }
    const folderNotice = (await page.locator("[data-upload-notice]").textContent()) || "";
    if (!/1 unsupported file was skipped/.test(folderNotice)) {
      throw new Error(`expected unsupported folder files to be reported, got ${JSON.stringify(folderNotice)}`);
    }
    await page.locator("[data-upload-submit]").click();
    await page.waitForFunction(
      () =>
        Array.from(document.querySelectorAll("[data-upload-row]")).every((row) => {
          const s = row.getAttribute("data-upload-state");
          return s === "created" || s === "duplicate" || s === "failed";
        }),
      {},
      { timeout: 10000 },
    );
    const folderRequests = uploadRequests.slice(folderRequestsBefore);
    if (folderRequests.length !== 1) {
      throw new Error(`expected one folder upload request, got ${folderRequests.length}`);
    }
    if (JSON.stringify(folderRequests[0].filenames) !== JSON.stringify(["alpha.png", "beta.png"])) {
      throw new Error(
        `expected base names for folder uploads, got ${JSON.stringify(folderRequests[0].filenames)}`,
      );
    }
    await page.locator("[data-upload-close]").click();
    await page.locator("[data-upload-modal]").waitFor({ state: "hidden", timeout: 5000 });
  } finally {
    await rm(folderRoot, { recursive: true, force: true });
  }

  // 7e. Re-selecting a file whose row failed queues it again instead of
  //     reporting it as already present, and 7f cancels a run in flight.
  const retryRoot = await mkdtemp(join(tmpdir(), "imgsearch-upload-retry-"));
  try {
    const failingFile = join(retryRoot, "fail-1.png");
    await writeFile(failingFile, pngBuffer);
    await page.locator('[data-upload-trigger]').first().click();
    await page.locator("[data-upload-modal]").waitFor({ state: "visible", timeout: 5000 });
    await page.locator("[data-upload-input]").setInputFiles(failingFile);
    await page.waitForFunction(
      () => document.querySelectorAll("[data-upload-row]").length === 1,
      {},
      { timeout: 5000 },
    );
    await page.locator("[data-upload-submit]").click();
    await page.waitForFunction(
      () => document.querySelector("[data-upload-row]")?.getAttribute("data-upload-state") === "failed",
      {},
      { timeout: 10000 },
    );
    // Same file again: same path, size and mtime, so the failed row is revived.
    await page.locator("[data-upload-input]").setInputFiles(failingFile);
    await page.waitForFunction(
      () => document.querySelector("[data-upload-row]")?.getAttribute("data-upload-state") === "pending",
      {},
      { timeout: 5000 },
    );
    const retryNotice = (await page.locator("[data-upload-notice]").textContent()) || "";
    if (!/ready to retry/.test(retryNotice)) {
      throw new Error(`expected a failed row to be queued again, got ${JSON.stringify(retryNotice)}`);
    }

    // 7f. Cancelling mid-upload closes the dialog and drops the run.
    const slowFile = join(retryRoot, "slow-1.png");
    await writeFile(slowFile, pngBuffer);
    await page.locator("[data-upload-cancel]").click();
    await page.locator("[data-upload-modal]").waitFor({ state: "hidden", timeout: 5000 });
    await page.locator('[data-upload-trigger]').first().click();
    await page.locator("[data-upload-modal]").waitFor({ state: "visible", timeout: 5000 });
    await page.locator("[data-upload-input]").setInputFiles(slowFile);
    await page.waitForFunction(
      () => document.querySelectorAll("[data-upload-row]").length === 1,
      {},
      { timeout: 5000 },
    );
    const uploadsBeforeCancel = uploadRequests.length;
    await page.locator("[data-upload-submit]").click();
    await page.waitForFunction(
      () => document.querySelector("[data-upload-row]")?.getAttribute("data-upload-state") === "uploading",
      {},
      { timeout: 5000 },
    );
    await page.locator("[data-upload-close]").click();
    await page.locator("[data-upload-modal]").waitFor({ state: "hidden", timeout: 5000 });
    await page.locator('[data-upload-trigger]').first().click();
    await page.locator("[data-upload-modal]").waitFor({ state: "visible", timeout: 5000 });
    const rowsAfterCancel = await page.locator("[data-upload-row]").count();
    if (rowsAfterCancel !== 0) {
      throw new Error(`expected a cancelled run to leave an empty queue, got ${rowsAfterCancel} rows`);
    }
    // The dialog must be usable again (the run reset itself) and the cancelled
    // request must never have completed. The picker is disabled only while a
    // run is in flight, and the folder trigger is hidden then too.
    if (await page.locator("[data-upload-dropzone]").first().isDisabled()) {
      throw new Error("expected the dropzone to be enabled after cancelling");
    }
    if ((await page.locator("[data-upload-folder-trigger]").count()) === 0) {
      throw new Error("expected the folder trigger back after cancelling");
    }
    if ((await page.locator("[data-upload-summary]").count()) !== 0) {
      throw new Error("expected a cancelled run to report no summary");
    }
    await new Promise((resolve) => setTimeout(resolve, 1800));
    if (uploadRequests.length !== uploadsBeforeCancel) {
      throw new Error(
        `expected the cancelled request never to reach the API, got ${uploadRequests.length - uploadsBeforeCancel} extra request(s)`,
      );
    }
    await page.locator("[data-upload-close]").click();
    await page.locator("[data-upload-modal]").waitFor({ state: "hidden", timeout: 5000 });
  } finally {
    await rm(retryRoot, { recursive: true, force: true });
  }

  // 8. Rail "Library" returns to library mode and clears query.
  await page.locator('button[data-rail-item="library"]').click();
  await page.waitForFunction(() => window.location.search === "", {}, { timeout: 5000 });
  await page.locator("[data-pin]").first().waitFor({ state: "visible", timeout: 5000 });
  const libraryHeadline = (await page.locator("h1").first().textContent() || "").trim();
  if (libraryHeadline !== "Library") {
    throw new Error(`expected return to library mode, got ${JSON.stringify(libraryHeadline)}`);
  }

  // 8a. An empty search against an incompletely-embedded library explains
  //     that indexing is still running instead of a bare "No matches"
  //     (meta/issues/080). The stub stats report 72/162 embedded.
  await page.locator("#atelier-search").fill("tofu");
  await page.keyboard.press("Enter");
  await page.waitForFunction(
    () => /tofu/.test(window.location.search),
    {},
    { timeout: 5000 },
  );
  await page.locator("[data-results-empty]").waitFor({ state: "visible", timeout: 5000 });
  const emptyStateText = await page.locator("[data-results-empty]").textContent();
  if (!/still indexing/i.test(emptyStateText || "") || !/162/.test(emptyStateText || "")) {
    throw new Error(
      `expected empty search on a half-indexed library to mention indexing progress, got ${JSON.stringify(emptyStateText)}`,
    );
  }
  await page.locator('button[data-rail-item="library"]').click();
  await page.waitForFunction(() => window.location.search === "", {}, { timeout: 5000 });

  // 8b. Load More on an offset-paginated search de-duplicates pins by key
  //     (meta/issues/095): page 2 repeats the last hit of page 1, and the
  //     grid must render it once without a keyed-each crash.
  await page.locator("#atelier-search").fill("overlap");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => /overlap/.test(window.location.search), {}, { timeout: 5000 });
  await page.waitForFunction((n) => document.querySelectorAll("[data-pin]").length === n, PAGE_SIZE, { timeout: 5000 });
  await page.locator("[data-load-more]").click();
  await page.waitForFunction(
    (n) => document.querySelectorAll("[data-pin]").length === n,
    PAGE_SIZE + OVERLAP_PAGE_TWO_SIZE,
    { timeout: 5000 },
  );
  const overlapKeys = await page.locator("[data-pin]").evaluateAll((nodes) => nodes.map((n) => n.getAttribute("data-pin-key")));
  if (new Set(overlapKeys).size !== overlapKeys.length) {
    throw new Error(`expected unique pin keys after overlapping Load More, got ${overlapKeys.length} pins / ${new Set(overlapKeys).size} unique`);
  }
  await page.locator('button[data-rail-item="library"]').click();
  await page.waitForFunction(() => window.location.search === "", {}, { timeout: 5000 });

  // 8c. Pasting an image into the search bar runs a search-by-image
  //     (meta/issues/112): the file is POSTed, results replace the grid, the
  //     provenance line shows a preview, and no library item is created.
  await page.locator("#atelier-search").focus();
  await page.evaluate(() => {
    const png = Uint8Array.from(atob("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="), (c) => c.charCodeAt(0));
    const file = new File([png], "clipboard.png", { type: "image/png" });
    const transfer = new DataTransfer();
    transfer.items.add(file);
    const event = new ClipboardEvent("paste", { clipboardData: transfer, bubbles: true, cancelable: true });
    document.querySelector("#atelier-search")?.dispatchEvent(event);
  });
  await page.waitForFunction(() => /view=byimage/.test(window.location.search), {}, { timeout: 5000 });
  await page.locator("[data-query-image]").waitFor({ state: "visible", timeout: 5000 });
  await page.waitForFunction(() => document.querySelectorAll("[data-pin]").length === 5, {}, { timeout: 5000 });
  if (byImageRequests.length !== 1 || byImageRequests[0].bytes < 60) {
    throw new Error(`expected one by-image POST carrying the pasted file, got ${JSON.stringify(byImageRequests)}`);
  }
  await page.locator("[data-query-image-clear]").click();
  await page.waitForFunction(() => window.location.search === "", {}, { timeout: 5000 });
  await page.locator("[data-pin]").first().waitFor({ state: "visible", timeout: 5000 });

  // 9. View preferences persist across reloads via localStorage
  //    (meta/issues/085).
  await page.locator("[data-library-sort]").selectOption("newest");
  await page.locator("[data-library-media]").selectOption("videos");
  await page.locator("[data-nsfw-toggle]").check();
  await page.reload({ waitUntil: "networkidle" });
  const persistedSort = await page.locator("[data-library-sort]").inputValue();
  const persistedMedia = await page.locator("[data-library-media]").inputValue();
  const persistedNSFW = await page.locator("[data-nsfw-toggle]").isChecked();
  if (persistedSort !== "newest" || persistedMedia !== "videos" || !persistedNSFW) {
    throw new Error(
      `expected view preferences to survive a reload, got sort=${persistedSort} media=${persistedMedia} nsfw=${persistedNSFW}`,
    );
  }


  // 10. Settings page: remote backend flow, persistence, and re-annotate all
  //     (meta/issues/119).
  await page.locator('button[aria-label="Settings"]').click();
  await page.waitForURL(/view=settings/, { timeout: 5000 });
  const settingsPane = page.locator("[data-settings-pane]");
  await settingsPane.waitFor({ state: "visible", timeout: 5000 });
  const settingsCrumb = (await page.locator("header p").first().textContent() || "").trim();
  if (!settingsCrumb.includes("Settings")) {
    throw new Error(`expected settings breadcrumb, got ${JSON.stringify(settingsCrumb)}`);
  }
  const activeText = (await page.locator("[data-settings-active]").textContent()) || "";
  if (!/native · e4b/.test(activeText)) {
    throw new Error(`expected active native backend line, got ${JSON.stringify(activeText)}`);
  }
  if (!(await page.locator("[data-settings-save]").isDisabled())) {
    throw new Error("expected Save to be disabled without changes");
  }

  // Shared output limits: accessible groups/labels, unchanged defaults, and
  // independent draft state. Confirming reload discards in-memory drafts.
  const outputSection = page.getByRole("region", { name: "Output token limits", exact: true });
  await outputSection.waitFor({ state: "visible", timeout: 5000 });
  const outputGroups = [
    ["Images", "image", "image_retry"],
    ["Video frames", "video_frame", "video_frame_retry"],
    ["Video summaries", "video", "video_retry"],
  ];
  const outputInputs = new Map();
  for (const [name, first, retry] of outputGroups) {
    const group = outputSection.getByRole("group", { name, exact: true });
    outputInputs.set(first, group.getByRole("spinbutton", { name: "First attempt", exact: true }));
    outputInputs.set(retry, group.getByRole("spinbutton", { name: "Compact retry", exact: true }));
  }
  const checkOutputValues = async (expected) => {
    assert.equal(await outputSection.count(), 1, "one shared output section");
    assert.equal(await outputSection.getByRole("spinbutton").count(), 6);
    for (const [key, input] of outputInputs) {
      assert.ok(await input.isVisible(), `${key} must be visible for the selected backend`);
      assert.equal(await input.inputValue(), String(expected[key]), `${key} value`);
    }
  };
  const fillOutputValues = async (values) => {
    for (const [key, input] of outputInputs) await input.fill(String(values[key]));
  };
  await checkOutputValues(defaultOutputTokens);
  for (const [key, input] of outputInputs) {
    assert.equal(await input.getAttribute("min"), "64", `${key} minimum`);
    assert.equal(await input.getAttribute("max"), "32768", `${key} maximum`);
    assert.equal(await input.getAttribute("step"), "1", `${key} integer step`);
    assert.ok(await input.evaluate((el) => el.required), `${key} is required`);
    const putsBefore = settingsPuts.length;
    for (const invalid of ["", "63", "32769", "64.5"]) {
      await input.fill(invalid);
      assert.equal(await input.evaluate((el) => el.checkValidity()), false, `${key} rejects ${JSON.stringify(invalid)}`);
      await page.locator("[data-settings-dirty]").waitFor({ state: "visible" });
      await page.locator("[data-settings-save]").click();
      // Let any accidental request finish before checking that validation blocked it.
      await page.waitForLoadState("networkidle");
      assert.equal(settingsPuts.length, putsBefore, "invalid draft must not be sent");
      assert.equal(await input.inputValue(), invalid, "invalid draft must not silently reset");
    }
    await input.fill(String(defaultOutputTokens[key]));
    assert.ok(await page.locator("[data-settings-save]").isDisabled(), "reverting draft restores clean state");
  }
  const nativeOutputTokens = { image: 2048, image_retry: 768, video_frame: 448, video_frame_retry: 384, video: 1600, video_retry: 896 };
  await fillOutputValues(nativeOutputTokens);
  await page.locator("[data-settings-dirty]").waitFor({ state: "visible" });
  await page.locator("[data-settings-save]").click();
  await page.locator("[data-settings-save-notice]").waitFor({ state: "visible" });
  assert.deepEqual(settingsPuts.at(-1).annotation.output_tokens, nativeOutputTokens, "native save sends all six limits");
  assert.ok(await page.locator("[data-settings-save]").isDisabled(), "saved draft is clean");
  await fillOutputValues(defaultOutputTokens);
  await page.locator("[data-settings-dirty]").waitFor({ state: "visible" });
  page.once("dialog", async dialog => {
    assert.equal(dialog.type(), "beforeunload");
    await dialog.accept();
  });
  await page.reload({ waitUntil: "networkidle" });
  await outputSection.waitFor({ state: "visible" });
  await checkOutputValues(nativeOutputTokens);
  assert.ok(await page.locator("[data-settings-save]").isDisabled(), "reload discards unsaved limits");

  await page.locator('[data-settings-backend="openai"]').check();
  await checkOutputValues(nativeOutputTokens);
  const remoteOutputTokens = { image: 32768, image_retry: 64, video_frame: 640, video_frame_retry: 512, video: 2400, video_retry: 1280 };
  await fillOutputValues(remoteOutputTokens);
  for (const input of outputInputs.values()) assert.ok(await input.evaluate((el) => el.checkValidity()), "inclusive bounds are valid");
  await page.locator('[data-settings-backend="native"]').check();
  await checkOutputValues(remoteOutputTokens);
  await page.locator('[data-settings-backend="openai"]').check();
  const concurrencyInput = page.getByRole("spinbutton", { name: "Parallel annotations", exact: true });
  await concurrencyInput.fill("1");
  if (!/1 is serial, 2 allows two jobs to overlap/.test(await page.locator("#settings-concurrency-help").textContent() || "")) {
    throw new Error("expected settings to explain actual remote annotation parallelism");
  }
  await page.locator("[data-settings-base-url]").fill("http://good.example/v1/");
  await page.locator("[data-settings-api-key]").fill("sk-smoke");
  await page.locator("[data-settings-fetch-models]").click();
  await page.locator("[data-settings-models-count]").waitFor({ state: "visible", timeout: 5000 });
  const autoModel = await page.locator("[data-settings-model]").inputValue();
  if (autoModel !== "vision-a") {
    throw new Error(`expected first fetched model to fill the empty model field, got ${JSON.stringify(autoModel)}`);
  }
  await page.locator("[data-settings-test]").click();
  await page.locator("[data-settings-test-result]").waitFor({ state: "visible", timeout: 5000 });
  const testText = (await page.locator("[data-settings-test-result]").textContent()) || "";
  if (!/Connected/.test(testText)) {
    throw new Error(`expected successful connection test, got ${JSON.stringify(testText)}`);
  }
  await page.locator("[data-settings-dirty]").waitFor({ state: "visible", timeout: 2000 });
  await page.locator("[data-settings-save]").click();
  await page.locator("[data-settings-save-notice]").waitFor({ state: "visible", timeout: 5000 });
  const lastPut = settingsPuts[settingsPuts.length - 1];
  if (!lastPut || lastPut.annotation.backend !== "openai" || lastPut.annotation.openai.api_key !== "sk-smoke" || lastPut.annotation.openai.model !== "vision-a" || lastPut.annotation.openai.concurrency !== 1) {
    throw new Error(`unexpected settings PUT body ${JSON.stringify(lastPut)}`);
  }
  assert.deepEqual(lastPut.annotation.output_tokens, remoteOutputTokens, "remote save sends all six limits");
  const savedActive = (await page.locator("[data-settings-active]").textContent()) || "";
  if (!/remote · vision-a @ http:\/\/good.example\/v1/.test(savedActive)) {
    throw new Error(`expected active line to reflect the saved remote backend, got ${JSON.stringify(savedActive)}`);
  }

  // Persisted values survive a reload; the key is masked, not echoed.
  await page.reload({ waitUntil: "networkidle" });
  await page.locator("[data-settings-pane]").waitFor({ state: "visible", timeout: 5000 });
  if (!(await page.locator('[data-settings-backend="openai"]').isChecked())) {
    throw new Error("expected remote backend to stay selected after reload");
  }
  if ((await page.locator("[data-settings-base-url]").inputValue()) !== "http://good.example/v1") {
    throw new Error("expected base URL to persist after reload");
  }
  if ((await page.locator("[data-settings-api-key]").inputValue()) !== "") {
    throw new Error("api key input must not echo the stored key");
  }
  const keyPlaceholder = (await page.locator("[data-settings-api-key]").getAttribute("placeholder")) || "";
  if (!/Key is set/.test(keyPlaceholder)) {
    throw new Error(`expected placeholder to say the key is set, got ${JSON.stringify(keyPlaceholder)}`);
  }
  if ((await concurrencyInput.inputValue()) !== "1") {
    throw new Error("expected serial annotation limit to persist after reload");
  }
  await concurrencyInput.fill("2");
  await page.locator("[data-settings-save]").click();
  await page.locator("[data-settings-save-notice]").waitFor({ state: "visible", timeout: 5000 });
  if (settingsPuts.at(-1)?.annotation.openai.concurrency !== 2) {
    throw new Error("expected saving Parallel annotations = 2 to send the worker's actual concurrency setting");
  }
  await page.reload({ waitUntil: "networkidle" });
  await page.locator("[data-settings-pane]").waitFor({ state: "visible", timeout: 5000 });
  if ((await concurrencyInput.inputValue()) !== "2") {
    throw new Error("expected two parallel annotations to persist after reload");
  }
  await checkOutputValues(remoteOutputTokens);
  assert.deepEqual(settingsPuts.at(-1).annotation.output_tokens, remoteOutputTokens, "unrelated edits preserve output limits");
  // A failed probe is shown inline instead of thrown.
  await page.locator("[data-settings-base-url]").fill("http://bad.example/v1");
  await page.locator("[data-settings-test]").click();
  await page.locator("[data-settings-test-result]").waitFor({ state: "visible", timeout: 5000 });
  const failedTest = (await page.locator("[data-settings-test-result]").textContent()) || "";
  if (!/Failed: connection refused/.test(failedTest)) {
    throw new Error(`expected inline failure, got ${JSON.stringify(failedTest)}`);
  }

  // Re-annotate all asks for confirmation, then reports the queued counts.
  await page.locator("[data-settings-reannotate-all]").click();
  await page.locator("[data-confirm-dialog]").waitFor({ state: "visible", timeout: 5000 });
  await page.locator("[data-confirm-cancel]").click();
  if (reannotateAllCalls.length !== 0) {
    throw new Error("cancelling the dialog must not queue re-annotation");
  }
  await page.locator("[data-settings-reannotate-all]").click();
  await page.locator("[data-confirm-accept]").click();
  await page.locator("[data-settings-reannotate-notice]").waitFor({ state: "visible", timeout: 5000 });
  const reannotateText = (await page.locator("[data-settings-reannotate-notice]").textContent()) || "";
  if (!/144 images and 7 videos/.test(reannotateText) || reannotateAllCalls.length !== 1) {
    throw new Error(`unexpected re-annotate result ${JSON.stringify(reannotateText)} calls=${reannotateAllCalls.length}`);
  }

  await collectionUX07Checks(browser);
  await collectionChecks(browser);
  await lightboxChecks(browser, baseURL, sampleImages);
  await feedChecks(browser, baseURL, sampleVideos);
  console.log("atelier smoke checks passed");
}

async function collectionChecks(browser) {
  const page = await browser.newPage();
  page.setDefaultTimeout(5000);
  await page.addInitScript(() => {
    // Stub decoding, not Feed logic: the mock media server returns thumbnails.
    Object.defineProperty(HTMLMediaElement.prototype, "duration", { get() { return 10; } });
    Object.defineProperty(HTMLMediaElement.prototype, "error", { get() { return null; } });
    document.addEventListener("error", (event) => { if (event.target instanceof HTMLVideoElement) event.stopImmediatePropagation(); }, true);
    const paused = new WeakMap();
    Object.defineProperty(HTMLMediaElement.prototype, "paused", { get() { return paused.get(this) ?? true; } });
    HTMLMediaElement.prototype.play = function () { paused.set(this, false); this.dispatchEvent(new Event("play")); return Promise.resolve(); };
    HTMLMediaElement.prototype.pause = function () { paused.set(this, true); this.dispatchEvent(new Event("pause")); };
  });
  page.on("pageerror", (err) => { throw err; });
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  await page.goto(`${baseURL}/?view=collections`, { waitUntil: "networkidle" });
  const imagesBefore = imagesRequests.length, videosBefore = videosRequests.length;
  await page.reload({ waitUntil: "networkidle" });
  await page.locator("[data-collections-pane]").waitFor();
  assert(imagesRequests.length === imagesBefore && videosRequests.length === videosBefore, "management must not fetch library pages");
  await page.getByLabel("Collection name", { exact: true }).fill(" ");
  await page.getByRole("button", { name: "Create collection", exact: true }).click();
  await page.getByRole("alert").filter({ hasText: "1–100 characters" }).waitFor();
  await page.getByLabel("Collection name", { exact: true }).fill("  Favorites  ");
  collectionFailure = true;
  await page.getByRole("button", { name: "Create collection", exact: true }).click();
  await page.getByRole("alert").filter({ hasText: "Collection service unavailable" }).waitFor();
  assert(collections.length === 0, "failed create must not insert a collection");
  await page.getByRole("button", { name: "Create collection", exact: true }).click();
  await page.getByRole("button", { name: "Browse Favorites", exact: true }).waitFor();
  const id = collections[0].id;
  const openPicker = async (key) => {
    const pin = page.locator(`[data-pin-key="${key}"]`);
    await clickPinAction(pin, "save");
    await page.locator("[data-collection-picker]").waitFor();
  };
  await page.goto(`${baseURL}/?q=cat`, { waitUntil: "networkidle" });
  await openPicker("image:1001");
  await page.getByRole("checkbox", { name: "Favorites", exact: true }).click();
  await page.waitForFunction(() => document.querySelector('[data-collection-picker] [role="status"]')?.textContent?.includes("Saved"));
  await page.keyboard.press("Escape");
  await page.locator("[data-collection-picker]").waitFor({ state: "detached" });
  assert(await page.locator('[data-pin-key="image:1001"] [data-pin-action="save"]').evaluate((el) => el === document.activeElement), "picker restores card focus");
  // Lightbox uses the same picker; its navigation must not receive picker keys.
  await page.locator('[data-pin-key="video:200"] [data-pin-media]').click();
  await page.locator('[data-lightbox-action="save"]').click();
  await page.getByRole("checkbox", { name: "Favorites", exact: true }).click();
  await page.waitForFunction(() => document.querySelector('[data-collection-picker] [role="status"]')?.textContent?.includes("Saved"));
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Tab");
  assert(await page.locator("[data-collection-picker]").evaluate((el) => el.contains(document.activeElement)), "picker traps focus");
  for (const key of ["Tab", "Tab", "Tab", "Tab", "Shift+Tab", "Shift+Tab", "Shift+Tab", "Shift+Tab"]) {
    await page.keyboard.press(key);
    assert(await page.locator("[data-collection-picker]").evaluate((el) => el.contains(document.activeElement)), "picker keeps full Tab cycle isolated");
  }
  await page.keyboard.press("Escape");
  await page.locator('[data-lightbox-action="save"]').waitFor();
  assert(await page.locator('[data-lightbox-action="save"]').evaluate((el) => el === document.activeElement), "picker restores lightbox focus");
  await page.keyboard.press("Escape");
  assert(memberships.get(id).some((m) => m.kind === "video" && m.id === 200), "save must use video ID, not frame image ID");

  await page.goto(`${baseURL}/?view=collection&collection_id=${id}`, { waitUntil: "networkidle" });
  await page.reload({ waitUntil: "networkidle" });
  await page.locator('[data-pin-key="image:1001"]').waitFor();
  await page.locator('[data-pin-key="video:200"]').waitFor();
  assert(await page.locator("[data-pin]").count() === 2, "saved mixed collection survives reload");
  const deletesBefore = deleteCount;
  await openPicker("image:1001");
  await page.getByRole("checkbox", { name: "Favorites", exact: true }).click();
  await page.waitForFunction(() => document.querySelector('[data-collection-picker] [role="status"]')?.textContent?.includes("Removed"));
  await page.keyboard.press("Escape");
  await page.locator('[data-pin-key="image:1001"]').waitFor({ state: "detached" });
  await page.waitForFunction(() => document.querySelector("[data-results-meta]")?.textContent?.includes("1 result"));
  assert(deleteCount === deletesBefore, "removing membership must not delete originals");

  // Failures leave membership unchanged and permit retry.
  await openPicker("video:200");
  collectionFailure = true;
  await page.getByRole("checkbox", { name: "Favorites", exact: true }).click();
  await page.getByRole("alert").filter({ hasText: "Collection service unavailable" }).waitFor();
  assert(await page.getByRole("checkbox", { name: "Favorites", exact: true }).isChecked(), "failed removal must retain membership");
  assert((await page.locator('[data-collection-picker] [role="status"]').textContent()).trim() === "", "failed membership must not announce success");
  await page.keyboard.press("Escape");

  // Advanced Feed current item (not the original seed), isolated keys and playback.
  await page.goto(`${baseURL}/?q=cat`, { waitUntil: "networkidle" });
  await clickPinAction(page.locator('[data-pin-key="video:200"]'), "feed");
  await page.locator("[data-feed-next]:not([disabled])").click();
  await page.waitForFunction(() => document.querySelector("[data-feed-overlay]")?.getAttribute("data-feed-current-index") === "1");
  const currentSrc = await page.locator('[data-feed-slot="current"] video').getAttribute("src");
  const currentVideo = sampleVideos.find((v) => currentSrc?.endsWith(v.storage_path));
  assert(currentVideo && currentVideo.video_id !== 200, "Feed advanced to another target");
  await page.waitForFunction(() => !document.querySelector('[data-feed-slot="current"] video')?.paused);
  await page.locator("[data-feed-save]").click();
  await page.getByRole("checkbox", { name: "Favorites", exact: true }).click();
  await page.waitForFunction(() => document.querySelector('[data-collection-picker] [role="status"]')?.textContent?.includes("Saved"));
  await page.getByLabel("Collection name", { exact: true }).fill("keys");
  for (const key of ["ArrowDown", "ArrowUp", "ArrowRight", "k", " "]) await page.keyboard.press(key);
  await page.getByLabel("Collection name", { exact: true }).fill(" ");
  await page.keyboard.press("Enter");
  await page.getByRole("alert").filter({ hasText: "1–100 characters" }).waitFor();
  assert(await page.locator("[data-feed-overlay]").getAttribute("data-feed-current-index") === "1", "picker keys must not advance Feed");
  assert(await page.locator('[data-feed-slot="current"] video').evaluate((el) => el.paused), "Feed pauses under picker");
  await page.keyboard.press("Escape");
  await page.locator("[data-feed-overlay]").waitFor();
  assert(memberships.get(id).some((m) => m.kind === "video" && m.id === currentVideo.video_id), "Feed saves current video");
  await page.waitForFunction(() => !document.querySelector('[data-feed-slot="current"] video')?.paused);
  await page.locator("[data-feed-playpause]").click();
  await page.locator("[data-feed-save]").click();
  await page.getByLabel("Collection name", { exact: true }).waitFor();
  await page.keyboard.press("Escape");
  assert(await page.locator('[data-feed-slot="current"] video').evaluate((el) => el.paused), "closing picker must not resume already-paused Feed");
  await page.keyboard.press("Escape");

  await page.goto(`${baseURL}/?view=collections`, { waitUntil: "networkidle" });
  await page.getByRole("button", { name: "Manage Favorites", exact: true }).click();
  await page.getByRole("button", { name: "Rename Favorites", exact: true }).click();
  await page.getByLabel("New collection name", { exact: true }).waitFor();
  assert(await page.getByLabel("New collection name", { exact: true }).evaluate((el) => el === document.activeElement), "rename focuses name input");
  await page.getByRole("button", { name: "Cancel rename", exact: true }).click();
  assert(await page.getByRole("button", { name: "Manage Favorites", exact: true }).evaluate((el) => el === document.activeElement), "cancel rename restores disclosure focus");
  await page.getByRole("button", { name: "Manage Favorites", exact: true }).click();
  await page.getByRole("button", { name: "Rename Favorites", exact: true }).click();
  await page.getByLabel("New collection name", { exact: true }).fill("Keepers");
  collectionFailure = true;
  await page.getByRole("button", { name: "Save name", exact: true }).click();
  await page.getByRole("alert").filter({ hasText: "Collection service unavailable" }).waitFor();
  assert(collections.find((c) => c.id === id).name === "Favorites", "failed rename preserves old name");
  await page.getByRole("button", { name: "Save name", exact: true }).click();
  await page.getByRole("button", { name: "Browse Keepers", exact: true }).waitFor();
  assert(await page.getByRole("button", { name: "Manage Keepers", exact: true }).evaluate((el) => el === document.activeElement), "successful rename restores disclosure focus");
  await page.reload({ waitUntil: "networkidle" });
  await page.getByRole("button", { name: "Manage Keepers", exact: true }).click();
  await page.getByRole("button", { name: "Delete Keepers", exact: true }).click();
  await page.locator("[data-confirm-cancel]").click();
  await page.getByRole("button", { name: "Browse Keepers", exact: true }).waitFor();
  await page.getByRole("button", { name: "Manage Keepers", exact: true }).click();
  await page.getByRole("button", { name: "Delete Keepers", exact: true }).click();
  collectionFailure = true;
  await page.locator("[data-confirm-accept]").click();
  await page.getByRole("alert").filter({ hasText: "Collection service unavailable" }).waitFor();
  await page.getByRole("button", { name: "Browse Keepers", exact: true }).waitFor();
  await page.getByRole("button", { name: "Manage Keepers", exact: true }).click();
  await page.getByRole("button", { name: "Delete Keepers", exact: true }).click();
  await page.locator("[data-confirm-accept]").click();
  await page.getByRole("button", { name: "Browse Keepers", exact: true }).waitFor({ state: "detached" });
  assert(deleteCount === deletesBefore, "deleting collection must preserve originals");
  await page.waitForFunction(() => document.querySelector('[aria-label="Collection name"]') === document.activeElement);
  await page.goto(`${baseURL}/?q=cat`, { waitUntil: "networkidle" });
  await page.locator('[data-pin-key="image:1001"]').waitFor();
  await page.locator('[data-pin-key="video:200"]').waitFor();
  collectionFailure = true;
  await openPicker("image:1001");
  await page.getByRole("alert").filter({ hasText: "Collection service unavailable" }).waitFor();
  await page.getByRole("button", { name: "Retry", exact: true }).click();
  await page.getByLabel("Collection name", { exact: true }).fill("From picker");
  await page.getByRole("button", { name: "Create collection", exact: true }).click();
  await page.waitForFunction(() => document.querySelector('[data-collection-picker] [role="status"]')?.textContent?.includes("Saved"));
  const pickerId = collections[0].id;
  assert(memberships.get(pickerId).some((m) => m.kind === "image" && m.id === 1001), "create in picker saves the target");
  await page.keyboard.press("Escape");

  // More than one page, newest membership order, removal resets pagination,
  // and changing detail IDs never reuses the previous collection's data.
  const paged = { id: nextCollectionId++, name: "Paged", created_at: new Date().toISOString() };
  collections.unshift(paged);
  const pagedImages = liveImages().filter((image) => image.image_id >= 1010).slice(0, 55);
  const lastPagedKey = `image:${pagedImages.at(-1).image_id}`;
  const nextLastPagedKey = `image:${pagedImages.at(-2).image_id}`;
  const firstPagedKey = `image:${pagedImages[0].image_id}`;
  memberships.set(paged.id, pagedImages.map((image) => ({ kind: "image", id: image.image_id })));
  await page.goto(`${baseURL}/?view=collection&collection_id=${paged.id}`, { waitUntil: "networkidle" });
  assert(await page.locator("[data-pin]").count() === 48, "collection first page uses existing masonry page size");
  await page.getByRole("button", { name: /Load more/ }).click();
  await page.locator(`[data-pin-key="${lastPagedKey}"]`).waitFor();
  assert(await page.locator("[data-pin]").count() === 55, "collection appends second page");
  const pageRequest = collectionRequests.find((r) => r.path === `/api/collections/${paged.id}/items` && r.query.includes("offset=48"));
  assert(pageRequest, "collection items must paginate using API offset");
  await openPicker(lastPagedKey);
  await page.getByRole("checkbox", { name: "Paged", exact: true }).click();
  await page.waitForFunction(() => document.querySelector('[data-collection-picker] [role="status"]')?.textContent?.includes("Removed"));
  await page.keyboard.press("Escape");
  await page.waitForFunction(() => document.querySelector("[data-results-meta]")?.textContent?.includes("54 results"));
  await page.getByRole("button", { name: /Load more/ }).click();
  await page.locator(`[data-pin-key="${nextLastPagedKey}"]`).waitFor();
  assert(await page.locator("[data-pin]").count() === 54, "removal refresh resets offset and does not skip items");
  await page.locator('[data-rail-item="collections"]').click();
  await page.getByRole("button", { name: "Browse From picker", exact: true }).click();
  await page.locator('[data-pin-key="image:1001"]').waitFor();
  assert(await page.locator("[data-pin]").count() === 1, "different collection ID replaces results");

  // A late detail response must not overwrite navigation away from it.
  await page.locator('[data-rail-item="collections"]').click();
  await page.getByRole("button", { name: "Browse Paged", exact: true }).waitFor();
  collectionDelayMs = 250;
  await page.getByRole("button", { name: "Browse Paged", exact: true }).click();
  await page.locator('[data-rail-item="collections"]').click();
  await page.locator("[data-collections-pane]").waitFor();
  await page.waitForTimeout(350);
  collectionDelayMs = 0;
  assert(await page.locator("h1").textContent() === "Collections", "late detail does not replace management view");
  assert(await page.locator("[data-pin]").count() === 0, "late detail does not leak pins into management");
  await page.getByRole("button", { name: "Browse Paged", exact: true }).click();
  await page.locator(`[data-pin-key="${firstPagedKey}"]`).waitFor();

  // Detail list failure is explicit rather than an empty success.
  collectionFailure = `/api/collections/${paged.id}/items`;
  await page.reload({ waitUntil: "networkidle" });
  await page.locator("[data-results-meta]").filter({ hasText: "The library couldn’t complete this request. Try again in a moment." }).waitFor();
  assert(await page.locator("[data-pin]").count() === 0, "failed detail must not retain stale results");
  await page.reload({ waitUntil: "networkidle" });
  await page.locator(`[data-pin-key="${firstPagedKey}"]`).waitFor();
  // Review regression: management remains mounted under Rail Feed. Creating
  // through the picker must invalidate that already-visible collection list.
  await page.goto(`${baseURL}/?view=collections`, { waitUntil: "networkidle" });
  await page.locator('[data-rail-item="feed"]').click();
  await page.locator("[data-feed-save]").click();
  await page.locator("[data-collection-picker]").getByLabel("Collection name", { exact: true }).fill("Created above management");
  await page.locator("[data-collection-picker]").getByRole("button", { name: "Create collection", exact: true }).click();
  await page.waitForFunction(() => document.querySelector('[data-collection-picker] [role="status"]')?.textContent?.includes("Saved"));
  await page.keyboard.press("Escape");
  await page.locator("[data-collection-picker]").waitFor({ state: "detached" });
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Browse Created above management", exact: true }).waitFor();

  // Review regression: actual media deletion cascades membership on the API.
  // With 49 saved items, deleting a first-page item must not skip the last one.
  const deletePaged = { id: nextCollectionId++, name: "Delete pagination", created_at: new Date().toISOString() };
  collections.unshift(deletePaged);
  memberships.set(deletePaged.id, sampleImages.slice(70, 119).map((image) => ({ kind: "image", id: image.image_id })));
  await page.goto(`${baseURL}/?view=collection&collection_id=${deletePaged.id}`, { waitUntil: "networkidle" });
  assert(await page.locator("[data-pin]").count() === 48, "media delete fixture starts with 48 of 49 items");
  const beforeMediaDelete = deleteCount;
  const deletePin = page.locator('[data-pin-key="image:1070"]');
  await deletePin.locator('[data-pin-action="more"]').click();
  await deletePin.locator('[data-pin-menu="delete"]').click();
  await page.locator("[data-confirm-accept]").click();
  await deletePin.waitFor({ state: "detached" });
  await page.locator('[data-pin-key="image:1118"]').waitFor();
  await page.waitForFunction(() => document.querySelector("[data-results-meta]")?.textContent?.includes("48 results"));
  assert(deleteCount === beforeMediaDelete + 1, "regression must perform media Delete, not membership removal");
  assert(await page.locator("[data-pin]").count() === 48, "deleting media refills first page without skipping final item");
  assert(await page.getByRole("button", { name: /Load more/ }).count() === 0, "media deletion updates pagination boundary");

  // Review regression: hold a tail refill, request Next, then open the picker.
  // Resolving the already-started Next must not advance beneath the picker.
  let releaseRefill;
  const refillGate = new Promise((resolve) => { releaseRefill = resolve; });
  let refillStarted;
  const refillRequest = new Promise((resolve) => { refillStarted = resolve; });
  let feedRequests = 0;
  await page.route("**/api/search/similar-videos?*", async (route) => {
    feedRequests += 1;
    const number = feedRequests;
    if (number === 2) { refillStarted(); await refillGate; }
    const results = number <= 2 ? similarVideoResults([]).filter((v) => v.video_id === 200 + number) : [];
    await route.fulfill({ json: { results, total: results.length } });
  });
  try {
    await page.goto(`${baseURL}/?q=cat`, { waitUntil: "networkidle" });
    await clickPinAction(page.locator('[data-pin-key="video:200"]'), "feed");
    await page.locator("[data-feed-next]:not([disabled])").click();
    await page.waitForFunction(() => document.querySelector("[data-feed-overlay]")?.getAttribute("data-feed-current-index") === "1");
    await refillRequest;
    await page.locator("[data-feed-next]").click();
    await page.locator("[data-feed-save]").click();
    await page.locator("[data-collection-picker]").waitFor();
    const savedTarget = await page.locator('[data-feed-slot="current"] video').getAttribute("src");
    releaseRefill();
    await page.waitForFunction(() => document.querySelector("[data-feed-overlay]")?.getAttribute("data-feed-queue-size") === "3");
    assert(await page.locator("[data-feed-overlay]").getAttribute("data-feed-current-index") === "1", "pending tail Next must not advance underneath picker");
    assert(await page.locator('[data-feed-slot="current"] video').getAttribute("src") === savedTarget, "pending tail Next preserves picker target");
    await page.keyboard.press("Escape");
    await page.locator("[data-feed-next]").click();
    await page.waitForFunction(() => document.querySelector("[data-feed-overlay]")?.getAttribute("data-feed-current-index") === "2");
    await page.keyboard.press("Escape");
  } finally {
    releaseRefill();
    await page.unroute("**/api/search/similar-videos?*");
  }

  // Keep the mock faithful: a repeated PUT does not reorder memberships,
  // and hidden NSFW media affects both items and total before pagination.
  const contractCollection = { id: nextCollectionId++, name: "Contract", created_at: new Date().toISOString() };
  collections.unshift(contractCollection);
  memberships.set(contractCollection.id, [{ kind: "image", id: 1131 }, { kind: "image", id: 1130 }]);
  const contractPath = `${baseURL}/api/collections/${contractCollection.id}/items`;
  await page.request.put(`${contractPath}/image/1130`);
  const unchangedOrder = await (await page.request.get(`${contractPath}?include_nsfw=true`)).json();
  assert(unchangedOrder.items.map((item) => item.image.image_id).join(",") === "1131,1130", "idempotent PUT preserves membership order");
  const hiddenImage = sampleImages.find((image) => image.image_id === 1131);
  const originalTags = hiddenImage.tags;
  hiddenImage.tags = [...originalTags, "nsfw"];
  try {
    const hidden = await (await page.request.get(`${contractPath}?limit=1&include_nsfw=false`)).json();
    assert(hidden.total === 1 && hidden.items[0].image.image_id === 1130, "mock filters NSFW before limit and total");
    const included = await (await page.request.get(`${contractPath}?include_nsfw=true`)).json();
    assert(included.total === 2, "mock includes NSFW when requested");
    await page.goto(`${baseURL}/?view=collection&collection_id=${contractCollection.id}`, { waitUntil: "networkidle" });
    await page.locator('[data-pin-key="image:1130"]').waitFor();
    assert(await page.locator("[data-pin]").count() === 1, "collection hides NSFW by default");
    await page.locator("[data-nsfw-toggle]").check();
    await page.locator('[data-pin-key="image:1131"]').waitFor();
    await page.locator("[data-nsfw-toggle]").uncheck();
    await page.locator('[data-pin-key="image:1131"]').waitFor({ state: "detached" });
  } finally {
    hiddenImage.tags = originalTags;
  }
  await page.goto(`${baseURL}/?view=collections`, { waitUntil: "networkidle" });
  assert((await page.locator("header h1").innerText()).trim() === "Collections", "compact management header names Collections, not Similar");
  await page.getByRole("button", { name: "Browse Contract", exact: true }).click();
  await page.locator('[data-pin-key="image:1130"]').waitFor();
  assert((await page.locator("header h1").innerText()).trim() === "Contract", "detail header identifies its collection");
  assert(await page.locator("header").getByRole("button", { name: "← Collections", exact: true }).isVisible(), "detail retains collection navigation");

  // Saving the current video must remain available at the end of a Feed or
  // when fetching similar videos fails, even with their full-screen overlays.
  for (const failed of [false, true]) {
    await page.route("**/api/search/similar-videos?*", (route) => route.fulfill(failed
      ? { status: 503, json: { error: "similar videos unavailable" } }
      : { json: { results: [], total: 0 } }));
    await page.goto(`${baseURL}/?q=cat`, { waitUntil: "networkidle" });
    await clickPinAction(page.locator('[data-pin-key="video:200"]'), "feed");
    if (!failed) {
      assert(await page.locator("[data-feed-end]").count() === 0, "empty candidates must not cover the seed");
      await page.locator("[data-feed-next]:not([disabled])").click();
    }
    await page.locator(failed ? "[data-feed-error]" : "[data-feed-end]").waitFor();
    await page.locator("[data-feed-save]").click();
    await page.locator("[data-collection-picker]").waitFor();
    const saved = page.getByRole("checkbox", { name: "Contract", exact: true });
    await saved.waitFor();
    if (!(await saved.isChecked())) {
      await saved.click();
      await page.waitForFunction(() => document.querySelector('[data-collection-picker] [role="status"]')?.textContent?.includes("Saved"));
    }
    assert(memberships.get(contractCollection.id).some((m) => m.kind === "video" && m.id === 200), "terminal Feed saves current original video");
    await page.keyboard.press("Escape");
    await page.locator(failed ? "[data-feed-error]" : "[data-feed-end]").waitFor();
    await page.keyboard.press("Escape");
    await page.unroute("**/api/search/similar-videos?*");
  }
  await page.close();
}

async function collectionUX07Checks(browser) {
  async function waitForRace(promise, label) {
    let timer;
    try {
      return await Promise.race([
        promise,
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Error(`UX07 timed out waiting for ${label}`)), 5000);
        }),
      ]);
    } finally {
      clearTimeout(timer);
    }
  }
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(5000);
  // Deliberately ignore aborts: late responses must be rejected by identity too.
  await page.addInitScript(() => {
    const fetch = window.fetch;
    window.fetch = (input, init) => fetch(input, String(input).includes('/api/collections') ? { ...init, signal: undefined } : init);
  });
  const fixture = (name, items) => {
    const c = { id: nextCollectionId++, name, created_at: new Date().toISOString() };
    collections.unshift(c);
    memberships.set(c.id, items);
    return c;
  };
  const hidden = sampleImages[132];
  const oldTags = hidden.tags;
  hidden.tags = ['nsfw'];
  const empty = fixture('Empty', []);
  const filtered = fixture('Hidden', [{ kind: 'image', id: hidden.image_id }]);
  const mixed = fixture('Mixed', [{ kind: 'image', id: hidden.image_id }, { kind: 'video', id: 200 }, { kind: 'image', id: 1130 }]);
  const populated = fixture('Populated', [131, 130, 129, 128, 127].map((i) => ({ kind: 'image', id: 1000 + i })));
  const card = (name) => page.locator('[data-collection-card]').filter({ has: page.getByRole('button', { name: `Browse ${name}`, exact: true }) });
  const browse = (name) => page.getByRole('button', { name: `Browse ${name}`, exact: true });
  try {
    const before = collectionRequests.length;
    await page.goto(`${baseURL}/?view=collections`, { waitUntil: 'networkidle' });
    assert.deepEqual(collectionRequests.slice(before).map((r) => r.path + r.query), ['/api/collections?summary=true&include_nsfw=false'], 'index uses one summary request, not N detail requests');
    assert.match(await card('Empty').innerText(), /0 saved items[\s\S]*No saved items yet/);
    assert.match(await card('Hidden').innerText(), /1 saved item · 1 hidden[\s\S]*All saved items are hidden/);
    assert.match(await card('Mixed').innerText(), /3 saved items · 1 hidden/);
    const accessibility = await page.context().newCDPSession(page);
    try {
      const { root } = await accessibility.send('DOM.getDocument');
      for (const [collection, description] of [
        [empty, '0 saved items No saved items yet.'],
        [filtered, '1 saved item · 1 hidden All saved items are hidden by the NSFW filter.'],
        [mixed, '3 saved items · 1 hidden 1 item hidden by the NSFW filter.'],
        [populated, '5 saved items'],
      ]) {
        const { nodeId } = await accessibility.send('DOM.querySelector', {
          nodeId: root.nodeId, selector: `[data-collection-card="${collection.id}"] button`,
        });
        const { nodes } = await accessibility.send('Accessibility.getPartialAXTree', { nodeId, fetchRelatives: false });
        assert.equal(nodes[0].name?.value, `Browse ${collection.name}`);
        assert.equal(nodes[0].description?.value, description, `${collection.name} browse button describes its count and state`);
      }
    } finally {
      await accessibility.detach();
    }
    assert.equal(await card('Populated').locator('img').count(), 4, 'at most four covers');
    assert.equal(await card('Mixed').locator('[data-cover-placeholder]').count(), 3, 'missing video derivative and unused tiles are neutral');
    for (const img of await page.locator('[data-collection-card] img').all()) {
      assert.match(await img.getAttribute('src'), /^\/media\/images\/thumbnails\//);
      assert.equal(await img.getAttribute('loading'), 'lazy');
    }
    assert.deepEqual(await page.locator('[data-collection-card]').evaluateAll((els) => els.map((el) => el.getAttribute('data-collection-card'))), [populated, mixed, filtered, empty].map((c) => String(c.id)), 'summary order is preserved');
    const manage = page.getByRole('button', { name: 'Manage Mixed', exact: true });
    await manage.focus();
    await page.keyboard.press('Enter');
    assert.equal(await manage.getAttribute('aria-expanded'), 'true');
    await page.keyboard.press('Tab');
    assert.equal(await page.getByRole('button', { name: 'Rename Mixed', exact: true }).evaluate((el) => el === document.activeElement), true);
    await page.keyboard.press('Escape');
    assert.equal(await manage.getAttribute('aria-expanded'), 'false');
    assert.equal(await manage.evaluate((el) => el === document.activeElement), true);
    await manage.click();
    await page.getByRole('button', { name: 'Delete Mixed', exact: true }).click();
    await page.getByRole('alertdialog').getByText(/Original images and videos stay/).waitFor();
    await page.keyboard.press('Escape');
    await page.getByRole('alertdialog').waitFor({ state: 'detached' });
    assert.equal(await manage.evaluate((el) => el === document.activeElement), true, 'delete cancel restores disclosure focus');
    assert.equal(memberships.get(mixed.id).length, 3);
    await mkdir('/private/tmp/ux07', { recursive: true });
    for (const [label, width, height] of [['desktop', 1280, 900], ['mobile', 390, 844]]) {
      await page.setViewportSize({ width, height });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, `${label} has no horizontal overflow`);
      await page.screenshot({ path: `/private/tmp/ux07/collections-${label}.png`, fullPage: true });
    }
    // A failed derivative becomes neutral; it must never fetch an original.
    const mediaRequests = [];
    const recordMedia = (request) => { if (request.url().includes('/media/')) mediaRequests.push(request.url()); };
    page.on('request', recordMedia);
    await card('Populated').locator('img').first().dispatchEvent('error');
    await card('Populated').locator('[data-cover-placeholder]').waitFor();
    await page.waitForTimeout(50);
    assert.equal(await card('Populated').locator('img').count(), 3);
    assert.deepEqual(mediaRequests, [], 'thumbnail failure must not request original media');
    page.off('request', recordMedia);
    await browse('Empty').click();
    await page.locator('[data-results-empty]').filter({ hasText: 'No saved items yet.' }).waitFor();
    assert.equal(await page.getByRole('button', { name: 'Show hidden items', exact: true }).count(), 0);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'empty detail has no mobile overflow');
    await page.screenshot({ path: '/private/tmp/ux07/empty-mobile.png', fullPage: true });
    await page.getByRole('button', { name: 'Browse library', exact: true }).click();
    await page.waitForURL((url) => !url.searchParams.has('view'));
    await page.goto(`${baseURL}/?view=collection&collection_id=${filtered.id}`, { waitUntil: 'networkidle' });
    await page.locator('[data-results-empty]').filter({ hasText: 'All saved items are hidden' }).waitFor();
    await page.getByText(/global NSFW setting/).waitFor();
    await page.screenshot({ path: '/private/tmp/ux07/hidden-mobile.png', fullPage: true });
    await page.getByRole('button', { name: 'Show hidden items', exact: true }).click();
    await page.locator(`[data-pin-key="image:${hidden.image_id}"]`).waitFor();
    assert.equal(await page.locator('[data-nsfw-toggle]').isChecked(), true);

    // Both detail and index must hide unsafe content before a delayed or failed
    // replacement finishes, and ignore a late include_nsfw=true response.
    for (const view of [`collection&collection_id=${mixed.id}`, 'collections']) {
      await page.goto(`${baseURL}/?view=${view}`, { waitUntil: 'networkidle' });
      await page.getByRole('button', { name: 'Filters', exact: true }).click();
      const unsafe = page.locator(view === 'collections' ? `[data-collection-card] img[src$="/${hidden.image_id}.webp"]` : `[data-pin-key="image:${hidden.image_id}"]`);
      await unsafe.first().waitFor();
      const pattern = view === 'collections' ? '**/api/collections?*' : `**/api/collections/${mixed.id}/items?*`;
      let release;
      let started;
      let completed;
      const gate = new Promise((resolve) => { release = resolve; });
      const request = new Promise((resolve) => { started = resolve; });
      const done = new Promise((resolve) => { completed = resolve; });
      try {
        await page.route(pattern, async (route) => {
          started();
          await gate;
          await route.fulfill({ status: 503, json: { error: 'Filter replacement failed' } });
          completed();
        });
        await page.locator('[data-nsfw-toggle]').uncheck();
        await waitForRace(request, `${view} replacement request`);
        assert.equal(await unsafe.count(), 0, 'unsafe media removed while replacement is pending');
        release();
        await waitForRace(done, `${view} replacement completion`);
        await page.getByText(view === 'collections' ? 'Filter replacement failed' : 'The library couldn’t complete this request. Try again in a moment.', { exact: true }).first().waitFor();
        assert.equal(await unsafe.count(), 0, 'failed replacement never restores stale content');
        assert.equal(await page.getByRole('button', { name: 'Browse library', exact: true }).count(), 0, 'error is not a true-empty CTA');
      } finally {
        release();
        await page.unrouteAll({ behavior: 'ignoreErrors' });
      }

      // Start an unsafe request, toggle off, let the safe response finish first.
      for (const failSafe of [false, true]) {
        let releaseLate;
        let lateStarted;
        let lateCompleted;
        const lateGate = new Promise((resolve) => { releaseLate = resolve; });
        const lateRequest = new Promise((resolve) => { lateStarted = resolve; });
        const lateDone = new Promise((resolve) => { lateCompleted = resolve; });
        try {
          await page.route(pattern, async (route) => {
            if (!route.request().url().includes('include_nsfw=true')) {
              return failSafe
                ? route.fulfill({ status: 503, json: { error: 'Late-race safe request failed' } })
                : route.continue();
            }
            const response = await route.fetch();
            lateStarted();
            await lateGate;
            await route.fulfill({ response });
            lateCompleted();
          });
          await page.locator('[data-nsfw-toggle]').check();
          await waitForRace(lateRequest, `${view} late request (failSafe=${failSafe})`);
          await page.locator('[data-nsfw-toggle]').uncheck();
          if (failSafe) await page.getByText(view === 'collections' ? 'Late-race safe request failed' : 'The library couldn’t complete this request. Try again in a moment.', { exact: true }).first().waitFor();
          else if (view === 'collections') await browse('Mixed').waitFor();
          else {
            await page.locator('[data-pin-key="image:1130"]').waitFor();
            assert.match(await page.locator('[data-results-meta]').innerText(), /2 results in this scope · 3 saved items · 1 hidden/);
            await page.getByText('1 item hidden by the NSFW filter. Enable the global NSFW setting to show them.', { exact: true }).waitFor();
          }
          releaseLate();
          await waitForRace(lateDone, `${view} late completion (failSafe=${failSafe})`);
          await page.waitForTimeout(100);
          assert.equal(await unsafe.count(), 0, 'late unsafe response cannot overwrite safe response');
        } finally {
          releaseLate();
          await page.unrouteAll({ behavior: 'ignoreErrors' });
        }
      }
      await page.locator('[data-nsfw-toggle]').check();
      await unsafe.first().waitFor();
    }
    await page.goto(`${baseURL}/?view=collection&collection_id=${populated.id}`, { waitUntil: 'networkidle' });
    const order = () => page.locator('[data-pin]').evaluateAll((els) => els.map((el) => el.getAttribute('data-pin-key')));
    assert.deepEqual(await order(), [1131, 1130, 1129, 1128, 1127].map((id) => `image:${id}`));
    await page.reload({ waitUntil: 'networkidle' });
    assert.deepEqual(await order(), [1131, 1130, 1129, 1128, 1127].map((id) => `image:${id}`));
    console.log('UX07 collection cards, guidance, keyboard, order and filter-race checks passed');
  } finally {
    hidden.tags = oldTags;
    collections = [];
    memberships.clear();
    await page.close();
  }
}
