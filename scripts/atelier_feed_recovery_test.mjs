import assert from "node:assert/strict";
import { chromium } from "playwright";
import { holdFeedMedia } from "./atelier_feed_test.mjs";
import { createServer } from "../frontend/node_modules/vite/dist/node/index.js";

// Frontend-only fixtures. These checks do not diagnose real media loading.
const server = await createServer({ root: new URL("../frontend", import.meta.url).pathname, server: { port: 0 } });
await server.listen();
const browser = await chromium.launch({ headless: true });
const videos = [1, 2].map((id) => ({ video_id: id, image_id: id, title: `Clip ${id}`, original_name: `clip-${id}.mp4`, width: 720, height: 1280, tags: [], storage_path: `videos/${id}.mp4`, mime_type: "video/mp4", media_type: "video" }));
let failures = 0;
const selected = process.argv[2];
async function check(name, run) {
  if (selected && selected !== name) return;
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true });
  page.setDefaultTimeout(3000);
  const pageErrors = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));
  let batch = [];
  await page.route("**/api/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    const json = path === "/api/stats" ? { images_total: 0, standalone_images_total: 0, videos_total: 2 }
      : path === "/api/videos" ? { videos: [videos[0]], total: 1 }
      : path === "/api/search/similar-videos" ? { results: batch, total: batch.length }
      : { images: [], videos: [], collections: [], results: [], total: 0 };
    return route.fulfill({ json });
  });
  const releaseMedia = await holdFeedMedia(page);
  await page.addInitScript(() => {
    window.mediaCalls = [];
    window.playMode = "success";
    HTMLMediaElement.prototype.load = function () { window.mediaCalls.push("load"); };
    HTMLMediaElement.prototype.play = function () {
      window.mediaCalls.push("play");
      if (window.playMode === "reject") return Promise.reject(new DOMException("Fixture rejection", "NotAllowedError"));
      if (window.playMode === "pending") return new Promise((_, reject) => { window.rejectPlay = reject; });
      return Promise.resolve();
    };
  });
  const overlay = page.locator("[data-feed-overlay]");
  const active = () => page.locator('video[data-feed-current="true"]');
  const launch = async (candidates = []) => {
    batch = candidates;
    await page.goto(`${server.resolvedUrls.local[0]}?view=collections`);
    await page.getByRole("button", { name: "More", exact: true }).click();
    await page.locator('[data-rail-item="feed"]').click();
    await overlay.waitFor();
    await page.waitForFunction(() => window.mediaCalls.includes("play"));
  };
  const reopen = async () => {
    await page.locator("[data-feed-close]").click();
    await page.getByRole("button", { name: "More", exact: true }).click();
    await page.locator('[data-rail-item="feed"]').click();
    await overlay.waitFor();
  };
  const holdNextBatch = async () => {
    let receive;
    const received = new Promise((resolve) => { receive = resolve; });
    const pattern = "**/api/search/similar-videos?*";
    const handler = async (route) => {
      await page.unroute(pattern, handler);
      receive(route);
    };
    await page.route(pattern, handler);
    return {
      received,
      release: async (results = []) => {
        const route = await received;
        await route.fulfill({ json: { results, total: results.length } });
        // Let the response continuation and Svelte's DOM update finish.
        await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      },
    };
  };
  const metadata = () => active().evaluate((el) => {
    Object.defineProperty(el, "duration", { value: 10, configurable: true });
    el.dispatchEvent(new Event("loadedmetadata"));
  });
  const swipe = (selector, endY = 100, delay = 0) => page.locator(selector).evaluate(async (el, { endY, delay }) => {
    const point = (y) => new Touch({ identifier: 1, target: el, clientX: 150, clientY: y });
    el.dispatchEvent(new TouchEvent("touchstart", { bubbles: true, touches: [point(400)] }));
    if (delay) await new Promise((resolve) => setTimeout(resolve, delay));
    el.dispatchEvent(new TouchEvent("touchmove", { bubbles: true, cancelable: true, touches: [point(endY)] }));
    el.dispatchEvent(new TouchEvent("touchend", { bubbles: true, cancelable: true, changedTouches: [point(endY)] }));
  }, { endY, delay });
  try {
    await run({ page, overlay, active, launch, reopen, holdNextBatch, metadata, swipe, setBatch: (value) => { batch = value; } });
    assert.deepEqual(pageErrors, [], "no browser runtime errors");
    console.log(`PASS ${name}`);
  }
  catch (error) { failures++; console.error(`FAIL ${name}: ${error.message}`); }
  finally { await releaseMedia(); await page.close(); }
}
try {
  await check("stale-start-playback", async ({ page, active, overlay, reopen, holdNextBatch, metadata }) => {
    const old = await holdNextBatch();
    // launch() waits for play(), so open the held initial request directly.
    await page.goto(`${server.resolvedUrls.local[0]}?view=collections`);
    await page.getByRole("button", { name: "More", exact: true }).click();
    await page.locator('[data-rail-item="feed"]').click();
    await old.received;
    await reopen();
    await page.locator("[data-feed-next]:not([disabled])").waitFor();
    await metadata();
    await active().evaluate((video) => {
      Object.defineProperty(video, "paused", { value: false, configurable: true });
      video.pause = function () {
        Object.defineProperty(this, "paused", { value: true, configurable: true });
        this.dispatchEvent(new Event("pause"));
      };
      video.dispatchEvent(new Event("play"));
    });
    await page.getByRole("button", { name: "Pause", exact: true }).click();
    await page.getByRole("button", { name: "Play", exact: true }).waitFor();
    await page.evaluate(() => { window.mediaCalls = []; });
    await old.release();
    assert.deepEqual(await page.evaluate(() => window.mediaCalls), [], "old start must not resume the paused new session");
    assert.equal(await overlay.getAttribute("data-feed-current-index"), "0");
  });
  await check("stale-start-loading", async ({ page, reopen, holdNextBatch }) => {
    const old = await holdNextBatch();
    await page.goto(`${server.resolvedUrls.local[0]}?view=collections`);
    await page.getByRole("button", { name: "More", exact: true }).click();
    await page.locator('[data-rail-item="feed"]').click();
    await old.received;
    const current = await holdNextBatch();
    await reopen();
    await current.received;
    await old.release();
    assert(await page.locator("[data-feed-next]").isDisabled(), "old start must not clear new session loading");
    await current.release();
    await page.locator("[data-feed-next]:not([disabled])").waitFor();
  });
  await check("stale-lookahead-cleanup", async ({ page, overlay, launch, reopen, holdNextBatch }) => {
    await launch([videos[1]]);
    const old = await holdNextBatch();
    await page.keyboard.press("ArrowDown");
    await old.received;
    await reopen();
    await page.waitForFunction(() => document.querySelector("[data-feed-overlay]").dataset.feedQueueSize === "2");
    const current = await holdNextBatch();
    await page.keyboard.press("ArrowDown");
    await current.received;
    await old.release();
    assert.match(await overlay.innerText(), /2 \/ 2 · …/, "old cleanup must not clear new lookahead loading");
    let extraRequests = 0;
    page.on("request", (request) => { if (request.url().includes("/api/search/similar-videos?")) extraRequests++; });
    await page.keyboard.press("ArrowDown");
    await current.release([{ ...videos[1], video_id: 3, image_id: 3, storage_path: "videos/3.mp4" }]);
    await page.waitForFunction(() => document.querySelector("[data-feed-overlay]").dataset.feedCurrentIndex === "2");
    assert.equal(extraRequests, 1, "tail Next joins the current fetch; only the next refill adds a request");
  });
  await check("seed-end", async ({ page, active, launch, metadata }) => {
    await launch();
    assert.equal(await page.locator("[data-feed-end]").count(), 0, "empty candidates must not cover seed");
    await metadata();
    assert(await page.locator("[data-feed-playpause]").isEnabled());
    await active().dispatchEvent("ended");
    await page.locator("[data-feed-end]").waitFor();
  });
  await check("queue-end", async ({ page, overlay, active, launch, metadata, setBatch }) => {
    await launch([videos[1]]);
    setBatch([]);
    await page.keyboard.press("ArrowDown");
    await page.waitForFunction(() => document.querySelector("[data-feed-overlay]").dataset.feedExhausted === "true");
    assert.equal(await page.locator("[data-feed-end]").count(), 0, "empty lookahead must not cover last queued item");
    await metadata();
    assert(await page.locator("[data-feed-prev]").isEnabled());
    await page.locator("[data-feed-prev]").click();
    assert.equal(await overlay.getAttribute("data-feed-current-index"), "0");
    await page.keyboard.press("ArrowDown");
    assert.equal(await page.locator("[data-feed-end]").count(), 0);
    await page.keyboard.press("ArrowDown");
    await page.locator("[data-feed-end]").waitFor();
    await page.keyboard.press("ArrowUp");
    assert.equal(await page.locator("[data-feed-end]").count(), 0, "Previous clears completion");
    await page.keyboard.press("ArrowDown");
    await active().dispatchEvent("ended");
    await page.locator("[data-feed-end]").waitFor();
  });
  await check("playback-retry", async ({ page, active, launch, metadata }) => {
    await launch([videos[1]]);
    const retry = page.getByRole("button", { name: "Retry playback", exact: true });
    await retry.waitFor();
    await page.evaluate(() => { window.mediaCalls = []; window.playMode = "reject"; });
    await retry.focus();
    await page.keyboard.press("Space");
    await page.getByText("Could not start playback.", { exact: true }).waitFor();
    assert.deepEqual(await page.evaluate(() => window.mediaCalls), ["load", "play"]);
    await page.evaluate(() => { window.mediaCalls = []; window.playMode = "success"; });
    await retry.click();
    assert.deepEqual(await page.evaluate(() => window.mediaCalls), ["load", "play"]);
    await metadata();
    await active().dispatchEvent("play");
    assert(await page.locator("[data-feed-playpause]").isEnabled());
    assert.equal(await retry.count(), 0);
  });
  await check("media-error-retry", async ({ page, active, launch, metadata }) => {
    await launch();
    await active().dispatchEvent("error");
    await page.getByText("Cannot play this video.", { exact: true }).waitFor();
    await page.getByRole("button", { name: "Retry playback", exact: true }).click();
    await metadata();
    assert(await page.locator("[data-feed-playpause]").isEnabled());
    assert.equal(await page.locator("[data-feed-end]").count(), 0);
  });
  await check("boundary-swipe", async ({ page, launch, swipe }) => {
    await launch();
    assert.equal(await page.locator("[data-feed-end]").count(), 0);
    // 160px / 200ms passes the existing velocity threshold. The visual
    // rubber band is only 44.8px and must not decide navigation.
    await swipe('[data-feed-current="true"]', 240, 200);
    await page.locator("[data-feed-end]").waitFor();
  });
  await check("stale-rejection", async ({ page, launch, metadata }) => {
    await launch([videos[1]]);
    await page.evaluate(() => { window.playMode = "pending"; });
    await page.getByRole("button", { name: "Retry playback", exact: true }).click();
    await page.evaluate(() => { window.playMode = "success"; });
    await page.keyboard.press("ArrowDown");
    await metadata();
    await page.evaluate(() => window.rejectPlay(new Error("Old item")));
    assert.equal(await page.getByText("Could not start playback.", { exact: true }).count(), 0);
    assert(await page.locator("[data-feed-playpause]").isEnabled());
  });
  await check("chrome-touch", async ({ page, overlay, launch, swipe }) => {
    await launch([videos[1]]);
    await swipe("[data-feed-mute]");
    assert.equal(await overlay.getAttribute("data-feed-current-index"), "0", "chrome drag must not advance");
    await swipe('[data-feed-current="true"]');
    await page.waitForFunction(() => document.querySelector("[data-feed-overlay]").dataset.feedCurrentIndex === "1");
  });
} finally { await browser.close(); await server.close(); }
process.exitCode = failures ? 1 : 0;
