import assert from "node:assert/strict";

/** Details panel: docked beside the results on desktop, modal sheet on phones. */
export async function detailsPanelChecks(browser, baseURL) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(5000);
  page.on("pageerror", (error) => { throw error; });
  const long = "A long generated description sentence that fills the line. ".repeat(14);
  const result = (id, extra = {}) => ({
    image_id: id, media_type: "image", original_name: `item-${id}.jpg`, storage_path: `images/${id}.jpg`,
    mime_type: "image/jpeg", width: 1200, height: 800, distance: 0.2, title: `Item ${id}`,
    summary: `Summary ${id}`, full_description: long, tags: ["alpha"], ...extra,
  });
  const video = result(7100, { media_type: "video", video_id: 71, mime_type: "video/mp4", storage_path: "videos/71.mp4", preview_path: "images/7100.jpg", duration_ms: 9000 });
  const results = [result(7001), result(7002), result(7003), video];
  const similarRequests = [];
  let similarOverride = null;
  await page.route("**/api/search/text?*", (route) => route.fulfill({ json: { results, total: results.length } }));
  await page.route("**/api/search/similar?*", (route) => {
    const seed = Number(new URL(route.request().url()).searchParams.get("image_id"));
    similarRequests.push(seed);
    const similar = similarOverride ?? [result(seed, { is_anchor: true }), result(8001), result(8002)];
    route.fulfill({ json: { results: similar, total: similar.length } });
  });
  const box = page.locator("[data-lightbox]");
  const gridKeys = () => page.locator("[data-pin]").evaluateAll((pins) => pins.map((pin) => pin.getAttribute("data-pin-key")));
  try {
    await page.goto(`${baseURL}/?q=panel`, { waitUntil: "networkidle" });
    const before = await gridKeys();

    // Docked: not modal, beside the grid, and the grid stays usable.
    await page.locator('[data-pin-key="image:7001"] [data-pin-media]').click();
    await box.waitFor();
    assert.equal(await box.getAttribute("aria-modal"), null, "docked panel is not modal");
    const panel = await box.boundingBox();
    const lastTile = await page.locator('[data-pin-key="video:71"]').boundingBox();
    assert(lastTile.x + lastTile.width <= panel.x, "results re-flow beside the panel, not under it");
    assert.equal(await page.locator('[data-pin-key="image:7001"]').getAttribute("data-pin-open"), "true", "open tile is marked");
    await page.locator('[data-pin-key="image:7002"] [data-pin-media]').click();
    assert.equal(await box.getAttribute("data-lightbox-key"), "image:7002", "another tile opens without closing the panel");

    // Long descriptions: four lines by default; the choice carries to the next item.
    const description = box.locator("[data-lightbox-description]");
    const toggle = box.locator("[data-lightbox-description-toggle]");
    const clamped = await description.boundingBox();
    assert(clamped.height < 110, `description starts clamped, got ${clamped.height}px`);
    assert((await box.locator('[data-lightbox-action="save"]').boundingBox()).y < 900, "actions visible with a long description");
    await toggle.click();
    assert((await description.boundingBox()).height > clamped.height * 2, "Show all expands the description");
    await page.keyboard.press("ArrowRight");
    assert.equal(await box.getAttribute("data-lightbox-key"), "image:7003");
    assert.equal(await toggle.getAttribute("aria-expanded"), "true", "expanded choice is remembered");
    await toggle.click();

    // Similar items open in the panel, keep a path and leave the results alone.
    await box.locator('[data-lightbox-similar-item="image:8001"]').click();
    assert.equal(await box.getAttribute("data-lightbox-key"), "image:8001");
    assert.deepEqual(await gridKeys(), before, "opening a similar item does not change the results");
    assert.equal(await box.locator("[data-lightbox-path] button").count(), 2, "path shows both items");
    assert.match(await box.innerText(), /Not in the current results/);
    await box.locator("[data-lightbox-path] button").first().click();
    assert.equal(await box.getAttribute("data-lightbox-key"), "image:7003", "path goes back");
    // An item already on the path goes back to it, not onto the path twice.
    await box.locator('[data-lightbox-similar-item="image:8001"]').click();
    similarOverride = [result(7003), result(8002)];
    await box.locator('[data-lightbox-similar-item="image:7003"]').click();
    assert.equal(await box.getAttribute("data-lightbox-key"), "image:7003");
    assert.equal(await box.locator("[data-lightbox-path] button").count(), 2, "path has no duplicate entry");
    similarOverride = null;

    // Stepping past an item quickly does not start a search for it.
    await page.locator('[data-pin-key="image:7001"] [data-pin-media]').click();
    similarRequests.length = 0;
    await page.evaluate(() => { for (let i = 0; i < 2; i += 1) window.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true })); });
    await box.locator('[data-lightbox-similar-item="image:8001"]').waitFor();
    assert.equal(await box.getAttribute("data-lightbox-key"), "image:7003");
    assert(!similarRequests.includes(7002), "no similar search for an item that was stepped past");

    // Browser shortcuts and overlays keep their keys.
    await page.evaluate(() => window.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", altKey: true, bubbles: true })));
    assert.equal(await box.getAttribute("data-lightbox-key"), "image:7003", "Alt+Left is not a panel shortcut");
    await page.locator("[data-upload-trigger]").click();
    await page.locator("[data-upload-modal]").waitFor();
    await page.keyboard.press("Escape");
    await page.locator("[data-upload-modal]").waitFor({ state: "hidden" });
    assert(await box.isVisible(), "Escape closes Upload, not the panel under it");

    // Full screen stays on while stepping.
    await box.getByRole("button", { name: "Full screen", exact: true }).click();
    await page.keyboard.press("ArrowLeft");
    assert.equal(await box.getAttribute("data-lightbox-key"), "image:7002");
    assert(await box.getByRole("button", { name: "Exit full screen", exact: true }).isVisible(), "full screen survives a step");
    await page.keyboard.press("Escape");
    assert(await box.isVisible(), "Escape leaves full screen first");

    // Videos can start a feed from the panel (tiles have no hover actions on touch screens).
    await page.locator('[data-pin-key="video:71"] [data-pin-media]').click();
    assert(await box.locator('[data-lightbox-action="feed"]').isVisible(), "video panel offers Feed");

    // Escape closes the panel and returns focus to the open tile.
    await page.keyboard.press("Escape");
    await box.waitFor({ state: "hidden" });
    assert(await page.locator('[data-pin-key="video:71"] [data-pin-media]').evaluate((el) => el === document.activeElement), "focus returns to the tile");

    // "/" focuses search from a view without a search field.
    await page.locator('[data-rail-item="settings"]').click();
    await page.locator("body").press("/");
    await page.locator("#atelier-search").waitFor();
    assert(await page.locator("#atelier-search").evaluate((el) => el === document.activeElement), '"/" focuses search');

    // Phone: a modal sheet that traps Tab.
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(`${baseURL}/?q=panel`, { waitUntil: "networkidle" });
    await page.locator('[data-pin-key="image:7001"] [data-pin-media]').click();
    await box.waitFor();
    assert.equal(await box.getAttribute("aria-modal"), "true", "phone panel is modal");
    for (let i = 0; i < 30; i += 1) {
      await page.keyboard.press("Tab");
      assert(await box.evaluate((el) => el.contains(document.activeElement)), "Tab stays in the phone sheet");
    }
  } finally {
    await page.close();
  }
  console.log("Details panel checks passed");
}
