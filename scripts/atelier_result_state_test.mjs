import assert from "node:assert/strict";

const image = (id) => ({
  image_id: id, media_type: "image", original_name: `${id}.jpg`,
  storage_path: "images/sample-0", thumbnail_path: "images/thumbnails/1000.webp",
  mime_type: "image/jpeg", width: 800, height: 600,
  title: `Result ${id}`, tags: ["portrait"], index_state: "done", distance: 0.2,
});

// Keep result-state fixtures separate from the main smoke's shuffle fixtures.
export async function resultStateChecks(browser, baseURL) {
  for (const behavior of ["deletion", "history"]) {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    page.setDefaultTimeout(5000);
    await page.addInitScript(() => {
      localStorage.setItem("imgsearch.libraryMedia", "images");
      localStorage.setItem("imgsearch.librarySort", "newest");
      window.__imgsearchAnnotationPollMs = 600000;
    });
    let records = Array.from({ length: 60 }, (_, i) => image(2000 + i));
    const offsets = [];
    const imageSearches = [];
    await page.route("**/api/images**", async (route) => {
      if (route.request().method() === "DELETE") {
        const id = Number(new URL(route.request().url()).pathname.split("/").at(-1));
        records = records.filter((record) => record.image_id !== id);
        await route.fulfill({ status: 204 });
        return;
      }
      const url = new URL(route.request().url());
      const offset = Number(url.searchParams.get("offset") || 0);
      offsets.push(offset);
      await route.fulfill({ json: { images: records.slice(offset, offset + Number(url.searchParams.get("limit") || 48)), total: records.length } });
    });
    await page.route("**/api/search/by-image?**", async (route) => {
      const body = route.request().postDataBuffer().toString();
      const name = body.includes('filename="query-b.png"') ? "query-b.png" : "query.png";
      imageSearches.push(name);
      await route.fulfill({ json: { results: [image(name === "query-b.png" ? 9002 : 9000)], total: 1 } });
    });
    await page.route("**/api/search/tags?**", (route) => route.fulfill({ json: { results: [image(9001)], total: 1 } }));
    try {
      await page.goto(baseURL, { waitUntil: "networkidle" });
      await page.locator('[data-pin-key="image:2047"]').waitFor();
      if (behavior === "deletion") {
        const pin = page.locator('[data-pin-key="image:2000"]');
        await pin.hover();
        await pin.locator('[data-pin-action="more"]').click();
        await pin.locator('[data-pin-menu="delete"]').click();
        await page.locator("[data-confirm-accept]").click();
        await page.waitForFunction(() => /59 results/.test(document.querySelector("[data-results-meta]")?.textContent || ""));
        await page.getByRole("button", { name: /Load more/ }).click();
        await page.locator('[data-pin-key="image:2059"]').waitFor();
        const keys = await page.locator("[data-pin]").evaluateAll((pins) => pins.map((pin) => pin.getAttribute("data-pin-key")));
        assert.deepEqual(keys, records.map((record) => `image:${record.image_id}`));
        assert.deepEqual(offsets, [0, 0, 48], "delete must reset the pagination offset");
      } else {
        await page.locator('input[type="file"][accept="image/*"]').setInputFiles({ name: "query.png", mimeType: "image/png", buffer: Buffer.from([1, 2, 3]) });
        await page.locator('[data-pin-key="image:9000"]').waitFor();
        await page.locator('[data-pin-key="image:9000"] [data-pin-media]').click();
        await page.locator("[data-lightbox-tag]", { hasText: "portrait" }).first().click();
        await page.locator('[data-pin-key="image:9001"]').waitFor();
        await page.goBack();
        await page.locator('[data-pin-key="image:9000"]').waitFor();
        assert.deepEqual(imageSearches, ["query.png", "query.png"]);
        await page.locator("[data-query-image]").waitFor();
        await page.goForward();
        await page.locator('[data-pin-key="image:9001"]').waitFor();
        // A → tag → B → Back tag → Back A: A's submitted query is no longer retained.
        await page.locator('input[type="file"][accept="image/*"]').setInputFiles({ name: "query-b.png", mimeType: "image/png", buffer: Buffer.from([4, 5, 6]) });
        await page.getByRole("button", { name: "Search Blend", exact: true }).click();
        await page.locator('[data-pin-key="image:9002"]').waitFor();
        await page.goBack();
        await page.locator('[data-pin-key="image:9001"]').waitFor();
        await page.goBack();
        await page.locator('[data-pin-key="image:2000"]').waitFor();
        assert.deepEqual(imageSearches, ["query.png", "query.png", "query-b.png"], "A's history entry must not search with B");
        await page.goForward();
        await page.goForward();
        await page.locator('[data-pin-key="image:9002"]').waitFor();
        assert.equal(imageSearches.at(-1), "query-b.png");
        await page.reload({ waitUntil: "networkidle" });
        await page.locator('[data-pin-key="image:2000"]').waitFor();
        assert.equal(new URL(page.url()).search, "", "reload must fall back to library");
        assert.equal(imageSearches.length, 4);
      }
      console.log(`result state ${behavior}: PASS`);
    } finally {
      await page.close();
    }
  }
}
