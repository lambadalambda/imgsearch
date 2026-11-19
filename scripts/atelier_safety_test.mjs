import assert from "node:assert/strict";

export async function safetyChecks(browser, baseURL) {
  const cases = {
    async transcript(page) {
      const text = "First line.\nTranscript <b>is plain text</b>. " + "word".repeat(100);
      const results = [text, "Other speech.", "  "].map((transcript_text, i) => ({
        media_type: "video", video_id: 300 + i, image_id: 7000 + i,
        storage_path: `videos/${i}.mp4`, preview_path: `images/${i}.jpg`,
        original_name: `clip-${i}.mp4`, mime_type: "video/mp4", width: 720, height: 1280,
        title: `Video ${i}`, tags: [], distance: i / 10, transcript_text,
      }));
      await page.route("**/api/search/text?*", route => route.fulfill({ json: { results, total: 3 } }));
      for (const width of [1280, 390]) {
        await page.setViewportSize({ width, height: 900 });
        await page.goto(`${baseURL}/?q=transcript`, { waitUntil: "networkidle" });
        await page.locator('[data-pin-key="video:300"] [data-pin-media]').click();
        const details = page.locator("[data-lightbox-transcript]");
        await details.waitFor();
        assert.equal(await details.getAttribute("open"), null, "transcript starts collapsed");
        const summary = details.locator("summary");
        for (let step = 0; step < 20 && !(await summary.evaluate(el => el === document.activeElement)); step++) {
          await page.keyboard.press("Tab");
        }
        assert(await summary.evaluate(el => el === document.activeElement), "Tab reaches Transcript inside the focus trap");
        await page.keyboard.press("Enter");
        assert.equal(await details.locator("p").innerText(), text);
        assert.equal(await details.locator("b").count(), 0, "transcript is not HTML");
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
        await page.keyboard.press("ArrowRight");
        await page.locator('[data-lightbox-key="video:301"]').waitFor();
        assert.equal(await details.getAttribute("open"), null, "next video's transcript starts collapsed");
        await page.keyboard.press("ArrowRight");
        await page.locator('[data-lightbox-key="video:302"]').waitFor();
        assert.equal(await details.count(), 0, "empty transcripts have no disclosure");
        await page.keyboard.press("Escape");
      }
    },
    async delete(page) {
      const deleted = [];
      await page.route("**/api/images/*", async (route) => {
        if (route.request().method() !== "DELETE") return route.fallback();
        deleted.push(new URL(route.request().url()).pathname);
        await route.fulfill({ json: {} });
      });
      await page.locator('[data-pin-key="image:1000"] [data-pin-media]').click();
      const box = page.locator("[data-lightbox]");
      const openDelete = async () => {
        if (!(await box.locator('[data-lightbox-action="delete"]').isVisible())) await box.locator('[data-lightbox-more]').click();
        await box.locator('[data-lightbox-action="delete"]').click();
        await page.locator('[data-confirm-dialog]').waitFor();
      };
      await openDelete();
      assert.match(await page.locator("[data-confirm-dialog]").innerText(), /This removes the item from the library\. Stored files remain on disk\./);
      await page.keyboard.press("ArrowRight");
      assert.equal(await box.getAttribute("data-lightbox-key"), "image:1000", "confirmation blocks underlying arrow navigation");
      await page.keyboard.press("Escape");
      await page.locator('[data-confirm-dialog]').waitFor({ state: "hidden" });
      assert(await box.isVisible(), "Escape cancels confirmation, not lightbox");
      assert(await box.locator('[data-lightbox-action="delete"]').evaluate(el => el === document.activeElement), "Cancel restores focus to Delete");
      await openDelete();
      await page.keyboard.press("Tab");
      assert(await page.locator('[data-confirm-accept]').evaluate(el => el === document.activeElement), "Tab stays in confirmation");
      await page.locator('[data-confirm-accept]').click();
      await page.waitForFunction(() => !document.querySelector('[data-lightbox]'));
      assert.deepEqual(deleted, ["/api/images/1000"]);
    },
    async upload(page) {
      const open = () => page.locator('[data-upload-trigger]').first().click();
      const drop = async (name) => page.locator('[data-upload-dropzone]').evaluate((el, name) => {
        const entry = { isDirectory: true, isFile: false, name: "folder", createReader() {
          let done = false;
          return { readEntries(ok) { if (done) return ok([]); done = true;
            window.releaseFolder = () => ok([{ isFile: true, isDirectory: false, name,
              file(ok) { ok(new File(["image"], name, { type: "image/jpeg" })); } }]);
          } };
        } };
        const event = new Event("drop", { bubbles: true, cancelable: true });
        Object.defineProperty(event, "dataTransfer", { value: { types: ["Files"], items: [{ webkitGetAsEntry: () => entry, getAsFile: () => null }] } });
        el.dispatchEvent(event);
      }, name);
      await open();
      await drop("closed.jpg");
      await page.locator('[data-upload-close]').click();
      await page.evaluate(() => window.releaseFolder());
      await open();
      assert.equal(await page.locator('[data-upload-row]').count(), 0, "closed folder walk cannot populate reopened modal");
      await drop("old.jpg");
      await page.evaluate(() => { window.oldFolder = window.releaseFolder; });
      await page.locator('[data-upload-close]').click();
      await open();
      await drop("new.jpg");
      // Hold both sessions independently, then complete the old walk first.
      await page.evaluate(() => window.oldFolder());
      await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      assert.equal(await page.locator('[data-upload-row]').count(), 0, "old walk cannot populate a new session");
      assert.match(await page.locator('[data-upload-progress]').innerText(), /Reading folder/);
      assert(await page.locator('[data-upload-submit]').isDisabled());
      await page.evaluate(() => window.releaseFolder());
      await page.locator('[data-upload-row]').waitFor();
      assert.match(await page.locator('[data-upload-row]').innerText(), /new.jpg/);
      assert.doesNotMatch(await page.locator('[data-upload-progress]').innerText(), /Reading folder/);
    },
    async picker(page) {
      let saved = false;
      let release;
      let requests = 0;
      await page.route("**/api/collections*", route => route.fulfill({ json: { collections: new URL(route.request().url()).searchParams.has("media_type") ? (saved ? [{ id: 7, name: "Safety" }] : []) : [{ id: 7, name: "Safety" }] } }));
      await page.route("**/api/collections/7/items/image/1000", async route => {
        requests++;
        await new Promise(resolve => { release = resolve; });
        saved = route.request().method() === "PUT";
        await route.fulfill({ json: {} });
      });
      await page.locator('[data-pin-key="image:1000"] [data-pin-media]').click();
      await page.locator('[data-lightbox-action="save"]').click();
      const picker = page.locator('[data-collection-picker]');
      const checkbox = picker.getByRole("checkbox", { name: "Safety" });
      try {
        for (const selected of [true, false]) {
          await checkbox.click();
          await picker.getByText("Saving…", { exact: true }).waitFor();
          await checkbox.click({ force: true });
          assert.equal(requests, selected ? 1 : 2, "pending click does not start another request");
          release();
          await picker.getByText(selected ? "Saved to collection." : "Removed from collection. Original media kept.", { exact: true }).waitFor();
          assert.equal(await checkbox.isChecked(), selected, "checkbox matches completed delayed membership request");
        }
      } finally { release?.(); }
    },
  };
  for (const [name, check] of Object.entries(cases)) {
    if (process.env.ATELIER_SAFETY_CASE && process.env.ATELIER_SAFETY_CASE !== name) continue;
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    page.setDefaultTimeout(5000);
    try {
      await page.goto(`${baseURL}/?q=cat`, { waitUntil: "networkidle" });
      await check(page);
      console.log(`Safety ${name} passed`);
    } finally { await page.close(); }
  }
}
