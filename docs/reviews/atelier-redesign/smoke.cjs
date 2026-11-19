// Browser checks for the offline review only. Use playwright from the root dev dependencies.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const path = require("node:path");
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    for (const name of ["folio", "register", "bench", "reel"])
      for (const width of [1440, 390]) {
        const page = await browser.newPage({
          viewport: { width, height: width === 390 ? 844 : 900 },
        });
        const errors = [];
        page.on("pageerror", (e) => errors.push(e.message));
        page.on("request", (r) => {
          if (/^https?:/.test(r.url())) errors.push("network dependency");
        });
        await page.goto(
          pathToFileURL(path.join(__dirname, name + ".html")).href,
        );
        const click = async (s) =>
          page
            .locator(s)
            .filter({ visible: true })
            .first()
            .click({ timeout: 3000 });
        const action = async (a) => click(`[data-a="${a}"]`);
        const tool = async (n) => {
          await action("tools");
          await click(`dialog [data-v="${n}"]`);
        };
        const fits = async () =>
          assert(
            await page.evaluate(
              () => document.documentElement.scrollWidth <= innerWidth,
            ),
            "horizontal overflow",
          );
        await fits();
        if (process.env.PREVIEWS)
          await page.screenshot({
            path: path.join(__dirname, `previews/${name}-${width}.jpg`),
            quality: 73,
          });
        await page.locator("#query").fill("dune");
        await page.locator("#query").press("Enter");
        assert.match(await page.locator("main").innerText(), /Dune/);
        await click(
          name === "register" && width === 390
            ? '.regrow[data-a="select"]'
            : '[data-a="inspect"]',
        );
        await click('dialog [data-a="use"]');
        await action("blend");
        await page.locator("[data-role]").selectOption("Avoid");
        assert(await page.locator("dialog [data-a=apply]").isDisabled());
        await page.locator("#steer").fill("warm light");
        await action("apply");
        assert.match(await page.locator("main").innerText(), /Blend results/);
        await action("import");
        await action("samplequeue");
        await action("runqueue");
        await page.locator(".queue b").filter({ hasText: "Failed" }).waitFor();
        await action("retryrows");
        await page.waitForFunction(
          () =>
            ![...document.querySelectorAll(".queue b")].some(
              (el) => el.textContent === "Processing",
            ),
        );
        assert.equal(
          await page
            .locator(".queue b")
            .allTextContents()
            .then((ls) => ls.filter((s) => s === "Added").length),
          2,
        );
        await page.keyboard.press("Escape");
        await tool("Settings");
        await click('[data-v="Video samples"]');
        await page.locator("#cfg-frames").fill("8");
        await click("#saveconfig");
        assert.equal(await page.locator("#dirty").textContent(), "Saved");
        await click('[data-v="Transcription"]');
        assert.equal(await page.locator("[data-cfg=trans] option").count(), 75);
        await fits();
        await tool("Statistics");
        await action("retryjob");
        assert.match(await page.locator("#step0").innerText(), /0 failed/);
        await tool("Duplicates");
        await action("flip");
        await action("flipother");
        await action("reviewdup");
        await action("confirm");
        assert.match(await page.locator("main").innerText(), /No matches/);
        await click('nav [data-v="Collections"]');
        await action("newcoll");
        await page.locator("input[name=label]").fill("Trial shelf");
        await page.locator("#collName button").click();
        assert.match(await page.locator("main").innerText(), /Trial shelf/);
        await action("feed");
        await page.waitForFunction(
          () => document.querySelector("dialog video")?.readyState >= 2,
          null,
          { timeout: 6000 },
        );
        await action("feedfail");
        await action("feedretry");
        await page.keyboard.press("Escape");
        await fits();
        assert.deepEqual(errors, []);
        await page.close();
        console.log(name, width, "OK");
      }
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
