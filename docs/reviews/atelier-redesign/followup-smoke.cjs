// Focused regressions for the in-tab prototypes. Run with node --test.
const { before, after, test } = require("node:test");
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const path = require("node:path");
const { chromium } = require("playwright");
let browser;
before(async () => {
  browser = await chromium.launch({ executablePath: process.env.CHROME });
});
after(async () => browser?.close());
async function fixture(t, name = "folio", width = 1440) {
  const p = await browser.newPage({ viewport: { width, height: 900 } });
  p.setDefaultTimeout(2000);
  t.after(() => p.close());
  await p.goto(pathToFileURL(path.join(__dirname, name + ".html")).href);
  const action = (a, v) =>
    p
      .locator(`[data-a="${a}"]${v === undefined ? "" : `[data-v="${v}"]`}`)
      .filter({ visible: true })
      .first()
      .click();
  const tool = async (n) => {
    await action("tools");
    await action("page", n);
  };
  return { p, action, tool };
}
for (const name of ["folio", "register", "bench", "reel"])
  test(name + ": collect two sources from the same shelf", async (t) => {
    const { p, action } = await fixture(t, name, 390);
    await action("page", "Collections");
    await action("collection");
    for (const id of [1, 2]) {
      if (name === "register") await action("select", id);
      else if (name === "bench") await action("use", id);
      else {
        if (name === "reel") await p.locator(`.strip [data-v="${id}"]`).click();
        await action("inspect", id);
      }
      if (name !== "bench") await p.locator("dialog [data-a=use]").click();
      assert.equal(await p.locator("dialog[open]").count(), 0);
      assert.equal(await p.locator("h1").textContent(), "Field notes");
    }
    await action("blend");
    assert.equal(await p.locator("[data-role]").count(), 2);
    await action("browseRefs");
    assert.equal(await p.locator("h1").textContent(), "Field notes");
  });
test("ranking responds to each part of the recipe; Discard after Back restores last Apply", async (t) => {
  const { p, action } = await fixture(t);
  const pick = async (id, role) => {
    if (!(await p.locator(`[data-a=inspect][data-v="${id}"]`).count()))
      await action("more");
    await action("inspect", id);
    await action(role);
  };
  const scores = () => p.locator(".plate .foot").allTextContents();
  await pick(1, "use");
  await action("blend");
  await action("apply");
  const first = await scores();
  await pick(2, "use");
  await action("blend");
  await action("apply");
  assert.notDeepEqual(await scores(), first);
  const two = await scores();
  await pick(3, "avoid");
  await action("blend");
  await action("apply");
  assert.notDeepEqual(await scores(), two);
  const noText = await scores();
  await action("blend");
  await p.locator("#steer").fill("stone");
  await action("apply");
  const steered = await scores();
  assert.notDeepEqual(steered, noText);
  await action("blend");
  await p.locator("#weight").fill("100");
  await action("apply");
  assert.notDeepEqual(await scores(), steered);
  await p.goBack();
  assert.deepEqual(await scores(), steered);
  await action("page", "Library");
  await action("blend");
  await p.locator("#steer").fill("unsent");
  await action("cancelBlend");
  await action("blend");
  assert.equal(await p.locator("#steer").inputValue(), "stone");
  assert.equal(await p.locator("#weight").inputValue(), "100");
});
test("Discard keeps the applied recipe after Back to non-Blend results", async (t) => {
  const { p, action } = await fixture(t);
  await action("inspect", 2);
  await action("use");
  await action("blend");
  await p.locator("#steer").fill("arches");
  await action("apply");
  await p.goBack();
  await action("blend");
  await p.locator("#steer").fill("edit");
  await action("cancelBlend");
  await action("blend");
  assert.equal(await p.locator("#steer").inputValue(), "arches");
  assert.equal(await p.locator("[data-role]").count(), 1);
});
test("history cannot change a shelf into its neighbor", async (t) => {
  const { p, action } = await fixture(t);
  await action("page", "Collections");
  await action("collection");
  await action("page", "Collections");
  await action("delcoll");
  await action("confirm");
  await p.goBack();
  assert.equal(await p.locator("h1").textContent(), "Collections");
  assert.match(await p.locator("main").innerText(), /Stone studies/);
});
test("mixed folder run, stop/restart, background queue and failed-only retry", async (t) => {
  const { p, action } = await fixture(t);
  await p.clock.install();
  await p.clock.pauseAt(new Date(Date.now() + 1000));
  await action("import");
  await action("samplequeue");
  const rows = () => p.locator(".queue b").allTextContents();
  assert.equal((await rows()).filter((s) => s === "Ready").length, 3);
  await action("runqueue");
  await p.clock.runFor(400);
  await action("stopqueue");
  await action("runqueue");
  await p.clock.runFor(300);
  assert.equal((await rows()).filter((s) => s === "Processing").length, 3);
  await action("close");
  await p.clock.runFor(1600);
  await action("import");
  const finished = await rows();
  assert.deepEqual(
    finished.map((s) => s.split(" · ")[0]),
    ["Added", "Duplicate", "Failed", "Skipped"],
  );
  await action("retryrows");
  assert.equal((await rows()).filter((s) => s === "Processing").length, 1);
  await p.clock.runFor(1200);
  assert.deepEqual(await rows(), ["Added", "Duplicate", "Added", finished[3]]);
});
test("Feed retries a blocked clip and next batch; end leaves player uncovered", async (t) => {
  const { p, action } = await fixture(t);
  await action("inspect", 2);
  await p.locator("dialog [data-a=feed]").click();
  const feed = p.locator("dialog[data-feed]"),
    v = feed.locator("video");
  await action("feedfail");
  assert.equal(await v.getAttribute("src"), null);
  await action("feedretry");
  await p.waitForFunction(
    () => document.querySelector("[data-feed] video").readyState >= 2,
  );
  await action("feedqueuefail");
  assert(await feed.locator("[data-a=feednext]").isDisabled());
  assert.match(await feed.innerText(), /The long arcade/);
  await action("retryfeedqueue");
  assert.match(await feed.innerText(), /Tide at dusk/);
  const node = await v.elementHandle();
  await action("feednext");
  assert.match(await feed.innerText(), /last clip/i);
  assert.equal(
    await node.evaluate(
      (n) => n === document.querySelector("[data-feed] video"),
    ),
    true,
  );
  assert.equal(await p.locator("dialog:modal").count(), 2);
});
test("saved configuration is not worker evidence; empty transcripts do not establish silence", async (t) => {
  const { p, action, tool } = await fixture(t);
  await tool("Settings");
  await p.locator("[data-cfg=variant]").selectOption("26b · high memory");
  await p.locator("#saveconfig").click();
  assert.match(
    await p.locator(".slip").innerText(),
    /Saved configuration.*26b/,
  );
  assert.match(await p.locator(".slip").innerText(), /worker.*not confirmed/i);
  await tool("Statistics");
  assert.match(await p.locator("#step3").innerText(), /no text/i);
  assert.doesNotMatch(await p.locator("#step3").innerText(), /with no speech/);
});
test("append failure keeps visible scoped results until retry", async (t) => {
  const { p, action } = await fixture(t);
  await action("inspect", 2);
  await action("similar", 2);
  const titles = () => p.locator(".plate strong").allTextContents();
  const old = await titles();
  await action("states");
  await action("appendfail");
  await action("more");
  assert.deepEqual(await titles(), old);
  assert.match(
    await p.locator("h1").textContent(),
    /Similar to The long arcade/,
  );
  await action("retryappend");
  const added = await titles();
  assert.deepEqual(added.slice(0, old.length), old);
  assert(added.length > old.length);
});
