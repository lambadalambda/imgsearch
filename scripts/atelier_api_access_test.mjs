import assert from "node:assert/strict";

/** Settings: API access. Token routes are stubbed here; the Go tests cover the server. */
export async function apiAccessChecks(browser, baseURL) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(5000);
  page.on("pageerror", (error) => { throw error; });
  let tokens = [];
  let nextId = 1;
  await page.route("**/api/tokens**", async (route) => {
    const request = route.request();
    const id = Number(new URL(request.url()).pathname.split("/")[3]);
    if (request.method() === "POST") {
      const { name } = request.postDataJSON();
      const record = { id: nextId++, name, hint: "imgs_…cdef", created_at: "2026-11-20 08:00:00" };
      tokens.push(record);
      return route.fulfill({ status: 201, json: { ...record, token: "imgs_secret-token-value-abcdef" } });
    }
    if (request.method() === "DELETE") {
      tokens = tokens.filter((token) => token.id !== id);
      return route.fulfill({ status: 204 });
    }
    return route.fulfill({ json: { tokens, auth_required: tokens.length > 0, env_key: false } });
  });
  const section = page.locator("[data-api-access]");
  const status = section.locator("[data-api-access-status]");
  try {
    await page.goto(`${baseURL}/?view=settings`, { waitUntil: "networkidle" });
    await section.waitFor();
    assert.equal(await status.getAttribute("data-api-access-status"), "open");
    assert.match(await section.innerText(), /The API is open/);
    const docs = section.locator("[data-api-docs-link]");
    assert.equal(await docs.getAttribute("href"), "/llms.txt");
    assert.equal(await section.locator("[data-api-token-create]").isDisabled(), true, "a token needs a name");

    await section.locator("[data-api-token-name]").fill("research agent");
    await section.locator("[data-api-token-create]").click();
    const created = section.locator("[data-api-token-created]");
    await created.waitFor();
    assert.equal(await created.locator("[data-api-token-value]").innerText(), "imgs_secret-token-value-abcdef");
    assert.match(await created.innerText(), /not shown again/);
    assert.equal(await status.getAttribute("data-api-access-status"), "required");
    assert.equal(await section.locator("[data-api-token-name]").inputValue(), "");
    const row = section.locator("[data-api-token]");
    assert.equal(await row.count(), 1);
    assert.match(await row.innerText(), /research agent[\s\S]*imgs_…cdef[\s\S]*not used yet/);
    assert.doesNotMatch(await row.innerText(), /secret-token-value/, "the list never shows a token");

    await created.getByRole("button", { name: "Done", exact: true }).click();
    assert.equal(await section.getByText("imgs_secret-token-value-abcdef").count(), 0, "the token is gone after Done");

    // Deleting needs confirmation and explains the effect of removing the last token.
    await row.getByRole("button", { name: "Delete token research agent", exact: true }).click();
    const dialog = page.locator("[data-confirm-dialog]");
    assert.match(await dialog.innerText(), /last token: the API will be open again/);
    await page.locator("[data-confirm-cancel]").click();
    assert.equal(await row.count(), 1, "cancel keeps the token");
    await row.getByRole("button", { name: "Delete token research agent", exact: true }).click();
    await page.locator("[data-confirm-accept]").click();
    await row.waitFor({ state: "detached" });
    assert.equal(await status.getAttribute("data-api-access-status"), "open");

    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, "no horizontal overflow on a phone");
  } finally {
    await page.close();
  }
  console.log("API access checks passed");
}
