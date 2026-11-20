import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { createServer } from '../frontend/node_modules/vite/dist/node/index.js';
const server = await createServer({ root: new URL('../frontend', import.meta.url).pathname, server: { port: 0 } });
await server.listen();
const browser = await chromium.launch({ headless: true });
const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
page.setDefaultTimeout(4000);
await page.addInitScript(() => {
  const fetch = window.fetch.bind(window);
  window.fetch = (url, init) => fetch(url, String(url).includes('/api/search/by-image') ? { ...init, signal: undefined } : init);
});
const requests = [];
const errors = [];
page.on('pageerror', error => errors.push(error.message));
await page.route('**/api/**', route => {
  const path = new URL(route.request().url()).pathname;
  assert.notEqual(path, '/api/upload');
  if (path === '/api/search/by-image') requests.push(route.request().postDataBuffer().toString());
  return route.fulfill({ json: { images: [], videos: [], results: [], tags: [], total: 0, images_total: 0, standalone_images_total: 0, videos_total: 0, images_indexed: 0 } });
});
const file = name => ({ name, mimeType: 'image/png', buffer: Buffer.from([1, 2, 3]) });
const settle = () => page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
const text = () => page.getByRole('searchbox');
const submitButton = () => page.locator('[data-blend-submit]');
const chip = i => page.locator('[data-blend-chip]').nth(i - 1);
const roleOf = i => chip(i).getAttribute('data-blend-role');
const openChip = async i => { if (await chip(i).getAttribute('aria-expanded') !== 'true') await chip(i).click(); };
const closeChip = () => page.keyboard.press('Escape');
const setRole = async (i, role) => {
  await openChip(i);
  await page.locator('[data-blend-popover]').getByRole('button', { name: role === 'avoid' ? 'Less like this' : 'More like this', exact: true }).click();
  await closeChip();
};
const removeRef = async i => { await openChip(i); await page.getByRole('button', { name: `Remove reference ${i}`, exact: true }).click(); };
// Drop the applied query or the unsent draft, then go to the Library.
const cancel = async () => {
  if (await page.locator('[data-query-image-clear]').count()) await page.locator('[data-query-image-clear]').click();
  else if (await page.locator('[data-blend-discard]').count()) await page.locator('[data-blend-discard]').click();
  await page.locator('[data-rail-item="library"]').click();
};
try {
  await page.goto(server.resolvedUrls.local[0]);
  const picker = page.locator('input[type=file][accept="image/*"]');
  await picker.setInputFiles(Array.from({ length: 9 }, (_, i) => file(`invalid${i}.png`)));
  await page.getByText('Choose up to 8 reference images.').waitFor();
  assert.equal(requests.length, 0, 'invalid initial selection does not search');
  await picker.setInputFiles(file('a.png'));
  await page.waitForResponse('**/api/search/by-image?*');
  assert.equal(requests.length, 1, 'initial single selection searches immediately');
  await picker.setInputFiles([file('b.png'), file('c.png')]);
  await text().fill('blue sky');
  const slider = page.getByRole('slider', { name: 'Images / Text balance' });
  await slider.fill('0.75');
  await settle();
  assert.equal(requests.length, 1, 'draft edits do not search');
  await submitButton().click();
  await page.waitForResponse('**/api/search/by-image?*');
  assert.equal(requests.length, 2);
  assert.equal((requests[1].match(/name="file";/g) || []).length, 3);
  assert.match(requests[1], /blue sky/);
  assert.match(requests[1], /0.75/);
  await page.goBack();
  await page.locator('[data-query-image]').waitFor({ state: 'detached' });
  assert.equal(requests.length, 2, 'old Blend must not use edited query');
  await page.goForward();
  await page.waitForResponse('**/api/search/by-image?*');
  assert.equal(requests[2].replace(/------[^\r\n]+/g, ''), requests[1].replace(/------[^\r\n]+/g, ''));
  await removeRef(2);
  await settle();
  assert.equal(requests.length, 3);
  assert.equal(await page.locator('[data-blend-preview]').count(), 2);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  for (const kind of ['paste', 'drop']) {
    await page.locator('[data-search-form]').evaluate((form, kind) => {
      const transfer = new DataTransfer();
      transfer.items.add(new File(['ref'], `${kind}.png`, { type: 'image/png' }));
      form.dispatchEvent(kind === 'paste'
        ? new ClipboardEvent('paste', { bubbles: true, cancelable: true, clipboardData: transfer })
        : new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: transfer }));
    }, kind);
  }
  assert.equal(await page.locator('[data-blend-preview]').count(), 4);
  await picker.setInputFiles(Array.from({ length: 5 }, (_, i) => file(`extra${i}.png`)));
  await page.getByText('Choose up to 8 reference images.').waitFor();
  assert.equal(await page.locator('[data-blend-preview]').count(), 4, 'invalid append leaves references intact');
  assert.equal(requests.length, 3);
  // A new submission supersedes a held request, including steering-only edits.
  let release;
  const held = new Promise(resolve => { release = resolve; });
  let received;
  const started = new Promise(resolve => { received = resolve; });
  await page.route('**/api/search/by-image?*', async route => {
    await page.unroute('**/api/search/by-image?*');
    received();
    await held;
    await route.fulfill({ json: { results: [], total: 999 } }).catch(() => {});
  });
  await submitButton().click();
  await started;
  await text().fill('new steering');
  await submitButton().click();
  await page.waitForResponse('**/api/search/by-image?*');
  const staleResponse = page.waitForResponse(async response =>
    response.url().includes('/api/search/by-image') && (await response.json()).total === 999);
  release();
  await staleResponse;
  await settle();
  assert.doesNotMatch(await page.locator('[data-results-meta]').innerText(), /999/);
  await page.reload();
  await page.waitForURL(url => !url.search);
  const beforeMulti = requests.length;
  await picker.setInputFiles([file('fresh-a.png'), file('fresh-b.png')]);
  await settle();
  assert.equal(requests.length, beforeMulti, 'initial multiple selection needs Search');
  assert.equal(await slider.count(), 0, 'no balance control without text');
  await submitButton().click();
  await page.waitForResponse('**/api/search/by-image?*');
  assert.equal((requests.at(-1).match(/name="file";/g) || []).length, 2);
  assert.doesNotMatch(requests.at(-1), /name="text_weight"/);
  assert.deepEqual(errors, []);
  console.log('PASS Blend draft, multipart, history, mobile');
} finally { await browser.close(); await server.close(); }
