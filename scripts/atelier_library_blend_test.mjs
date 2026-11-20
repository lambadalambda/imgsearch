import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { createServer } from '../frontend/node_modules/vite/dist/node/index.js';
const server = await createServer({ root: new URL('../frontend', import.meta.url).pathname, server: { port: 0 } });
await server.listen();
const browser = await chromium.launch({ headless: true });
try {
for (const viewport of [{ width: 390, height: 844 }, { width: 1280, height: 900 }]) {
const page = await browser.newPage({ viewport });
page.setDefaultTimeout(5000);
const requests = [], errors = [], originals = [];
const images = Array.from({ length: 10 }, (_, i) => ({ image_id: i + 1, title: `Library image ${i + 1}`, original_name: `${i + 1}.jpg`, storage_path: `originals/${i + 1}.jpg`, thumbnail_path: `thumbs/${i + 1}.jpg`, width: 400, height: 300, mime_type: 'image/jpeg', index_state: 'indexed', tags: [] }));
const results = images.map(image => ({ ...image, media_type: 'image', distance: 0.1 }));
let searchError;
page.on('pageerror', error => errors.push(error.message));
await page.route('**/media/**', route => {
  if (route.request().url().includes('/originals/')) originals.push(route.request().url());
  return route.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300"/>' });
});
await page.route('**/api/**', route => {
  const path = new URL(route.request().url()).pathname;
  assert.notEqual(path, '/api/upload');
  if (path === '/api/search/by-image') {
    requests.push(route.request().postDataBuffer().toString());
    return route.fulfill(searchError ? { status: searchError.status, json: { error: searchError.message } } : { json: { results, total: results.length } });
  }
  if (path === '/api/images') return route.fulfill({ json: { images, total: images.length } });
  if (path === '/api/videos') return route.fulfill({ json: { videos: [{ ...images[0], image_id: 100, video_id: 900, mime_type: 'video/mp4', preview_path: 'thumbs/video.jpg' }], total: 1 } });
  if (path === '/api/duplicates') return route.fulfill({ json: { groups: [{ items: images.slice(0, 3) }], max_distance: 4, scanned: 3, unhashed: 0 } });
  if (path === '/api/collections/1') return route.fulfill({ json: { id: 1, name: 'Test collection' } });
  if (path === '/api/collections/1/items') return route.fulfill({ json: { items: images.map(image => ({ media_type: 'image', image })), total: images.length, item_count: images.length } });
  return route.fulfill({ json: { results, images: [], videos: [], collections: [], tags: [], total: 0, images_total: 10, standalone_images_total: 10, videos_total: 1, images_indexed: 10 } });
});
const settle = () => page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
const preview = () => page.locator('[data-blend-preview]');
const apply = async () => {
  await Promise.all([page.waitForResponse('**/api/search/by-image?*'), submitButton().click()]);
  await settle();
};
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
  // Select a stored image. Selection must not submit or fetch its original.
  await page.locator('[data-pin-action="blend"]').first().focus();
  await page.keyboard.press('Enter');
  assert.equal(await preview().count(), 1);
  assert.equal(requests.length, 0);
  assert.equal(originals.length, 0);
  await text().fill('warm light');
  await page.getByRole('slider', { name: 'Images / Text balance' }).fill('0.75');
  await apply();
  assert.match(requests[0], /name="image_id"\r\n\r\n\d+/);
  assert.doesNotMatch(requests[0], /name="file"/);
  // Applied references are solid. A new one is marked as pending until Update
  // results, marks its tile, and Discard removes it. Results do not move on desktop.
  assert.equal(await chip(1).getAttribute('data-blend-pending'), null);
  const gridTop = async () => (await page.locator('[data-results-grid]').boundingBox()).y;
  const before = await gridTop();
  await page.locator('[data-pin-action="blend"]').nth(1).click();
  assert.equal(await chip(2).getAttribute('data-blend-pending'), 'true');
  assert.match(await page.locator('[data-blend-pending-note]').innerText(), /1 change not applied/);
  assert.equal(await page.locator('[data-pin-reference="use"]').count() >= 1, true);
  if (viewport.width >= 1280) assert.equal(await gridTop(), before, 'adding a reference does not move the results');
  assert.equal(requests.length, 1);
  await page.locator('[data-blend-discard]').click();
  assert.equal(await preview().count(), 1);
  assert.equal(await page.locator('[data-blend-pending-note]').count(), 0);
  // Edit the draft while results remain tied to the last submission.
  await text().fill('unsent changes');
  await page.getByRole('slider', { name: 'Images / Text balance' }).fill('0.25');
  const resultCards = page.locator('[data-pin-action="blend"]');
  await resultCards.nth(1).click();
  assert.equal(await preview().count(), 2);
  assert.equal(requests.length, 1);
  // The same action again removes the reference; once more adds it back.
  await resultCards.nth(1).click();
  assert.equal(await preview().count(), 1);
  await resultCards.nth(1).click();
  assert.equal(await preview().count(), 2);
  assert.equal(requests.length, 1);
  await page.locator('[data-rail-item="library"]').click();
  await page.locator('[data-pin-action="blend"]').nth(2).click();
  assert.equal(await text().inputValue(), 'unsent changes');
  assert.equal(await page.getByRole('slider', { name: 'Images / Text balance' }).inputValue(), '0.25');
  assert.equal(requests.length, 1);
  // Mixed request and removal.
  await page.locator('input[type=file][accept="image/*"]').setInputFiles({ name: 'extra.png', mimeType: 'image/png', buffer: Buffer.from('ref') });
  assert.equal(await preview().count(), 4);
  await removeRef(2);
  await apply();
  assert.equal((requests[1].match(/name="image_id"/g) || []).length, 2);
  assert.equal((requests[1].match(/name="file";/g) || []).length, 1);
  assert.match(requests[1], /unsent changes/);
  assert.match(requests[1], /0.25/);
  // Lightbox action also edits only the draft.
  await page.locator('[data-pin-media-type="image"] [data-pin-media]').nth(3).click();
  await page.locator('[data-lightbox-action="blend"]').click();
  await page.keyboard.press('Escape');
  await page.locator('[data-lightbox]').waitFor({ state: 'detached' });
  assert.equal(await preview().count(), 4);
  assert.equal(requests.length, 2);
  // Fill to the shared limit. Rejected actions keep the draft intact.
  for (let i = 4; i < 8; i++) await page.locator('[data-pin-action="blend"]').nth(i).click();
  assert.equal(await preview().count(), 8);
  await page.locator('[data-pin-action="blend"]').nth(8).click();
  await page.getByText('Choose up to 8 reference images.', { exact: true }).waitFor();
  assert.equal(await preview().count(), 8);
  assert.equal(requests.length, 2);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  // Back/forward restores the submitted request, not the unsent draft.
  await page.goBack();
  await settle();
  await Promise.all([page.waitForResponse('**/api/search/by-image?*'), page.goForward()]);
  assert.equal(requests.at(-1).replace(/------[^\r\n]+/g, ''), requests[1].replace(/------[^\r\n]+/g, ''));
  assert.equal(await preview().count(), 8);
  for (const status of [404, 409]) {
    searchError = { status, message: status === 404 ? 'Reference image not found.' : 'Reference image is not indexed yet.' };
    await apply();
    await page.getByText(searchError.message, { exact: true }).waitFor();
    assert.equal(await preview().count(), 8, 'server errors retain the draft');
  }
  await page.getByRole('searchbox').fill('unsent search text');
  // Views with no SearchBar must return to Library with the same unsent draft.
  await removeRef(1);
  for (const view of ['collection&collection_id=1', 'duplicates']) {
    await page.evaluate(view => {
      history.pushState(null, '', `?view=${view}`);
      dispatchEvent(new PopStateEvent('popstate'));
    }, view);
    await page.locator('[data-search-form]').waitFor({ state: 'detached' });
    if (view.startsWith('collection')) {
      await page.locator('[data-pin-action="blend"]').first().click();
    } else {
      await page.getByRole('button', { name: 'Open 2.jpg', exact: true }).click();
      await page.locator('[data-lightbox-action="blend"]').click();
    }
    await page.waitForURL(url => !url.search);
    assert.equal(await text().inputValue(), 'unsent search text');
    assert.equal(await page.getByRole('slider', { name: 'Images / Text balance' }).inputValue(), '0.25');
    assert.equal(await preview().count(), 8);
    await removeRef(8);
  }
  const video = page.locator('[data-pin-media-type="video"]');
  await video.waitFor();
  assert.equal(await video.locator('[data-pin-action="blend"]').count(), 1);
  await cancel();
  await video.locator('[data-pin-action="blend"]').click();
  await openChip(1);
  await page.getByText('Uses this video frame', { exact: true }).waitFor();
  await closeChip();
  await apply();
  assert.match(requests.at(-1), /name="image_id"\r\n\r\n100/);
  assert.deepEqual(errors, []);
  console.log(`PASS library Blend selection, mixed multipart, draft retention, history, limits, server errors (${viewport.width}px)`);
} finally { await page.close(); }
}
} finally { await browser.close(); await server.close(); }
