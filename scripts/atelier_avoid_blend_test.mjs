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
let releaseSlow, finishSlow;
const slowFinished = new Promise(resolve => { finishSlow = resolve; });
page.on('pageerror', error => errors.push(error.message));
await page.route('**/media/**', route => {
  if (route.request().url().includes('/originals/')) originals.push(route.request().url());
  return route.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300"/>' });
});
await page.route('**/api/**', async route => {
  const path = new URL(route.request().url()).pathname;
  assert.notEqual(path, '/api/upload');
  if (path === '/api/search/by-image') {
    const body = route.request().postDataBuffer().toString();
    requests.push(body);
    const slow = body.includes('slow search');
    if (slow) await new Promise(resolve => { releaseSlow = resolve; });
    const responseResults = body.includes('latest search') || slow
      ? [{ ...results[0], title: slow ? 'Old result' : 'Latest result' }] : results;
    await route.fulfill({ json: { results: responseResults, total: responseResults.length } });
    if (slow) finishSlow();
    return;
  }
  if (path === '/api/images') return route.fulfill({ json: { images, total: images.length } });
  if (path === '/api/videos') return route.fulfill({ json: { videos: [{ ...images[0], image_id: 100, video_id: 900, mime_type: 'video/mp4', preview_path: 'thumbs/video.jpg' }], total: 1 } });
  return route.fulfill({ json: { results, images: [], videos: [], collections: [], tags: [], total: 0, images_total: 10, standalone_images_total: 10, videos_total: 1, images_indexed: 10 } });
});
const settle = () => page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
const preview = () => page.locator('[data-blend-preview]');
const apply = async () => {
  await Promise.all([page.waitForResponse('**/api/search/by-image?*'), page.getByRole('button', { name: /^(Search|Apply) Blend$/ }).click()]);
  await settle();
};
try {
  await page.goto(server.resolvedUrls.local[0]);
  const avoid = () => page.locator('[data-pin-action="avoid-blend"]');
  const role = i => page.getByLabel(`Reference ${i} role`, { exact: true });
  const cancel = () => page.getByRole('button', { name: 'Cancel Blend' }).click();
  // Library can draft Avoid, but needs a Use ref or text before submission.
  await avoid().first().click();
  assert.equal(requests.length, 0);
  assert.equal(await role(1).inputValue(), 'avoid');
  assert.equal(await page.getByRole('button', { name: 'Search Blend', exact: true }).isDisabled(), true);
  await page.getByLabel('Steering text').fill('forest');
  await apply();
  assert.match(requests.at(-1), /name="negative_image_id"\r\n\r\n1/);
  assert.doesNotMatch(requests.at(-1), /name="image_id"/);
  const summary = page.locator('[data-query-image]');
  assert.match(await summary.innerText(), /forest.*Use 0.*Avoid 1/);
  assert.doesNotMatch(await summary.innerText(), /Similar to/);
  assert.equal(await summary.locator('img').count(), 0);
  await page.getByRole('button', { name: 'Remove reference 1', exact: true }).click();
  await page.locator('input[type=file][accept="image/*"]').setInputFiles({ name: 'negative-only.png', mimeType: 'image/png', buffer: Buffer.from('ref') });
  await role(1).selectOption('avoid');
  await apply();
  assert.match(requests.at(-1), /name="negative_file"; filename="negative-only.png"/);
  assert.match(await summary.innerText(), /forest.*Use 0.*Avoid 1/);
  assert.doesNotMatch(await summary.innerText(), /Similar to/);
  assert.equal(await summary.locator('img').count(), 0);
  await page.getByRole('button', { name: 'Remove reference 1', exact: true }).click();
  await avoid().first().click();
  // Same ID changes roles rather than duplicating it. Nothing submits yet.
  await page.locator('[data-pin-action="blend"]').first().click();
  assert.equal(await preview().count(), 1);
  assert.equal(await role(1).inputValue(), 'use');
  await page.getByLabel('Steering text').fill('unsent forest');
  await page.getByRole('slider', { name: 'Images / Text balance' }).fill('0.75');
  await avoid().nth(1).click();
  assert.equal(requests.length, 2);
  assert.equal(await page.getByLabel('Steering text').inputValue(), 'unsent forest');
  assert.equal(await page.getByRole('slider', { name: 'Images / Text balance' }).inputValue(), '0.75');
  // Upload roles use negative_file, not file.
  await page.locator('input[type=file][accept="image/*"]').setInputFiles({ name: 'avoid.png', mimeType: 'image/png', buffer: Buffer.from('ref') });
  await role(3).selectOption('avoid');
  await apply();
  assert.match(requests.at(-1), /name="image_id"\r\n\r\n1/);
  assert.match(requests.at(-1), /name="negative_image_id"\r\n\r\n2/);
  assert.match(requests.at(-1), /name="negative_file"; filename="avoid.png"/);
  assert.doesNotMatch(requests.at(-1), /name="file";/);
  assert.deepEqual(originals, []);
  // Lightbox Avoid edits only the draft.
  await page.locator('[data-pin-media-type="image"] [data-pin-media]').nth(2).click();
  await page.locator('[data-lightbox-more]').click();
  await page.locator('[data-lightbox]').getByRole('button', { name: 'Avoid in Blend', exact: true }).click();
  await page.locator('[data-lightbox]').waitFor({ state: 'detached' });
  assert.equal(await role(4).inputValue(), 'avoid');
  assert.equal(requests.length, 3);
  // Plain text search seeds from the submitted query, not the input draft.
  await cancel();
  await page.getByRole('searchbox').fill('mountains');
  await page.getByRole('searchbox').press('Enter');
  await page.waitForURL('**/?q=mountains');
  await page.getByRole('searchbox').fill('unsent query');
  await avoid().first().click();
  assert.equal(await page.getByLabel('Steering text').inputValue(), 'mountains');
  assert.equal(requests.length, 3);
  // Legacy Similar retains its positive anchor.
  await cancel();
  await page.evaluate(() => {
    history.pushState(null, '', '?similar=1');
    dispatchEvent(new PopStateEvent('popstate'));
  });
  await settle();
  await avoid().nth(1).click();
  assert.equal(await preview().count(), 2);
  assert.equal(await role(1).inputValue(), 'use');
  assert.equal(await role(2).inputValue(), 'avoid');
  await apply();
  assert.match(requests.at(-1), /name="image_id"\r\n\r\n1/);
  assert.match(requests.at(-1), /name="negative_image_id"\r\n\r\n2/);
  // Video frame ID is used in both roles.
  await cancel();
  const video = page.locator('[data-pin-media-type="video"]');
  await video.locator('[data-pin-action="blend"]').click();
  await page.getByText('Uses this video frame', { exact: true }).waitFor();
  await video.locator('[data-pin-media]').click();
  await page.locator('[data-lightbox-more]').click();
  await page.locator('[data-lightbox]').getByRole('button', { name: 'Avoid in Blend', exact: true }).click();
  await page.locator('[data-lightbox]').waitFor({ state: 'detached' });
  assert.equal(await preview().count(), 1);
  assert.equal(await role(1).inputValue(), 'avoid');
  await page.getByLabel('Steering text').fill('motion');
  await apply();
  assert.match(requests.at(-1), /name="negative_image_id"\r\n\r\n100/);
  // History must replay the submitted Avoid fields, not subsequent draft edits.
  const submitted = requests.at(-1);
  await avoid().first().click();
  await page.getByLabel('Steering text').fill('unsent motion');
  await page.getByRole('button', { name: 'Browse Library to add more' }).click();
  await Promise.all([page.waitForResponse('**/api/search/by-image?*'), page.goBack()]);
  await settle();
  assert.equal(requests.at(-1).replace(/------[^\r\n]+/g, ''), submitted.replace(/------[^\r\n]+/g, ''));
  assert.equal(await page.getByLabel('Steering text').inputValue(), 'unsent motion');
  assert.equal(await preview().count(), 2);
  // Late results cannot replace a newer search or reset its unsent draft.
  await page.getByLabel('Steering text').fill('slow search');
  await Promise.all([page.waitForRequest('**/api/search/by-image?*'), page.getByRole('button', { name: 'Apply Blend', exact: true }).click()]);
  await page.getByLabel('Steering text').fill('latest search');
  await apply();
  await page.locator('[data-pin-media][title="Latest result"]').waitFor();
  await page.getByLabel('Steering text').fill('unsent latest');
  releaseSlow();
  await slowFinished;
  await settle();
  assert.equal(await page.locator('[data-pin-media][title="Latest result"]').count(), 1);
  assert.equal(await page.locator('[data-pin-media][title="Old result"]').count(), 0);
  assert.equal(await page.getByLabel('Steering text').inputValue(), 'unsent latest');
  assert.equal(await preview().count(), 2);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  assert.deepEqual(errors, []);
  console.log(`PASS Use/Avoid roles, uploads, video frames, search basis, history, and late responses (${viewport.width}px)`);
} finally { await page.close(); }
}
} finally { await browser.close(); await server.close(); }
