// Optional smoke test against the prepared local demo. See web/README.md.
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { chromium } = require('playwright');

async function check(browser) {
  const context = await browser.newContext({ acceptDownloads: true });
  const page = await context.newPage();
  const errors = [];
  const calls = [];
  page.on('pageerror', error => errors.push(error.message));
  context.on('request', request => {
    const url = new URL(request.url());
    if (url.protocol !== 'blob:' && url.protocol !== 'data:') {
      calls.push([request.method(), url.origin, url.pathname, url.search]);
    }
  });

  const base = 'http://127.0.0.1:' + (process.env.PORT || 8080);
  const sample = path.join(__dirname, '../assets/sample.wav');
  const expected = '我想问我在滨海新区有房。';

  async function run() {
    await page.click('#run');
    await page.waitForSelector('#result:visible, #status.error', { timeout: 120000 });
    assert.ok(await page.isVisible('#result'), await page.textContent('#status'));
    assert.equal((await page.locator('.cue span').allTextContents()).join(''), expected);
  }
  async function save(extension) {
    const [file] = await Promise.all([
      page.waitForEvent('download'),
      page.click('#' + extension),
    ]);
    assert.ok(file.suggestedFilename().endsWith('.' + extension));
    return fs.readFile(await file.path(), 'utf8');
  }

  await page.goto(base);
  await run();
  assert.equal((await save('txt')).trim(), expected);
  assert.match(await save('srt'), /00:00:0\d,\d{3} --> .*\n我/);
  await page.locator('.cue button').last().click();
  await page.waitForFunction(() => !document.querySelector('audio').paused);
  const count = calls.length;
  await context.setOffline(true);
  await page.setInputFiles('#file', sample);
  await page.waitForSelector('#result[hidden]', { state: 'attached' });
  await run();
  assert.equal(calls.length, count);
  await context.setOffline(false);
  await page.reload();
  await run();
  assert.equal(calls.filter(([, , p]) => p.endsWith('.onnx')).length, 1);
  for (const [method, origin, , query] of calls) {
    assert.deepEqual([method, origin, query], ['GET', base, '']);
  }
  assert.deepEqual(errors, []);
  console.log('Sample, downloads, playback, offline input and cached model passed.');
}

(async () => {
  const browser = await chromium.launch();
  try { await check(browser); } finally { await browser.close(); }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
