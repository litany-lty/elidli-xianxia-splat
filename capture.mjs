// 无头浏览器逐帧抓取：renderAt(t) 是纯函数 -> 每帧精确、可复现，不受实时掉帧影响
import puppeteer from 'puppeteer-core';
import fs from 'node:fs';
import path from 'node:path';

const URL = process.env.URL || 'http://127.0.0.1:5173/?capture=1';
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const OUT = process.env.OUT || 'frames';
const SIZE = Number(process.env.SIZE || 1024);
const SMOKE = process.argv.includes('--smoke');
const SPARSE = process.env.SPARSE ? process.env.SPARSE.split(',').map(Number) : null;

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: 'new',
  args: [
    '--use-angle=metal',
    '--enable-gpu',
    '--ignore-gpu-blocklist',
    '--enable-webgl',
    '--disable-gpu-vsync',
    `--window-size=${SIZE},${SIZE}`,
  ],
});

const page = await browser.newPage();
await page.setViewport({ width: SIZE, height: SIZE, deviceScaleFactor: 1 });

const logs = [];
page.on('console', (m) => logs.push(`[${m.type()}] ${m.text()}`));
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
page.on('requestfailed', (r) => logs.push(`[reqfail] ${r.url()} ${r.failure()?.errorText}`));

const t0 = Date.now();
await page.goto(URL, { waitUntil: 'load', timeout: 120000 });
await page.waitForFunction('window.__ready === true', { timeout: 180000 });
const loadMs = Date.now() - t0;

const meta = await page.evaluate(() => ({ meta: window.__meta, numSplats: window.__numSplats }));
console.log(`loaded in ${loadMs} ms, splats=${meta.numSplats}`);

const gl = await page.evaluate(() => {
  const c = document.querySelector('canvas');
  const g = c.getContext('webgl2');
  if (!g) return { webgl2: false };
  const ext = g.getExtension('WEBGL_debug_renderer_info');
  return {
    webgl2: true,
    renderer: ext ? g.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'n/a',
  };
});
console.log('GL:', JSON.stringify(gl));

if (SMOKE) {
  fs.mkdirSync(OUT, { recursive: true });
  for (const t of [0, 12.5, 25]) {
    await page.evaluate((tt) => window.renderAt(tt), t);
    await new Promise((r) => setTimeout(r, 400));
    await page.evaluate((tt) => window.renderAt(tt), t);
    await new Promise((r) => setTimeout(r, 400));
    await page.screenshot({ path: path.join(OUT, `smoke_${t}.png`) });
  }
  console.log('smoke frames written');
  if (logs.length) console.log('--- console ---\n' + logs.slice(0, 40).join('\n'));
  await browser.close();
  process.exit(0);
}

fs.mkdirSync(OUT, { recursive: true });
const { duration, fps } = meta.meta;
const total = Math.round(duration * fps);
if (SPARSE) {
  fs.mkdirSync(OUT, { recursive: true });
  console.log(`sparse capture: ${SPARSE.length} frames -> ${OUT}/`);
  for (const f of SPARSE) {
    const t = f / fps;
    await page.evaluate((tt) => window.renderAt(tt), t);
    await new Promise((r) => setTimeout(r, 120));
    await page.evaluate((tt) => window.renderAt(tt), t);
    await new Promise((r) => setTimeout(r, 120));
    await page.screenshot({ path: path.join(OUT, `${String(f).padStart(4, '0')}.png`) });
  }
  console.log('sparse done');
  await browser.close();
  process.exit(0);
}
console.log(`capturing ${total} frames @ ${fps}fps -> ${OUT}/`);

const tStart = Date.now();
for (let f = 0; f < total; f++) {
  const t = f / fps;
  // Spark 的排序是异步的：渲染 -> 等排序落地 -> 再渲染一次，保证截到的是正确排序的结果
  await page.evaluate((tt) => window.renderAt(tt), t);
  await new Promise((r) => setTimeout(r, 90));
  await page.evaluate((tt) => window.renderAt(tt), t);
  await new Promise((r) => setTimeout(r, 90));
  await page.screenshot({ path: path.join(OUT, `${String(f).padStart(4, '0')}.png`) });
  if (f % 60 === 0) {
    const el = (Date.now() - tStart) / 1000;
    console.log(`  frame ${f}/${total}  elapsed ${el.toFixed(1)}s  eta ${((el / (f + 1)) * (total - f - 1)).toFixed(1)}s`);
  }
}
console.log(`done in ${((Date.now() - tStart) / 1000).toFixed(1)}s`);
if (logs.length) console.log('--- console ---\n' + logs.slice(0, 40).join('\n'));
await browser.close();
