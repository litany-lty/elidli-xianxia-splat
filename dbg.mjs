// 调试：加载页面，在指定时刻读出闪电探针数据（不抓帧）
import puppeteer from 'puppeteer-core';

const URL = process.env.URL || 'http://127.0.0.1:5173/?capture=1';
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const SIZE = Number(process.env.SIZE || 1024);
const TIMES = (process.env.TIMES || '3.25').split(',').map(Number);

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: 'new',
  args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-webgl', `--window-size=${SIZE},${SIZE}`],
});
const page = await browser.newPage();
await page.setViewport({ width: SIZE, height: SIZE, deviceScaleFactor: 1 });
const logs = [];
page.on('console', (m) => logs.push(`[${m.type()}] ${m.text()}`));
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
await page.goto(URL, { waitUntil: 'load', timeout: 120000 });
await page.waitForFunction('window.__ready === true', { timeout: 180000 });

for (const t of TIMES) {
  await page.evaluate((tt) => window.renderAt(tt), t);
  await new Promise((r) => setTimeout(r, 200));
  const d = await page.evaluate(() => window.__boltDebug());
  console.log(`t=${t}`, JSON.stringify(d));
}
if (logs.length) console.log('--- console ---\n' + logs.slice(0, 30).join('\n'));
await browser.close();
