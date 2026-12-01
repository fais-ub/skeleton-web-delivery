// Browser benchmark (headless Chromium via Playwright).
//
//   node run_browser_bench.mjs --tag main
//
// Payloads are served over localhost with Content-Encoding, so the browser decompresses
// natively. Network time is estimated separately in analyze.py.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');

function arg(name, def) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : def;
}
const TAG = arg('tag', 'main');
const RUNS = Number(arg('runs', 30));
const WARMUP = Number(arg('warmup', 3));
const SEED = Number(arg('seed', 2026));

const PAYLOADS = path.join(ROOT, 'data', 'payloads', TAG);
const OUT = path.join(ROOT, 'results', TAG);
const PROTOBUF_JS = process.env.PROTOBUFJS_PATH || require.resolve('protobufjs/dist/protobuf.min.js');

const STATIC = {
  '/': [path.join(HERE, 'bench.html'), 'text/html'],
  '/bench.js': [path.join(HERE, 'bench.js'), 'text/javascript'],
  '/vendor/protobuf.min.js': [PROTOBUF_JS, 'text/javascript'],
  '/proto/skeleton.proto': [path.join(ROOT, 'proto', 'skeleton.proto'), 'text/plain'],
};

function serve(req, res) {
  const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  const headers = { 'Cache-Control': 'no-store' };
  if (STATIC[url]) {
    const [file, type] = STATIC[url];
    res.writeHead(200, { ...headers, 'Content-Type': type });
    return fs.createReadStream(file).pipe(res);
  }
  if (url.startsWith('/payloads/')) {
    const file = path.join(PAYLOADS, url.slice('/payloads/'.length));
    if (!file.startsWith(PAYLOADS) || !fs.existsSync(file)) { res.writeHead(404); return res.end(); }
    if (file.endsWith('.gz')) headers['Content-Encoding'] = 'gzip';
    else if (file.endsWith('.br')) headers['Content-Encoding'] = 'br';
    const body = fs.readFileSync(file);
    res.writeHead(200, { ...headers, 'Content-Type': 'application/octet-stream', 'Content-Length': body.length });
    return res.end(body);
  }
  res.writeHead(404); res.end();
}

async function loadChromium() {
  try { return (await import('playwright')).chromium; } catch { /* fallback */ }
  return (await import(process.env.PLAYWRIGHT_CORE || 'playwright-core')).chromium;
}

const manifest = JSON.parse(fs.readFileSync(path.join(PAYLOADS, 'manifest.json'), 'utf8'));
const QD_TOL = manifest.qd_tolerance;  // from run_python_bench.py
const server = http.createServer(serve);
await new Promise(r => server.listen(0, '127.0.0.1', r));
const base = `http://localhost:${server.address().port}`;

const chromium = await loadChromium();
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.CHROMIUM_PATH || undefined,
  args: ['--js-flags=--expose-gc'],
});
const page = await browser.newPage();
page.setDefaultTimeout(0);
page.on('pageerror', e => console.error('[page error]', e));
page.on('console', m => { if (m.text().startsWith('  round ')) console.log(m.text()); });
await page.goto(base + '/');
const env = await page.evaluate(() => window.SkBench.init());
env.browser_version = browser.version();
env.node = process.version;
try {
  env.protobufjs_version = JSON.parse(fs.readFileSync(
    path.join(path.dirname(PROTOBUF_JS), '..', 'package.json'), 'utf8')).version;
} catch { env.protobufjs_version = null; }
env.runs = RUNS; env.warmup = WARMUP; env.qd_tol = QD_TOL;
fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(path.join(OUT, 'browser_environment.json'), JSON.stringify(env, null, 2));

const rows = [], verif = [];
for (const [i, seq] of manifest.sequences.entries()) {
  process.stdout.write(`[browser] sequence ${i + 1}/${manifest.sequences.length} ${seq.sequence_id} frames=${seq.frames} ... `);
  const v = await page.evaluate(([s, tol]) => window.SkBench.verifySequence(s, tol), [seq, QD_TOL]);
  for (const r of v) verif.push({ sequence_id: seq.sequence_id, ...r });
  const bad = v.filter(r => !r.ok);
  if (bad.length) {
    console.error('\nBrowser verification FAILED:', bad);
    process.exitCode = 1;
    break;
  }
  const r = await page.evaluate(([s, w, n, sd, lb]) => window.SkBench.benchSequence(s, w, n, sd, lb),
    [seq, WARMUP, RUNS, SEED + i, `sequence ${i + 1}/${manifest.sequences.length}`]);
  rows.push(...r);
  console.log(`verification OK, ${r.length} measurements`);
}
await browser.close();
server.close();

function toCsv(list) {
  if (!list.length) return '';
  const cols = Object.keys(list[0]);
  return [cols.join(','), ...list.map(o => cols.map(c => o[c]).join(','))].join('\n') + '\n';
}
fs.writeFileSync(path.join(OUT, 'browser_verification.csv'), toCsv(verif));
if (rows.length) fs.writeFileSync(path.join(OUT, 'browser_timings_raw.csv'), toCsv(rows));
console.log(`Done. Results in ${OUT}`);
