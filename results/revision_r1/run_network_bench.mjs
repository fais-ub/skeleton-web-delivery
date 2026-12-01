// Exp C (revision R1): time-to-ready under emulated network conditions.
//
// Same page, payloads and serving rules as web/run_browser_bench.mjs, plus CDP
// Network.emulateNetworkConditions per profile (latency = RTT, throughput = Mbit/s * 1e6 / 8
// bytes/s both ways) and Network.setCacheDisabled.
//
//   node results/revision_r1/run_network_bench.mjs [--out DIR] [--profiles c,m,b,f] [--constrained-clips N]
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..', '..');
const WEB = path.join(ROOT, 'web');
const require = createRequire(path.join(WEB, 'package.json'));

function arg(name, def) { const i = process.argv.indexOf(`--${name}`); return i >= 0 ? process.argv[i + 1] : def; }
const OUT = path.resolve(arg('out', HERE));
const SEED = Number(arg('seed', 2027));
const CONSTRAINED_CLIPS = Number(arg('constrained-clips', 0)); // 0 = all
const PROFILES_ALL = [
  { key: 'c', name: 'constrained_1Mbps', mbps: 1, rtt: 300, runs: 3 },
  { key: 'm', name: 'mobile_5Mbps', mbps: 5, rtt: 100, runs: 5 },
  { key: 'b', name: 'broadband_20Mbps', mbps: 20, rtt: 40, runs: 5 },
  { key: 'f', name: 'fast_100Mbps', mbps: 100, rtt: 20, runs: 5 },
];
const sel = arg('profiles', 'f,b,m,c').split(',');
const PROFILES = sel.map(k => PROFILES_ALL.find(p => p.key === k));
const WARMUP = 1;

const PAYLOADS = path.join(ROOT, 'data', 'payloads', 'main');
const PROTOBUF_JS = require.resolve('protobufjs/dist/protobuf.min.js');
const STATIC = {
  '/': [path.join(WEB, 'bench.html'), 'text/html'],
  '/bench.js': [path.join(WEB, 'bench.js'), 'text/javascript'],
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

const manifest = JSON.parse(fs.readFileSync(path.join(PAYLOADS, 'manifest.json'), 'utf8'));
// payload sizes must match the manifest
for (const s of manifest.sequences) for (const f of s.files) {
  const sz = fs.statSync(path.join(PAYLOADS, f.file)).size;
  if (sz !== f.payload_bytes) throw new Error(`payload size mismatch ${f.file}`);
}
const server = http.createServer(serve);
server.keepAliveTimeout = 120000;
await new Promise(r => server.listen(0, '127.0.0.1', r));
const base = `http://localhost:${server.address().port}`;

const { chromium } = require('playwright');
const browser = await chromium.launch({ headless: true, args: ['--js-flags=--expose-gc'] });
const page = await browser.newPage();
page.setDefaultTimeout(0);
page.on('pageerror', e => console.error('[page error]', e));
page.on('console', m => { if (m.text().startsWith('  round ')) console.log(m.text()); });
await page.goto(base + '/');
const env = await page.evaluate(() => window.SkBench.init());
const cdp = await page.context().newCDPSession(page);
await cdp.send('Network.enable');
await cdp.send('Network.setCacheDisabled', { cacheDisabled: true });
env.browser_version = browser.version();
env.node = process.version;
env.playwright_version = JSON.parse(fs.readFileSync(path.join(path.dirname(require.resolve('playwright/package.json')), 'package.json'), 'utf8')).version;
env.protobufjs_version = JSON.parse(fs.readFileSync(path.join(path.dirname(PROTOBUF_JS), '..', 'package.json'), 'utf8')).version;
env.profiles = PROFILES; env.warmup_rounds_per_clip = WARMUP; env.seed = SEED;
env.constrained_clips = CONSTRAINED_CLIPS || manifest.sequences.length;
env.started = new Date().toISOString();
fs.mkdirSync(OUT, { recursive: true });

// correctness check, unthrottled
const verif = [];
for (const [i, seq] of manifest.sequences.entries()) {
  const v = await page.evaluate(([s, tol]) => window.SkBench.verifySequence(s, tol), [seq, manifest.qd_tolerance]);
  if (v.some(r => !r.ok)) throw new Error(`browser verification failed ${seq.sequence_id}`);
  verif.push(...v.map(r => ({ sequence_id: seq.sequence_id, ...r })));
  console.log(`[verify] clip ${i + 1}/${manifest.sequences.length} OK`);
}

const rawPath = path.join(OUT, 'expC_network_timings_raw.csv');
const cols = ['profile', 'sequence_id', 'representation', 'compression', 'run', 'payload_bytes', 'fetch_ms', 'parse_ms', 'total_ms'];
if (!fs.existsSync(rawPath)) fs.writeFileSync(rawPath, cols.join(',') + '\n');
const T0 = Date.now();
for (const [pi, p] of PROFILES.entries()) {
  await cdp.send('Network.emulateNetworkConditions', {
    offline: false, latency: p.rtt,
    downloadThroughput: p.mbps * 1e6 / 8, uploadThroughput: p.mbps * 1e6 / 8,
  });
  let seqs = manifest.sequences;
  if (p.key === 'c' && CONSTRAINED_CLIPS) seqs = seqs.slice(0, CONSTRAINED_CLIPS);
  for (const [i, seq] of seqs.entries()) {
    const label = `profile ${pi + 1}/${PROFILES.length} ${p.name}, clip ${i + 1}/${seqs.length}`;
    const r = await page.evaluate(([s, w, n, sd, lb]) => window.SkBench.benchSequence(s, w, n, sd, lb),
      [seq, WARMUP, p.runs, SEED + 100 * pi + i, label]);
    const size = Object.fromEntries(seq.files.map(f => [`${f.representation}|${f.compression}`, f.payload_bytes]));
    fs.appendFileSync(rawPath, r.map(o => [p.name, `"${o.sequence_id}"`, o.representation, o.compression, o.run,
      size[`${o.representation}|${o.compression}`], o.fetch_ms, o.parse_ms, o.total_ms].join(',')).join('\n') + '\n');
    console.log(`[net] ${label} done, elapsed ${((Date.now() - T0) / 60000).toFixed(1)} min`);
  }
}
await cdp.send('Network.emulateNetworkConditions', { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 });
env.finished = new Date().toISOString();
fs.writeFileSync(path.join(OUT, `expC_browser_environment_${sel.join('')}.json`), JSON.stringify(env, null, 2));
await browser.close();
server.close();
console.log('done ->', rawPath);
