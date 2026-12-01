// Client-side benchmark, driven by run_browser_bench.mjs. Payloads are fetched with
// Content-Encoding (native gzip/brotli) and decoded to a Float32Array (N x 33 x 4).
/* global protobuf */

let Seq, QSeq;

async function init() {
  const protoText = await (await fetch('/proto/skeleton.proto', { cache: 'no-store' })).text();
  const root = protobuf.parse(protoText).root;
  Seq = root.lookupType('skeletonbench.Sequence');
  QSeq = root.lookupType('skeletonbench.QuantizedSequence');
  return { user_agent: navigator.userAgent };
}

function decodeJson(u8) {
  const obj = JSON.parse(new TextDecoder().decode(u8));
  const n = obj.frames.length, K = obj.landmark_count * obj.attribute_count;
  const values = new Float32Array(n * K);
  const ts = new Uint32Array(n), det = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const f = obj.frames[i], lm = f.landmarks, o = i * K;
    ts[i] = f.timestamp_ms; det[i] = f.detected ? 1 : 0;
    for (let j = 0; j < K; j++) values[o + j] = lm[j];
  }
  return { values, ts, det, n };
}

function decodePb(u8) {
  const msg = Seq.decode(u8);
  const n = msg.frames.length, K = msg.landmarkCount * msg.attributeCount;
  const values = new Float32Array(n * K);
  const ts = new Uint32Array(n), det = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const f = msg.frames[i], lm = f.landmarks, o = i * K;
    ts[i] = f.timestampMs; det[i] = f.detected ? 1 : 0;
    for (let j = 0; j < K; j++) values[o + j] = lm[j];
  }
  return { values, ts, det, n };
}

function decodeQd(u8) {
  const msg = QSeq.decode(u8);
  const n = msg.frameId.length, A = msg.attributeCount, K = msg.landmarkCount * A;
  const values = new Float32Array(n * K);
  const acc = new Float64Array(K);           // integer delta accumulator (exact in float64)
  const step = new Float64Array(K);
  for (let j = 0; j < K; j++) step[j] = (j % A === A - 1) ? msg.visibilityStep : msg.coordStep;
  const d = msg.deltas;
  for (let i = 0; i < n; i++) {
    const o = i * K;
    for (let j = 0; j < K; j++) { acc[j] += d[o + j]; values[o + j] = acc[j] * step[j]; }
  }
  return { values, ts: Uint32Array.from(msg.timestampMs), det: Uint8Array.from(msg.detected, b => (b ? 1 : 0)), n };
}

const DECODERS = { json: decodeJson, protobuf: decodePb, qd_protobuf: decodeQd };

function maxAbsDiff(a, b) {
  if (a.length !== b.length) return Infinity;
  let m = 0;
  for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (d > m) m = d; }
  return m;
}

function sameInts(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

async function fetchBytes(url) {
  const r = await fetch(url, { cache: 'no-store' });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

// every configuration must decode to the same data as uncompressed protobuf
async function verifySequence(seq, qdTol) {
  const ref = decodePb(await fetchBytes(`/payloads/${seq.files.find(
    f => f.representation === 'protobuf' && f.compression === 'none').file}`));
  const out = [];
  for (const f of seq.files) {
    const got = DECODERS[f.representation](await fetchBytes(`/payloads/${f.file}`));
    const err = maxAbsDiff(ref.values, got.values);
    const tol = f.representation === 'qd_protobuf' ? qdTol : 0;
    const ok = got.n === seq.frames && err <= tol && sameInts(ref.ts, got.ts) && sameInts(ref.det, got.det);
    out.push({ representation: f.representation, compression: f.compression, ok, max_abs_error: err });
  }
  return out;
}

function shuffle(a, rnd) {
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

function mulberry32(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function benchSequence(seq, warmup, runs, seed, label = '') {
  const rnd = mulberry32(seed);
  const rows = [];
  for (let round = 0; round < warmup + runs; round++) {
    for (const f of shuffle([...seq.files], rnd)) {
      if (typeof gc === 'function') gc();           // outside the timed window
      const url = `/payloads/${f.file}`;
      const t0 = performance.now();
      const u8 = await fetchBytes(url);              // includes native decompression
      const t1 = performance.now();
      const res = DECODERS[f.representation](u8);
      const t2 = performance.now();
      if (res.values.length === 0 && seq.frames > 0) throw new Error('empty decode');
      if (round >= warmup) {
        rows.push({
          sequence_id: seq.sequence_id, representation: f.representation, compression: f.compression,
          run: round - warmup, fetch_ms: t1 - t0, parse_ms: t2 - t1, total_ms: t2 - t0,
        });
      }
    }
    console.log(`  round ${round + 1}/${warmup + runs} (incl. ${warmup} warm-up), ${label}, ${seq.files.length} configs done`);
  }
  return rows;
}

window.SkBench = { init, verifySequence, benchSequence };
