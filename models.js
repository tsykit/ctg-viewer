// Runs the models of data/final/ on one recording. Tabular models are evaluated here; neural ones with ONNX Runtime Web (MIT),
// loaded from this page's own files. Everything stays in the browser.
import {lossOf, median} from './engine.js';
const sig = z => 1 / (1 + Math.exp(-z)), logit = p => Math.log(p / (1 - p)), fr = Math.fround, avg = a => a.reduce((s, v) => s + v, 0) / a.length;
const impute = (x, med) => x.map((v, i) => v == null || Number.isNaN(v) ? med[i] : v);
const walk = (N, x) => { let i = 0; for (;;) { const n = N[i]; if (n[0] < 0) return n[1]; const v = x[n[0]]; i = Number.isNaN(v) || v == null ? n[4] ? n[2] : n[3] : v <= n[1] ? n[2] : n[3] } };
const ONE = {
  svm: (m, x) => { const z = impute(x, m.med).map((v, i) => (v - m.mean[i]) / m.sd[i]); let s = m.b; m.sv.forEach((v, k) => { let d = 0; for (let i = 0; i < z.length; i++) d += (z[i] - v[i]) ** 2; s += m.a[k] * Math.exp(-m.g * d) }); return m.platt[0] * s + m.platt[1] },
  gam: (m, x) => { const z = impute(x, m.med).map((v, i) => (v - m.mean[i]) / m.sd[i]); let s = m.b; z.forEach((v, i) => { const c = m.cur[i], lo = m.lo[i], hi = m.hi[i]; if (!(hi > lo)) { s += c[1]; return } if (v < lo) s += c[1] + (c[1] - c[0]) * (v - lo); else if (v > hi) s += c[301] + (c[302] - c[301]) * (v - hi); else { const h = (v - lo) / (hi - lo) * 300, k = Math.min(299, Math.floor(h)); s += c[k + 1] + (c[k + 2] - c[k + 1]) * (h - k) } }); return s / m.T },
  xgb: (m, x) => { const z = x.map(v => v == null ? NaN : fr(v)); return (m.trees.reduce((s, t) => s + walk(t, z), m.b)) / m.T },
  rf: (m, x) => { const z = impute(x, m.med).map(fr), p = avg(m.trees.map(t => walk(t, z))); return m.platt[0] * Math.log(Math.max(1e-3, p) / Math.max(1e-3, 1 - p)) + m.platt[1] },
  ada: (m, x) => { const z = impute(x, m.med).map(fr), p = sig(m.trees.reduce((s, t) => s + walk(t, z), 0)); return m.platt[0] * Math.log(Math.max(1e-3, p) / Math.max(1e-3, 1 - p)) + m.platt[1] },
};
export const linear = (m, x) => { const c = impute(x, m.med).map((v, i) => (v - m.mean[i]) / m.sd[i] * m.coef[i]); return {c, b: m.b, lp: c.reduce((s, v) => s + v, m.b)} };
export const tabular = (m, x) => m.kind == 'lin' ? linear(m, x).lp : avg(m.mem.map(q => { const z = ONE[m.kind](q, x); return logit(Math.min(1 - 1e-6, Math.max(1e-6, sig(z)))) }));
// change in log-odds when one finding is set to the training median, as in train_designs.py
export const effects = (m, x) => { const b = tabular(m, x); return {lp: b, var: x.map((_, i) => b - tabular(m, x.map((v, j) => j == i ? m.med[j] : v)))} };

// ---------------------------------------------------------------- neural designs
let rt = null; const nets = {};
const get = async (f, on) => { const r = await fetch(f); if (!r.ok) throw new Error(f); return r };
export async function runtime() {
  return rt ??= (async () => { const o = await import('./ort.js'); o.env.wasm.wasmBinary = await (await get('ort.wasm')).arrayBuffer(); o.env.wasm.numThreads = 1; return o })().catch(e => { rt = null; throw e });
}
const session = id => nets[id] ??= (async () => { const o = await runtime(), s = await (await get(`data/final/${id}.json`)).json(); return o.InferenceSession.create(Uint8Array.from(atob(s), c => c.charCodeAt(0))) })().catch(e => { delete nets[id]; throw e });

const down = (x, k) => { const n = x.length / k, v = new Float32Array(n), m = new Float32Array(n), any = new Float32Array(n); for (let i = 0; i < n; i++) { let s = 0, c = 0; for (let j = i * k; j < i * k + k; j++) if (!Number.isNaN(x[j])) { s += x[j]; c++ } if (c) v[i] = s / c; m[i] = c / k >= .5 ? 1 : 0; any[i] = c ? 1 : 0 } return {v, m, any} };
const med = x => { const g = x.filter(v => !Number.isNaN(v)); return g.length ? median(g) : 0 };
// the trace, then copies with a 5-minute part or a whole channel flattened to the recording's median; last: no signal loss
function copies(f, u) {
  const a = med(f), b = med(u), o = [[f, u]], flat = (x, m, s, e) => x.map((v, i) => i >= s && i < e && !Number.isNaN(v) ? m : v);
  for (const c of [0, 1]) { for (let s = 0; s < 12; s++) o.push(c ? [f, flat(u, b, s * 1200, s * 1200 + 1200)] : [flat(f, a, s * 1200, s * 1200 + 1200), u]); o.push(c ? [f, flat(u, b, 0, 14400)] : [flat(f, a, 0, 14400), u]) }
  return o;
}
function tensor(id, L) { // the authors' scaling: heart rate and contractions with their masks
  const k = id == 'mcnn' || id == 'fhrlinet' ? 16 : 4, n = 14400 / k, x = new Float32Array(L.length * 4 * n);
  L.forEach(([f, u, whole], b) => { const F = down(f, k), U = down(u, k), at = (c, v) => x.set(v, (b * 4 + c) * n), poor = id == 'mcnn' && avg([...U.m]) < .5;
    // a grid point counts as signal when at least half of its samples are; otherwise it is zero, the scaled centre
    at(0, F.v.map((v, i) => F.m[i] ? (v - 140) / 30 : whole ? (whole[0] - 140) / 30 : 0)); at(1, whole ? F.m.map(() => 1) : F.m); at(2, U.v.map((v, i) => poor ? 0 : U.m[i] ? (v - 20) / 30 : whole ? (whole[1] - 20) / 30 : 0)); at(3, whole ? U.m.map(() => 1) : U.m) });
  return {x, dims: [L.length, 4, n]};
}
const quality = f => Array.from({length: 10}, (_, w) => 1 - lossOf(f, w * 1200, w * 1200 + 3600));
export async function neural(id, f, u) { // f, u: the cleaned last hour at 4 Hz (engine.cleanA)
  const o = await runtime(), s = await session(id), T = (x, d) => new o.Tensor('float32', x, d);
  if (id == 'challenge') return challenge(o, s, f);
  let L = copies(f, u); const fm = id == 'ctgfm'; if (!fm && id != 'mcnn' && id != 'fhrlinet') L.push([f, u, [med(f), med(u)]]);
  const y = [];
  for (let i = 0; i < L.length; i += 7) { // small batches keep a phone's memory use low
    const P = L.slice(i, i + 7), feed = {};
    if (fm) { const x = new Float32Array(P.length * 14400); P.forEach(([f, u], b) => { const F = down(f, 4), U = down(u, 4); [F.v, U.v, F.any, U.any].forEach((v, c) => x.set(v, (b * 4 + c) * 3600)) }); feed.x = T(x, [P.length, 4, 3600]) }
    else { const {x, dims} = tensor(id, P); feed.x = T(x, dims); if (id == 'mcnn') { const q = quality(f); feed.q = T(Float32Array.from(P.flatMap(() => q)), [P.length, 10]) } }
    y.push(...(await s.run(feed)).y.data); await new Promise(r => setTimeout(r));
  }
  let loss = 0; if (id == 'mcnn') { const {x, dims} = tensor(id, [[f, u]]); loss = y[0] - (await s.run({x: T(x, dims), q: T(new Float32Array(10).fill(1), [1, 10])})).y.data[0] } else if (y.length > 27) loss = y[0] - y[27];
  const d = y.map(v => y[0] - v), one = id == 'fhrlinet';
  return {lp: y[0], seg: [d.slice(1, 13), one ? Array(12).fill(0) : d.slice(14, 26)], chan: [d[13], one ? 0 : d[26], loss]};
}
async function challenge(o, s, f) {
  const x = f.slice(-4800), ok = v => v >= 50 && v <= 210, m = med(x), L = [x, ...[0, 1, 2, 3].map(k => x.map((v, i) => i >= k * 1200 && i < k * 1200 + 1200 && !Number.isNaN(v) ? m : v)), x.map(v => Number.isNaN(v) ? v : m)];
  const X = new Float32Array(6 * 4800); L.forEach((v, b) => { const y = new Float32Array(4800); let l = -1; for (let i = 0; i < 4800; i++) if (ok(v[i])) { if (l < 0) y.fill(v[i], 0, i); else for (let j = l + 1; j < i; j++) y[j] = v[l] + (v[i] - v[l]) * (j - l) / (i - l); y[i] = v[i]; l = i } y.fill(l < 0 ? 140 : v[l], l + 1); X.set(y, b * 4800) });
  const r = await s.run({x: new o.Tensor('float32', X, [6, 4800])}), y = [...r.y.data], c = [...r.c.data].slice(0, 4800).map(Number);
  // events as the authors count them: gaps up to 5 s joined, at least 15 s long
  const lab = c.slice(), count = k => { const ix = []; lab.forEach((v, i) => v == k && ix.push(i)); if (!ix.length) return; const g = [[ix[0], ix[0]]]; for (const i of ix.slice(1)) i - g.at(-1)[1] > 21 ? g.push([i, i]) : g.at(-1)[1] = i; for (const [a, b] of g) if (b + 1 - a >= 60) lab.fill(k, a, b + 1); else for (let i = a; i <= b; i++) if (lab[i] == k) lab[i] = 0 };
  count(1); count(2); const runsOf = k => lab.reduce((n, v, i) => n + (v == k && lab[i - 1] != k), 0);
  const d = y.map(v => y[0] - v);
  return {lp: y[0], seg: [[...Array(8).fill(0), ...d.slice(1, 5)], Array(12).fill(0)], chan: [d[5], 0, 0], ev: [runsOf(1), runsOf(2), 100 * lossOf(x)]};
}
