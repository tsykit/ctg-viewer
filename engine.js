// CTG measurements in the browser: JavaScript versions of this project's Python (ctgharmony) and of the cleaning and
// feature code of Akdagli et al. 2026 (github.com/A3301/ctg-transparent-models, MIT). check_engine.py compares the two.
// Signals are 4 Hz arrays. NaN means no signal. Nothing here talks to the network.
const FS = 4, WIN = 14400, nan = Number.isNaN, fin = Number.isFinite;
const arr = (n, f) => Float64Array.from({length: n}, (_, i) => f(i));
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const sorted = a => Float64Array.from(a).sort();
const quant = (s, q) => { const h = (s.length - 1) * q, i = Math.floor(h); return i + 1 < s.length ? s[i] + (s[i + 1] - s[i]) * (h - i) : s[i] };
const pct = (a, p) => quant(sorted(a), p / 100);
export const median = a => quant(sorted(a), .5);
const evenRound = x => { const r = Math.round(x); return Math.abs(x % 1) === .5 && r % 2 ? r - 1 : r };
export const runs = (n, f) => { const o = []; let s = -1; for (let i = 0; i <= n; i++) { const v = i < n && f(i); if (v && s < 0) s = i; if (!v && s >= 0) { o.push([s, i]); s = -1 } } return o };
export const lossOf = (x, a = 0, b = x.length) => { let k = 0; for (let i = a; i < b; i++) k += nan(x[i]); return k / (b - a) };

export function fillLinear(x) { // straight lines over every gap, flat at the ends
  const y = Float64Array.from(x); let last = -1, ok = 0;
  for (const v of x) ok += !nan(v);
  if (ok < 2) return y;
  for (let i = 0; i < x.length; i++) if (!nan(x[i])) { if (last < 0) y.fill(x[i], 0, i); else for (let j = last + 1; j < i; j++) y[j] = x[last] + (x[i] - x[last]) * (j - last) / (i - last); last = i }
  return y.fill(x[last], last + 1);
}
// centred rolling statistic with the pandas window for even sizes: [i - w/2, i + w/2 - 1]
function rolling(x, w, least, stat) {
  const n = x.length, out = new Float64Array(n).fill(NaN), buf = new Float64Array(w + 1), off = (w - 1) >> 1; let m = 0, hi = 0, lo = 0;
  const find = v => { let a = 0, b = m; while (a < b) { const c = (a + b) >> 1; buf[c] < v ? a = c + 1 : b = c } return a };
  for (let i = 0; i < n; i++) {
    for (; hi < Math.min(n, i + off + 1); hi++) if (!nan(x[hi])) { const k = find(x[hi]); buf.copyWithin(k + 1, k, m); buf[k] = x[hi]; m++ }
    for (; lo < i + off + 1 - w; lo++) if (!nan(x[lo])) { const k = find(x[lo]); buf.copyWithin(k, k + 1, m); m-- }
    if (m >= least && m) out[i] = stat(buf, m);
  }
  return out;
}
const mid = (b, m) => m % 2 ? b[m >> 1] : (b[m / 2 - 1] + b[m / 2]) / 2;
const low10 = (b, m) => { const h = (m - 1) * .1, i = Math.floor(h); return i + 1 < m ? b[i] + (b[i + 1] - b[i]) * (h - i) : b[i] };
function rollMean(x, w, least) { const n = x.length, off = (w - 1) >> 1, S = new Float64Array(n + 1), C = new Int32Array(n + 1); for (let i = 0; i < n; i++) { const o = !nan(x[i]); S[i + 1] = S[i] + (o ? x[i] : 0); C[i + 1] = C[i] + o } return arr(n, i => { const a = Math.max(0, i + off + 1 - w), b = Math.min(n, i + off + 1), c = C[b] - C[a]; return c >= least ? (S[b] - S[a]) / c : NaN }) }

// scipy.signal.find_peaks with distance, prominence and width
function findPeaks(x, {distance, prominence, width, rel}) {
  let pk = []; const n = x.length;
  for (let i = 1; i < n - 1; i++) if (x[i - 1] < x[i]) { let j = i + 1; while (j < n - 1 && x[j] === x[i]) j++; if (x[j] < x[i]) { pk.push((i + j - 1) >> 1); i = j - 1 } }
  const keep = pk.map(() => true), order = pk.map((_, i) => i).sort((a, b) => x[pk[a]] - x[pk[b]] || a - b);
  for (let q = order.length - 1; q >= 0; q--) { const j = order[q]; if (!keep[j]) continue; for (let k = j - 1; k >= 0 && pk[j] - pk[k] < distance; k--) keep[k] = false; for (let k = j + 1; k < pk.length && pk[k] - pk[j] < distance; k++) keep[k] = false }
  const out = [];
  for (const p of pk.filter((_, i) => keep[i])) {
    let lb = p, rb = p, lm = x[p], rm = x[p];
    for (let i = p; i >= 0 && x[i] <= x[p]; i--) if (x[i] < lm) { lm = x[i]; lb = i }
    for (let i = p; i < n && x[i] <= x[p]; i++) if (x[i] < rm) { rm = x[i]; rb = i }
    const pr = x[p] - Math.max(lm, rm); if (pr < prominence) continue;
    const h = x[p] - pr * rel; let i = p; while (lb < i && h < x[i]) i--; let l = i; if (x[i] < h) l += (h - x[i]) / (x[i + 1] - x[i]);
    i = p; while (i < rb && h < x[i]) i++; let r = i; if (x[i] < h) r -= (h - x[i]) / (x[i - 1] - x[i]);
    if (r - l >= width[0] && r - l <= (width[1] ?? 1 / 0)) out.push({p, l, r, pr});
  }
  return out;
}

// ---------------------------------------------------------------- JSOG levels (ctgharmony/jsog.py)
export const COLS = ['none', 'early', 'variable_mild', 'variable_severe', 'late_mild', 'late_severe', 'prolonged_mild', 'prolonged_severe'];
export const cleanJ = (fhr, uc) => ({f: Float64Array.from(fhr, v => v >= 50 && v <= 240 ? Math.fround(v) : NaN), u: cleanUcJ(uc)});
function cleanUcJ(uc) { const u = Float64Array.from(uc, v => v >= 0 && v <= 127 ? Math.fround(v) : NaN); for (const [s, e] of runs(u.length, i => u[i] === 0)) if (e - s > 1200) u.fill(NaN, s, e); return u }
function gapMax(ok, s, e) { let g = 0, c = 0; for (let i = s; i < e; i++) { c = ok[i] ? 0 : c + 1; if (c > g) g = c } return g / FS }
const baseCurve = (f, w, p, q, passes) => { let b = rolling(f, w, Math.floor(w / p), mid); for (let k = 0; k < passes; k++) b = rolling(arr(f.length, i => Math.abs(f[i] - b[i]) <= 15 ? f[i] : NaN), w, Math.floor(w / q), mid); return fillLinear(b) };
const above = (d, amp, ok) => runs(d.length, i => d[i] > 0).filter(([s, e]) => { if ((e - s) / FS < 15) return false; let v = 0, m = -1 / 0; for (let i = s; i < e; i++) if (ok[i]) { v++; if (d[i] > m) m = d[i] } return v / (e - s) >= .8 && gapMax(ok, s, e) <= 15 && m >= amp });
export function jsog(f, u, table) {
  const n = f.length, base = baseCurve(f, 2400, 8, 10, 3), ok = Array.from(f, v => !nan(v)), x = fillLinear(f), xs = rolling(x, 20, 1, mid);
  let con = [];
  if (lossOf(u) <= .95) { const a = rollMean(u, 60, 20), t = rolling(a, 1200, 240, low10), y = arr(n, i => a[i] - t[i]); con = findPeaks(y.map(v => nan(v) ? 0 : v), {distance: 240, prominence: 10, width: [120], rel: .8}).filter(c => !nan(y[c.p])).map(c => ({s: Math.trunc(c.l), p: c.p, e: Math.trunc(c.r)})) }
  const dec = [];
  for (const [s, e] of above(arr(n, i => base[i] - x[i]), 10, ok)) {
    const dur = (e - s) / FS; if (dur >= 600) continue;
    let k = -1; for (let i = s; i < e; i++) if (ok[i] && (k < 0 || xs[i] < xs[k])) k = i;
    const nadir = xs[k], amp = base[k] - nadir, on = (k - s) / FS, ov = con.filter(c => c.s <= e && c.e >= s), near = ov.reduce((m, c) => m && Math.abs(m.p - k) <= Math.abs(c.p - k) ? m : c, null), lag = near ? (k - near.p) / FS : NaN;
    const type = dur >= 120 ? 'prolonged' : on < 30 ? 'variable' : !nan(lag) ? lag <= 15 ? 'early' : 'late' : 'variable';
    if (amp < 15 && type != 'early' && type != 'late') continue;
    const bad = type == 'late' ? amp >= 15 : type == 'variable' ? (nadir < 70 && dur >= 30) || (nadir >= 70 && nadir < 80 && dur >= 60) : nadir < 80;
    dec.push({s, e, k, type, sev: type == 'early' ? '' : bad ? 'severe' : 'mild'});
  }
  const ev = new Uint8Array(n); for (const [s, e] of above(arr(n, i => x[i] - base[i]), 15, ok)) ev.fill(1, s, e); for (const d of dec) ev.fill(1, d.s, d.e);
  let B = []; for (let e = n; e > 0; e -= 2400) B.unshift([Math.max(0, e - 2400), e]); if (B.length && B[0][1] - B[0][0] < 1200) B.shift();
  let prev = NaN; const w = [];
  for (const [s, e] of B) {
    const pick = (a, b) => { const o = []; for (let i = a; i < b; i++) if (!ev[i] && ok[i]) o.push(f[i]); return o };
    const st = pick(s, e), cr = st.length < 480, b = cr ? prev : 5 * evenRound(median(st) / 5); if (!cr) prev = b;
    const am = []; for (let m = s; m + 240 <= e; m += 240) { const g = pick(m, m + 240); if (g.length >= 120) { const q = sorted(g); am.push(quant(q, .95) - quant(q, .05)) } }
    const amp = am.length ? median(am) : NaN, loss = lossOf(f, s, e), cols = dec.filter(d => d.k >= s && d.k < e).map(d => d.type == 'early' ? 'early' : d.type + '_' + d.sev);
    const bc = nan(b) ? null : b < 80 ? 'severe_brady' : b < 110 ? 'bradycardia' : b > 160 ? 'tachycardia' : 'normal', v = nan(amp) ? null : amp <= 2 ? 'absent' : amp <= 5 ? 'decreased' : amp <= 25 ? 'normal' : 'increased';
    const D = {}; for (const c of COLS) { const k = cols.filter(z => z == c).length; if (k) D[c] = k }
    let L = null, y = null; if (loss <= .5 && bc && v) { const row = table.find(r => r.v == v && r.b == bc).L, of = c => row[COLS.indexOf(c)]; L = Math.max(row[0], ...cols.map(of)); y = row[0] == L ? ['none'] : Object.keys(D).filter(c => of(c) == L) }
    w.push({s, e, L, loss: Math.round(loss * 100), b: nan(b) ? null : b, y, bc, v, amp: nan(amp) ? null : +amp.toFixed(1), cr: +cr, nc: lossOf(u, s, e) <= .5 ? con.filter(c => c.p >= s && c.p < e).length : null, d: D});
  }
  return {w, d: dec.map(d => [d.s, d.e, d.type, d.sev]), k: con.map(c => c.p)};
}

// ---------------------------------------------------------------- DeepCTG 1.0 (ctgharmony/features.py), last 30 minutes
export function deepctg(f) {
  f = f.slice(-7200); if (f.length < 7200 || lossOf(f) > .5) return null;
  const b = baseCurve(f, 1200, 4, 8, 2), x = fillLinear(f), n = f.length, get = g => runs(n, i => g * (x[i] - b[i]) > 0).filter(([s, e]) => { let m = -1 / 0; for (let i = s; i < e; i++) m = Math.max(m, g * (x[i] - b[i])); return e - s >= 60 && m >= 15 });
  const area = (L, g) => L.reduce((t, [s, e]) => { for (let i = s; i < e; i++) t += g * (x[i] - b[i]); return t }, 0) / 240, a = get(1), d = get(-1);
  return {x: [Math.min(...b), Math.max(...b), area(a, 1), area(d, -1)], z: {b: Array.from(b).filter((_, i) => i % 40 == 0), a, d}};
}

// ---------------------------------------------------------------- cleaning, FIGO findings and heart rate variation of Akdagli et al.
function shortGaps(x) { const y = Float64Array.from(x), n = y.length; for (const [s, e] of runs(n, i => nan(x[i]))) if (s && e < n && e - s <= 60) for (let i = s; i < e; i++) y[i] = y[s - 1] + (x[e] - y[s - 1]) * (i - s + 1) / (e - s + 1); return y }
export function cleanA(fhr, uc) {
  const n = fhr.length, x = Float64Array.from(fhr, v => v >= 50 && v <= 210 ? v : NaN); let s = -1;
  const cut = (a, b) => { if (a >= 0 && b - a < 20) x.fill(NaN, a, b) }, o = Float64Array.from(x);
  for (let i = 0; i <= n; i++) { const v = i < n && !nan(o[i]); if (s >= 0 && (!v || Math.abs(o[i] - o[i - 1]) > 25)) { cut(s, i); s = -1 } if (v && s < 0) s = i }
  const u = Float64Array.from(uc, v => v >= 0 ? v : NaN); for (const [a, b] of runs(n, i => u[i] === 0)) if (b - a >= 40) u.fill(NaN, a, b);
  const z = u.map(v => nan(v) ? 0 : v), ext = g => { const q = [], r = new Float64Array(n), at = i => z[Math.min(n - 1, Math.max(0, i))]; let h = 0; for (let j = -120; j < n + 119; j++) { const v = at(j); while (q.length > h && g * at(q[q.length - 1]) <= g * v) q.pop(); q.push(j); const i = j - 119; if (i >= 0) { while (q[h] < i - 120) h++; r[i] = at(q[h]) } } return r };
  const hi = ext(1), lo = ext(-1), uu = Float64Array.from(u); for (const [a, b] of runs(n, i => hi[i] - lo[i] <= 1 && !nan(uu[i]))) if (b - a >= 240) u.fill(NaN, a, b);
  const tail = y => { const o = new Float64Array(WIN).fill(NaN), t = y.slice(-WIN); o.set(t, WIN - t.length); return o };
  return {f: tail(shortGaps(x)), u: tail(shortGaps(u))};
}
function figoBase(f) {
  const n = f.length, c = [], est = [];
  for (let k = 0; k < n; k += 40) {
    const g = []; for (let i = Math.max(0, k - 1200); i < Math.min(n, k + 1200); i++) if (!nan(f[i])) g.push(f[i]);
    if (g.length < 240) continue; let b = median(g);
    for (let p = 0; p < 2; p++) { let t = 0, m = 0; for (const v of g) if (Math.abs(v - b) <= 10) { t += v; m++ } if (m < 120) break; b = t / m }
    c.push(k); est.push(b);
  }
  const y = new Float64Array(n).fill(NaN); c.forEach((k, i) => y[k] = est[i]);
  return c.length == 1 ? y.fill(est[0]) : fillLinear(y);
}
function figoEvents(f, b, g) {
  const n = f.length, d = arr(n, i => g * (f[i] - b[i])), out = [];
  for (let [s, e] of runs(n, i => d[i] > 15)) { const t = (e - s) / FS; if (t < 15 || (g > 0 && t > 600)) continue; while (s > 0 && d[s - 1] > 0) s--; while (e < n && d[e] > 0) e++; const l = out.at(-1); if (l && s <= l.s1) l.s1 = Math.max(l.s1, e); else out.push({s0: s, s1: e}) }
  return out.map(({s0: s, s1: e}) => { let p = s, a = 0; for (let i = s; i < e; i++) if (!nan(d[i])) { a += d[i]; if (d[i] > d[p]) p = i } return {s, e, p, dur: (e - s) / FS, depth: d[p], area: a / FS, on: (p - s) / FS} });
}
function welchBands(f) {
  const N = 1024, x = fillLinear(f), mu = mean(x), w = arr(N, i => .5 - .5 * Math.cos(2 * Math.PI * i / N)), U = w.reduce((s, v) => s + v * v, 0) * FS, P = new Float64Array(40); let m = 0;
  for (let s = 0; s + N <= x.length; s += 512, m++) { const g = arr(N, i => x[s + i] - mu), a = mean(g); for (let k = 1; k < 40; k++) { let r = 0, q = 0; for (let i = 0; i < N; i++) { const v = (g[i] - a) * w[i], t = 2 * Math.PI * (k * i % N) / N; r += v * Math.cos(t); q += v * Math.sin(t) } P[k] += 2 * (r * r + q * q) / U } }
  let v = 0, l = 0; const df = FS / N; for (let k = 1; k < 40; k++) { const h = k * df; if (h <= .03) v += P[k] / m * df; else if (h <= .15) l += P[k] / m * df } return [Math.log(v + 1e-9), Math.log(l + 1e-9)];
}
const longest = x => Math.max(0, ...runs(x.length, i => nan(x[i])).map(([s, e]) => e - s)) / FS;
export const VARS = ['baseline', 'stv_ms', 'ltv_ms', 'var_amp_median', 'reduced_var_min', 'increased_var_min', 'n_acc', 'n_dec', 'n_dec_early', 'n_dec_late', 'n_dec_variable', 'n_dec_prolonged', 'n_dec_other', 'dec_total_min', 'dec_max_s', 'dec_area', 'dec_max_depth', 'late_frac_contr', 'variable_frac_contr', 'early_frac_contr', 'any_dec_frac_contr', 'sinusoidal_min', 'uc_per_10min', 'vlf', 'lf', 'sd2', 'fhr_missing', 'uc_missing', 'fhr_longest_gap_s', 'uc_longest_gap_s'];
export function findings({f, u}) { // the 30 numbers, in the order of VARS
  const n = WIN, b = figoBase(f), acc = figoEvents(f, b, 1), dec = figoEvents(f, b, -1), sum = (a, g) => a.reduce((s, v) => s + g(v), 0), ucOk = (s, e) => 1 - lossOf(u, s, e);
  let con = [];
  if (ucOk(0, n) >= .05) { const m = median(u.filter(v => !nan(v))), x = u.map(v => nan(v) ? m : v), at = i => x[i < 0 ? -1 - i : i >= n ? 2 * n - 1 - i : i]; let t = 0; for (let j = -30; j < 30; j++) t += at(j); const sm = new Float64Array(n); for (let i = 0; i < n; i++) { sm[i] = t / 60; t += at(i + 30) - at(i - 30) }
    con = findPeaks(sm, {distance: 240, prominence: 10, width: [60, 720], rel: .5}).filter(c => ucOk(Math.trunc(c.l), Math.trunc(c.r) + 1) >= .5) }
  for (const d of dec) {
    if (d.dur > 180) { d.type = 'prolonged'; continue }
    d.lag = null; for (const c of con) { const l = (d.p - c.p) / FS; if (Math.abs(l) <= 60 && (d.lag === null || Math.abs(l) < Math.abs(d.lag))) d.lag = l }
    d.type = d.on < 30 ? 'variable' : d.lag !== null ? Math.abs(d.lag) <= 20 ? 'early' : d.lag > 20 ? 'late' : 'other' : 'other';
  }
  const keep = f.map(v => v); for (const e of [...acc, ...dec]) keep.fill(NaN, e.s, e.e);
  const am = []; for (let m = 0; m < 60; m++) { const g = keep.slice(m * 240, m * 240 + 240).filter(v => !nan(v)); if (g.length >= 120) { const s = sorted(g); am.push(quant(s, .95) - quant(s, .05)) } }
  const pi = arr(960, k => { const g = f.slice(k * 15, k * 15 + 15).filter(v => !nan(v)); return g.length >= 7 ? 60000 / mean(g) : NaN }), st = [], lt = [];
  for (let m = 0; m < 60; m++) { const p = pi.slice(m * 16, m * 16 + 16), d = []; for (let i = 0; i < 15; i++) { const v = Math.abs(p[i + 1] - p[i]); if (!nan(v)) d.push(v) } if (d.length >= 8) st.push(mean(d)); const q = p.filter(v => !nan(v)); if (q.length >= 8) lt.push(Math.max(...q) - Math.min(...q)) }
  let sin = 0; for (let s = 0; s < n; s += 2400) { if (lossOf(f, s, s + 2400) > .2) continue; let x = arr(2400, i => nan(f[s + i]) ? 0 : f[s + i] - b[s + i]); const mu = mean(x); x = x.map(v => v - mu); let tot = 0, band = 0; for (let k = 7; k < 300; k++) { let r = 0, q = 0; for (let i = 0; i < 2400; i++) { const t = 2 * Math.PI * (k * i % 2400) / 2400; r += x[i] * Math.cos(t); q += x[i] * Math.sin(t) } const p = r * r + q * q; tot += p; if (k >= 30 && k <= 50) band += p } const q = sorted(x), a = quant(q, .95) - quant(q, .05); if (tot > 0 && band / tot > .5 && a >= 5 && a <= 30) sin += 10 }
  const hz = arr(3600, k => { const g = f.slice(k * 4, k * 4 + 4).filter(v => !nan(v)); return g.length ? mean(g) : NaN }), pr = []; for (let i = 0; i < 3599; i++) { const v = (hz[i] + hz[i + 1]) / Math.SQRT2; if (!nan(v)) pr.push(v) }
  const mu = pr.length ? mean(pr) : 0, enough = f.filter(v => !nan(v)).length >= 1200, [vl, lf] = enough ? welchBands(f) : [NaN, NaN], T = t => dec.filter(d => d.type == t).length, near = t => con.length ? con.filter(c => dec.some(d => (!t || d.type == t) && d.lag != null && Math.abs(d.p - c.p) / FS <= 60)).length / con.length : NaN;
  const bv = []; f.forEach((v, i) => { if (!nan(v) && !nan(b[i])) bv.push(b[i]) });
  const x = {baseline: bv.length ? median(bv) : NaN, stv_ms: st.length ? mean(st) : NaN, ltv_ms: lt.length ? mean(lt) : NaN, var_amp_median: am.length ? median(am) : NaN, reduced_var_min: am.filter(v => v < 5).length * 60 / Math.max(1, am.length), increased_var_min: am.filter(v => v > 25).length * 60 / Math.max(1, am.length),
    n_acc: acc.length, n_dec: dec.length, n_dec_early: T('early'), n_dec_late: T('late'), n_dec_variable: T('variable'), n_dec_prolonged: T('prolonged'), n_dec_other: T('other'), dec_total_min: sum(dec, d => d.dur) / 60, dec_max_s: Math.max(0, ...dec.map(d => d.dur)), dec_area: sum(dec, d => d.area), dec_max_depth: Math.max(0, ...dec.map(d => d.depth)),
    late_frac_contr: near('late'), variable_frac_contr: near('variable'), early_frac_contr: near('early'), any_dec_frac_contr: near(''), sinusoidal_min: sin, uc_per_10min: ucOk(0, n) > .3 ? con.length / 6 : NaN, vlf: vl, lf, sd2: enough && pr.length > 10 ? Math.sqrt(mean(pr.map(v => (v - mu) ** 2))) : NaN,
    fhr_missing: lossOf(f), uc_missing: lossOf(u), fhr_longest_gap_s: longest(f), uc_longest_gap_s: longest(u)};
  return {x: VARS.map(k => x[k]), t: {b: Array.from(b).filter((_, i) => i % 40 == 0), a: acc.map(e => [e.s, e.e]), d: dec.map(e => [e.s, e.e])}};
}
