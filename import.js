// Reads a CTG exported as text (CSV, TSV or similar): one row per sample, with heart rate, contractions and usually time.
export function decode(buf) { const b = new Uint8Array(buf), utf16 = b[0] == 255 && b[1] == 254; if (utf16) return new TextDecoder('utf-16le').decode(b); try { return new TextDecoder('utf-8', {fatal: true}).decode(b) } catch { return new TextDecoder('shift_jis').decode(b) } }
const num = s => { s = s.trim().replace(/^"|"$/g, ''); return s === '' || !/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(s) ? NaN : +s };
const clock = s => { s = s.trim().replace(/^"|"$/g, ''); const m = s.match(/(?:(\d{4})[-/.](\d\d?)[-/.](\d\d?)[ T]+)?(\d{1,3}):(\d\d)(?::(\d\d(?:[.,]\d+)?))?/); return m ? (m[1] ? Date.UTC(m[1], m[2] - 1, m[3]) / 1000 : 0) + m[4] * 3600 + m[5] * 60 + +(m[6] || '0').replace(',', '.') : NaN };
export function table(text) {
  const lines = text.split(/\r\n|\n|\r/).filter(l => l.trim()), sample = lines.slice(-200), sep = [',', '\t', ';', ' '].map(c => [c, sample.reduce((s, l) => s + l.split(c).length - 1, 0)]).sort((a, b) => b[1] - a[1])[0];
  const cut = l => sep[1] ? sep[0] == ' ' ? l.trim().split(/ +/) : l.split(sep[0]) : [l], rows = lines.map(cut), w = Math.max(...rows.slice(-50).map(r => r.length));
  const data = r => r.length >= Math.min(2, w) && r.some(c => !Number.isNaN(num(c)) || !Number.isNaN(clock(c))) && r.every(c => c.trim().replace(/"/g, '') === '' || !Number.isNaN(num(c)) || !Number.isNaN(clock(c)) || /^(nan|null|na|-+|\*+)$/i.test(c.trim()));
  let i = 0; while (i < rows.length && !(data(rows[i]) && data(rows[Math.min(i + 1, rows.length - 1)]) && data(rows[Math.min(i + 2, rows.length - 1)]))) i++;
  const body = rows.slice(i); if (body.length < 240) throw new Error('short');
  const head = i && rows[i - 1].length >= w - 1 ? rows[i - 1].map(s => s.trim().replace(/^"|"$/g, '')) : [];
  return Array.from({length: w}, (_, c) => { const n = Float64Array.from(body, r => num(r[c] ?? '')), t = body.slice(0, 50).filter(r => /\d:\d\d/.test(r[c] ?? '')).length > 25; return {name: head[c] || `${c + 1}列目`, v: t ? Float64Array.from(body, r => clock(r[c] ?? '')) : n, time: t} });
}
export function guess(C) {
  const mid = c => { const g = [...c.v].filter(v => v > 0).sort((a, b) => a - b); return g.length ? g[g.length >> 1] : 0 }, by = re => C.findIndex(c => re.test(c.name)), rise = c => { let up = 0, k = 0; for (let i = 1; i < c.v.length; i += 7) { k++; up += c.v[i] > c.v[i - 1] } return up / k > .9 };
  let t = C.findIndex(c => c.time); if (t < 0) t = C.findIndex(c => /time|sec|時刻|時間|秒/i.test(c.name) && rise(c)); if (t < 0) t = C.findIndex(rise);
  let f = by(/fhr|fetal|hr1|心拍/i); if (f < 0) f = C.findIndex((c, i) => i != t && mid(c) > 90 && mid(c) < 190);
  let u = by(/^uc|uter|toco|^ua|陣痛|収縮|子宮/i); if (u < 0) u = C.findIndex((c, i) => i != t && i != f && [...c.v].some(v => v > 0));
  return {t, f, u};
}
// seconds between samples; numbers rising by 50 or more a row are read as milliseconds
export function pace(c) { const d = []; for (let i = 1; i < c.v.length; i++) { const x = c.v[i] - c.v[i - 1]; if (x > 0) d.push(x) } if (!d.length) return NaN; const s = d.reduce((a, b) => a + b, 0) / d.length, m = d.sort((a, b) => a - b)[d.length >> 1]; if (c.time) { const all = (c.v.at(-1) - c.v[0]) / (c.v.length - 1); return m >= 1 && all < .9 ? all : m } return m >= 50 ? m / 1000 : m }
// onto 4 samples a second; NaN where there is no signal. Clock times without fractions repeat within a second, so rows are then evenly spaced
export function signals(C, {t, f, u}, step) {
  const n = C[f].v.length, tc = t >= 0 ? C[t] : null; let T = Float64Array.from({length: n}, (_, i) => i * step);
  if (tc) { let ok = true; for (let i = 1; i < n; i++) if (!(tc.v[i] > tc.v[i - 1])) { ok = false; break } if (ok) { const k = !tc.time && pace(tc) != median(tc) ? .001 : 1; T = tc.v.map(v => (v - tc.v[0]) * k) } }
  const N = Math.floor(T[n - 1] * 4 + 1e-6) + 1, put = (x, good) => { const y = new Float64Array(N).fill(NaN); let j = 0; for (let i = 0; i < N; i++) { const s = i / 4; while (j + 1 < n && T[j + 1] <= s + 1e-9) j++; const a = x[j], b = j + 1 < n ? x[j + 1] : NaN, g = j + 1 < n ? T[j + 1] - T[j] : 0; if (g > Math.max(2.5 * step, 1.01) && s - T[j] > step) continue; const A = good(a), B = good(b); if (A && B && g > 0) y[i] = a + (b - a) * (s - T[j]) / g; else if (A && s - T[j] <= step / 2 + 1e-9) y[i] = a; else if (B && T[j + 1] - s < step / 2) y[i] = b } return y };
  return {f: put(C[f].v, v => v >= 50 && v <= 240), u: u >= 0 ? put(C[u].v, v => v >= 0 && v <= 127) : new Float64Array(N).fill(NaN)};
}
const median = c => { const d = []; for (let i = 1; i < c.v.length; i++) { const x = c.v[i] - c.v[i - 1]; if (x > 0) d.push(x) } return d.sort((a, b) => a - b)[d.length >> 1] };
