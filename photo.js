// Reads a CTG trace from a photo of paper or a screen. Works on pixels in this page only.
// 1. the four corners of the heart rate grid flatten the picture  2. the trace is the darkest continuous line in it.
export const PX = 3; // rows per bpm in the flattened heart rate area
export function homography(p) { // unit square (0,0) (1,0) (1,1) (0,1) to the four corners p
  const [[x0, y0], [x1, y1], [x2, y2], [x3, y3]] = p, a = x1 - x2, b = x3 - x2, c = x0 - x1 + x2 - x3, d = y1 - y2, e = y3 - y2, f = y0 - y1 + y2 - y3, q = a * e - b * d, g = (c * e - b * f) / q, h = (a * f - c * d) / q;
  return (u, v) => { const w = g * u + h * v + 1; return [((x1 - x0 + g * x1) * u + (x3 - x0 + h * x3) * v + x0) / w, ((y1 - y0 + g * y1) * u + (y3 - y0 + h * y3) * v + y0) / w] };
}
// flattened RGBA picture; v1 above 1 continues below the heart rate area, where the contractions are
export function flatten(img, corners, W, H, v1) {
  const m = homography(corners), o = new Uint8ClampedArray(W * H * 4), {width: w, height: h, data: D} = img;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const [px, py] = m((x + .5) / W, (y + .5) / H * v1), X = Math.floor(px - .5), Y = Math.floor(py - .5), fx = px - .5 - X, fy = py - .5 - Y, k = (y * W + x) * 4; o[k + 3] = 255;
    if (X < 0 || Y < 0 || X + 1 >= w || Y + 1 >= h) { o[k] = o[k + 1] = o[k + 2] = 255; continue }
    const i = (Y * w + X) * 4, j = i + w * 4; for (let c = 0; c < 3; c++) o[k + c] = (D[i + c] * (1 - fx) + D[i + 4 + c] * fx) * (1 - fy) + (D[j + c] * (1 - fx) + D[j + 4 + c] * fx) * fy;
  }
  return {width: W, height: H, data: o};
}
const kth = (a, q) => { const s = Float32Array.from(a).sort(); return s[Math.min(s.length - 1, Math.floor(q * s.length))] };
// 0 = paper, 1 = trace. Coloured grid lines keep one bright channel, so the brightest channel is used
export function ink(im, y0, y1) {
  const W = im.width, H = y1 - y0, v = new Float32Array(W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = ((y + y0) * W + x) * 4; v[y * W + x] = Math.max(im.data[i], im.data[i + 1], im.data[i + 2]) / 255 }
  const samp = []; for (let i = 0; i < v.length; i += 97) samp.push(v[i]); const dark = kth(samp, .5) < .35;
  if (!dark) { // even out the light: the paper's brightness on a coarse mesh
    const G = 40, gw = Math.ceil(W / G) + 1, gh = Math.ceil(H / G) + 1, B = new Float32Array(gw * gh);
    for (let b = 0; b < gh; b++) for (let a = 0; a < gw; a++) { const s = []; for (let y = Math.max(0, b * G - G); y < Math.min(H, b * G + G); y += 3) for (let x = Math.max(0, a * G - G); x < Math.min(W, a * G + G); x += 3) s.push(v[y * W + x]); B[b * gw + a] = Math.max(.15, kth(s, .8)) }
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const a = x / G, b = y / G, i = Math.floor(a), j = Math.floor(b), p = a - i, q = b - j, k = j * gw + i, z = (B[k] * (1 - p) + B[k + 1] * p) * (1 - q) + (B[k + gw] * (1 - p) + B[k + gw + 1] * p) * q; v[y * W + x] = Math.max(0, 1 - v[y * W + x] / z) }
  }
  for (let y = 0; y < H; y++) { const m = kth(v.subarray(y * W, y * W + W), .5); for (let x = 0; x < W; x++) v[y * W + x] = Math.max(0, v[y * W + x] - m) } // grid lines along the row
  for (let x = 0; x < W; x++) { const s = []; for (let y = 0; y < H; y++) s.push(v[y * W + x]); const m = kth(s, .5); for (let y = 0; y < H; y++) v[y * W + x] = Math.max(0, v[y * W + x] - m) }
  const top = kth(v.filter((_, i) => i % 7 == 0), .995) || 1; for (let i = 0; i < v.length; i++) v[i] = Math.min(1, v[i] / Math.max(.15, top));
  return {v, W, H};
}
// best continuous line from left to right (dynamic programming); NaN where the picture shows no line
export function follow({v, W, H}, level = .45, stiff = .02) {
  const cost = new Float32Array(H), from = new Int16Array(W * H), next = new Float32Array(H);
  for (let x = 0; x < W; x++) {
    const at = x * H; for (let y = 0; y < H; y++) from[at + y] = y; next.set(cost);
    for (let y = 1; y < H; y++) if (next[y - 1] + stiff < next[y]) { next[y] = next[y - 1] + stiff; from[at + y] = from[at + y - 1] }
    for (let y = H - 2; y >= 0; y--) if (next[y + 1] + stiff < next[y]) { next[y] = next[y + 1] + stiff; from[at + y] = from[at + y + 1] }
    let lo = 1 / 0; for (let y = 0; y < H; y++) { cost[y] = next[y] + 1 - v[y * W + x]; if (cost[y] < lo) lo = cost[y] } for (let y = 0; y < H; y++) cost[y] -= lo;
  }
  let y = cost.indexOf(Math.min(...cost)); const o = new Float32Array(W).fill(NaN);
  for (let x = W - 1; x >= 0; x--) { let s = 0, t = 0, m = 0; for (let k = Math.max(0, y - 4); k <= Math.min(H - 1, y + 4); k++) { const q = v[k * W + x]; m = Math.max(m, q); if (q > level / 2) { s += q; t += q * k } } if (m >= level) o[x] = t / s + .5; y = from[x * H + y] }
  let s = -1; for (let x = 0; x <= W; x++) { const g = x < W && !Number.isNaN(o[x]); if (g && s < 0) s = x; if (!g && s >= 0) { if (x - s < 4) o.fill(NaN, s, x); s = -1 } } // specks
  return o;
}
// one photo to 4 Hz signals. opt: corners, minutes, top and bottom bpm; u100, u0: contraction lines as a fraction of the flattened height, or null
export const V1 = 1.95, size = o => ({W: Math.min(2400, Math.round(o.minutes * 240)), H: Math.round((o.top - o.bottom) * PX * V1)});
export function read(im, o) {
  const h = Math.round((o.top - o.bottom) * PX), n = Math.round(o.minutes * 240), W = im.width, a = follow(ink(im, 0, h), o.level);
  let b = null, y0 = 0, y1 = 0; if (o.u0 != null) { const d = (o.u0 - o.u100) * im.height; y0 = Math.max(h, Math.round(o.u100 * im.height - d * .06)); y1 = Math.min(im.height, Math.round(o.u0 * im.height + d * .06)); if (y1 - y0 > 30) b = follow(ink(im, y0, y1), o.level) }
  const put = (y, f) => Float64Array.from({length: n}, (_, i) => { if (!y) return NaN; const x = (i + .5) / n * W - .5, k = Math.max(0, Math.floor(x)), p = y[k], q = y[Math.min(W - 1, k + 1)]; return f(Number.isNaN(p) ? NaN : Number.isNaN(q) ? p : p + (q - p) * Math.min(1, Math.max(0, x - k))) });
  return {f: put(a, y => o.top - y / PX), u: put(b, y => Math.min(100, Math.max(0, (o.u0 * im.height - y0 - y) / ((o.u0 - o.u100) * im.height) * 100))), rows: a, urows: b && b.map(y => y + y0)};
}
