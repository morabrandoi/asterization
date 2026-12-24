// Solve a whole word in one gravity, writing included, so no letter ever has a private one.
//
//   node tools/word.mjs asterization [depth between letters, 12] [font, EBGaramond]
//
// Start from letters that already work alone. Set neighbours far apart in depth, which the front view cannot see. Then go
// round the word adjusting each letter to the others' moving pull, while that pull is turned up from nothing to full.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
(0, eval)(readFileSync(new URL('../viewer/solver.js', import.meta.url), 'utf8'));
const N = 600, EPS2 = 0.05 ** 2;
export const read = name => JSON.parse(readFileSync(new URL(`../fonts/${name}.asterized.json`, import.meta.url), 'utf8'));
export const cpu = () => { const u = process.cpuUsage(); return (u.user + u.system) / 1e6; };
// A saved centre line has 41 points. Pass a smooth curve through them.
export function curve(points, n = 1200) {
  const m = points.length - 1, out = new Float64Array(2 * n + 2), at = (i, d) => i < 0 ? 2 * points[0][d] - points[1][d] : i > m ? 2 * points[m][d] - points[m - 1][d] : points[i][d];
  for (let i = 0; i <= n; i++) { const s = i * m / n, a = Math.min(m - 1, s | 0), f = s - a; for (const d of [0, 1]) { const [p, q, r, t] = [-1, 0, 1, 2].map(k => at(a + k, d)); out[2 * i + d] = q + f / 2 * (r - p + f * (2 * p - 5 * q + 4 * r - t + f * (3 * (q - r) + t - p))); } }
  return out;
}

export function solveWord(word, font, gap, budget = 100) {
  let x = 0; const began = cpu(), late = () => cpu() - began > budget;
  const L = [...word].map((c, i) => {
    const g = font.glyphs[c], P = g.pens, th = [], left = x, paths = g.target.map(t => curve(t.map(([a, b]) => [a + left, b]))); x += g.advance;
    for (let p = 0; p < P; p++) th.push(g.q[p][0] + left, g.q[p][1], g.q[p][2], ...g.v[p]);
    for (let k = P; k < g.m.length; k++) { const q = g.q[k], v = g.v[k], t = -q[2] / v[2]; th.push(q[0] + left + v[0] * t, q[1] + v[1] * t, t, ...v, Math.log(g.m[k])); }
    return { P, K: g.m.length - P, paths, z: gap * (i % 2 ? -(i + 1) / 2 : i / 2), th: Float64Array.from(th), lam: 1e-3, outside: { mass: [], pos: [] } };      // depth: 0, -1, 1, -2, 2 ...
  });
  for (const l of L) l.problem = Solver.problem(l.paths, l.P, l.K, N, null, word.length > 1 ? l.outside : null);

  // Fly every letter at once. Letters feel each other with strength s.
  function together(s, finer = 1) {
    const parts = L.map(l => Solver.unpack(l.th, l.P, l.K)), n = parts.reduce((a, b) => a + b.m.length, 0), q = new Float64Array(3 * n), v = q.slice(), a = q.slice(), m = new Float64Array(n), own = new Int32Array(n), at = [], pos = new Float32Array(3 * n * (N + 1)), dt = 1 / (N * finer); let k = 0, sum = 0, count = 0, worst = 0;
    parts.forEach((b, i) => { at.push(k); q.set(b.q, 3 * k); v.set(b.v, 3 * k); m.set(b.m, k); own.fill(i, k, k + b.m.length); for (const e = k + b.m.length; k < e; k++) q[3 * k + 2] += L[i].z; }); const start = { q: q.slice(), v: v.slice(), m };
    const pull = () => { a.fill(0); for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const dx = q[3 * j] - q[3 * i], dy = q[3 * j + 1] - q[3 * i + 1], dz = q[3 * j + 2] - q[3 * i + 2], r2 = dx * dx + dy * dy + dz * dz + EPS2, f = (own[i] === own[j] ? 1 : s) / (r2 * Math.sqrt(r2)), fi = f * m[i], fj = f * m[j]; a[3 * i] += dx * fj; a[3 * i + 1] += dy * fj; a[3 * i + 2] += dz * fj; a[3 * j] -= dx * fi; a[3 * j + 1] -= dy * fi; a[3 * j + 2] -= dz * fi; } };
    const aims = L.map(l => l.paths.map(p => Solver.thin(p, N))), check = i => L.forEach((l, u) => { for (let p = 0; p < l.P; p++) { const t = aims[u][p], A = Math.max(0, i - 1), B = Math.min(N, i + 1), tx = t[2 * B] - t[2 * A], ty = t[2 * B + 1] - t[2 * A + 1], o = 3 * (at[u] + p), ex = q[o] - t[2 * i], ey = q[o + 1] - t[2 * i + 1], off = i % N ? Math.abs(ex * ty - ey * tx) / (Math.hypot(tx, ty) + 1e-9) : Math.hypot(ex, ey); sum += off * off; count++; worst = Math.max(worst, off); } });
    pull(); pos.set(q); check(0);
    for (let i = 1; i <= N; i++) { for (let r = 0; r < finer; r++) { for (let d = 0; d < 3 * n; d++) { v[d] += dt / 2 * a[d]; q[d] += dt * v[d]; } pull(); for (let d = 0; d < 3 * n; d++) v[d] += dt / 2 * a[d]; } pos.set(q, 3 * n * i); check(i); }
    return { pos, n, at, m, start, rms: Math.sqrt(sum / count), worst };
  }
  function round(s, fit) {                             // every letter takes one step against the others' present motion
    const F = together(s);
    L.forEach((l, u) => {
      const ids = []; L.forEach((o, w) => { if (w !== u) for (let k = 0; k < o.K; k++) ids.push(F.at[w] + o.P + k); });
      l.outside.mass = ids.map(b => F.m[b] * s); const pos = l.outside.pos = new Float64Array(3 * ids.length * (N + 1));
      for (let i = 0, t = 0; i <= N; i++) for (const b of ids) { const o = 3 * (F.n * i + b); pos[t++] = F.pos[o]; pos[t++] = F.pos[o + 1]; pos[t++] = F.pos[o + 2] - l.z; }
      const was = l.th, cost = l.problem.fly(was, was, 1, 0, fit, true);
      for (let i = 0; i < 6; i++) { const next = l.problem.step(was, l.lam), now = next ? l.problem.fly(next, was, 1, 0, fit, false) : NaN; if (now < cost) { l.th = next; l.lam = Math.max(l.lam / 5, 1e-9); break; } l.lam *= 5; }
    });
  }
  const before = together(1); let s = 0, step = 0.5, kept = L.map(l => l.th);
  while (s < 1 && step > 0.002 && !late()) {
    const to = Math.min(1, s + step); let r; for (const l of L) l.lam = 1e-3; for (let i = 0; i < 4; i++) { round(to, 1); r = together(to); if (r.rms < 0.01) break; }
    if (r.rms < 0.03) { s = to; kept = L.map(l => l.th); step *= 1.5; } else { L.forEach((l, i) => { l.th = kept[i]; }); step /= 2.5; }
  }
  let best = null; for (const l of L) l.lam = 1e-3;
  for (let i = 0, dull = 0; i < 40 && s === 1 && dull < 6 && !late(); i++) { const r = together(1); if (!best || r.rms < best.rms * 0.98) { best = { rms: r.rms, worst: r.worst, th: L.map(l => l.th) }; dull = 0; } else dull++; if (best.rms < 0.0025 && best.worst < 0.015) break; round(1, 5); }
  if (best) L.forEach((l, i) => { l.th = best.th[i]; });
  const end = together(1, 8);                          // judged at finer steps than it was solved with
  return { ok: s === 1 && end.rms < 0.004 && end.worst < 0.02, letters: L.length, bodies: end.n, rms: end.rms, worst: end.worst, untouched: before.worst, seconds: cpu() - began, width: x, pens: L.flatMap((l, i) => Array.from({ length: l.P }, (_, p) => end.at[i] + p)), ...end.start };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [word, gap = 12, font = 'EBGaramond'] = process.argv.slice(2), r = solveWord(word, read(font), +gap), f = (v, d) => +v.toFixed(d);
  console.log(JSON.stringify({ word, letters: r.letters, bodies: r.bodies, gap: +gap, ok: r.ok, rms: f(r.rms, 4), worst: f(r.worst, 3), untouched: f(r.untouched, 2), cpuSeconds: f(r.seconds, 1) }));
}
