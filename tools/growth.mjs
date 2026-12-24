export { growth, orbits, wildness };
// How many times bigger a tiny nudge is after `span`, forwards or backwards, whichever is worse. The span must be as long as
// the page: two masses can part, still loosely bound, and fall back together half a minute later.
function growth(q, v, m, span = 40, e = 1e-6, soft = 0.05) {
  const n = m.length, fly = (q, v, way) => { q = q.slice(); v = v.slice(); const a = new Float64Array(3 * n), dt = way / 400, pull = () => { a.fill(0); for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const x = q[3 * j] - q[3 * i], y = q[3 * j + 1] - q[3 * i + 1], z = q[3 * j + 2] - q[3 * i + 2], r2 = x * x + y * y + z * z + soft * soft, f = 1 / (r2 * Math.sqrt(r2)), fi = f * m[i], fj = f * m[j]; a[3 * i] += x * fj; a[3 * i + 1] += y * fj; a[3 * i + 2] += z * fj; a[3 * j] -= x * fi; a[3 * j + 1] -= y * fi; a[3 * j + 2] -= z * fi; } }; pull(); for (let s = 0; s < span * 400; s++) { for (let d = 0; d < 3 * n; d++) { v[d] += dt / 2 * a[d]; q[d] += dt * v[d]; } pull(); for (let d = 0; d < 3 * n; d++) v[d] += dt / 2 * a[d]; } return q; };
  const u = v.map((x, i) => x + e * Math.sin(i * 7.3 + 1)); let most = 0; for (const way of [1, -1]) { const A = fly(q, v, way), B = fly(q, u, way); for (let i = 0; i < n; i++) most = Math.max(most, Math.hypot(A[3 * i] - B[3 * i], A[3 * i + 1] - B[3 * i + 1], A[3 * i + 2] - B[3 * i + 2]) / e); } return most;
}
// The worst of a few slightly different copies: a letter that is calm only by luck will not stay calm in a crowd.
function wildness(q, v, m, copies = 5) {
  let s = 7, most = 0; const near = () => { s = s * 16807 % 2147483647; return 1 + 0.05 * (s / 1073741824 - 1); };
  for (let i = 0; i < copies; i++) { const V = Float64Array.from(v), M = Float64Array.from(m); if (i) { for (let d = 2; d < V.length; d += 3) V[d] *= near(); for (let b = 0; b < M.length; b++) M[b] *= near(); } most = Math.max(most, growth(q, V, M)); } return most;
}
// Pairs that circle each other sooner than the page is over, before or after the writing. Alone they keep perfect time, but in
// a crowd every tug shifts them along their orbit, and no one can say where they will be. Gives the shortest such round.
function orbits(q, v, m, page = 60) {
  const n = m.length; let least = Infinity; for (const way of [1, -1]) {
    const Q = q.slice(), V = v.slice(), a = new Float64Array(3 * n), h = way / 400, pull = () => { a.fill(0); for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) { const x = Q[3 * j] - Q[3 * i], y = Q[3 * j + 1] - Q[3 * i + 1], z = Q[3 * j + 2] - Q[3 * i + 2], r2 = x * x + y * y + z * z + 0.0025, w = 1 / (r2 * Math.sqrt(r2)), wi = w * m[i], wj = w * m[j]; a[3 * i] += wj * x; a[3 * i + 1] += wj * y; a[3 * i + 2] += wj * z; a[3 * j] -= wi * x; a[3 * j + 1] -= wi * y; a[3 * j + 2] -= wi * z; } };
    pull(); for (let s = 1; s <= 8 * 400; s++) {
      for (let d = 0; d < 3 * n; d++) { V[d] += h / 2 * a[d]; Q[d] += h * V[d]; } pull(); for (let d = 0; d < 3 * n; d++) V[d] += h / 2 * a[d];
      if (s === 4 * 400 || s === 8 * 400) for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) { const M = m[i] + m[j]; if (M < 1e-3) continue; const r = Math.sqrt((Q[3 * i] - Q[3 * j]) ** 2 + (Q[3 * i + 1] - Q[3 * j + 1]) ** 2 + (Q[3 * i + 2] - Q[3 * j + 2]) ** 2 + 0.0025), u2 = (V[3 * i] - V[3 * j]) ** 2 + (V[3 * i + 1] - V[3 * j + 1]) ** 2 + (V[3 * i + 2] - V[3 * j + 2]) ** 2, E = u2 / 2 - M / r; if (E < 0) least = Math.min(least, 2 * Math.PI * M / (-2 * E) ** 1.5); }
    }
  } return least < page ? least : Infinity;
}
