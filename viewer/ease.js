// How something gets from one value to the next: a curve from 0 to 1, given by its two handles [x1, y1, x2, y2] as in CSS, or 'hold', which stays put and then jumps.
globalThis.Ease = (() => {
  const LIST = { Linear: [1 / 3, 1 / 3, 2 / 3, 2 / 3], 'Ease in': [1 / 3, 0, 2 / 3, 1 / 3], 'Ease out': [1 / 3, 2 / 3, 2 / 3, 1], 'Ease in-out': [1 / 3, 0, 2 / 3, 1], Hold: 'hold' };
  const poly = (p, q) => { const c = 3 * p, b = 3 * (q - p) - c; return [1 - c - b, b, c]; };
  // where along the curve x is
  function along([x1, , x2], x) {
    if (Math.abs(x1 - 1 / 3) + Math.abs(x2 - 2 / 3) < 1e-9) return x; const [a, b, c] = poly(x1, x2); let lo = 0, hi = 1, s = x;
    for (let i = 0; i < 40; i++) { const e = ((a * s + b) * s + c) * s - x; if (Math.abs(e) < 1e-12) break; if (e > 0) hi = s; else lo = s; const d = (3 * a * s + 2 * b) * s + c, n = s - e / d; s = d > 1e-9 && n > lo && n < hi ? n : (lo + hi) / 2; } return s;
  }
  const at = (e, x) => { if (x <= 0) return 0; if (x >= 1) return 1; if (e === 'hold') return 0; const s = along(e, x), [a, b, c] = poly(e[1], e[3]); return ((a * s + b) * s + c) * s; };
  // the area under it, from 0 to x: how far something gets whose speed eases like this
  function area(e, x) {
    if (x <= 0 || e === 'hold') return Math.max(0, x - 1); const s = along(e, Math.min(1, x)), [a, b, c] = poly(e[0], e[2]), [p, q, r] = poly(e[1], e[3]);
    return s * s * (r * c / 2 + s * ((q * c + 2 * r * b) / 3 + s * ((p * c + 2 * q * b + 3 * r * a) / 4 + s * ((2 * p * b + 3 * q * a) / 5 + s * p * a / 2)))) + Math.max(0, x - 1);
  }
  const name = e => Object.keys(LIST).find(k => String(LIST[k]) === String(e) || Array.isArray(e) && Array.isArray(LIST[k]) && LIST[k].every((v, i) => Math.abs(v - e[i]) < 0.006));
  // An easing can have points of its own on the way: { points: [[x, y], ...], eases: one for each stretch between two of them }, x and y being in whatever the graph is in.
  // pieces: from x0 at v0 to x1 at v1, by way of those, as one easing after the other. where: from the x of a point to that of the pieces.
  const pieces = (e, x0, v0, x1, v1, where = x => x) => { const ps = [[x0, v0]]; for (const [x, y] of e.points ?? []) ps.push([Math.min(x1, Math.max(ps.at(-1)[0], where(x))), y]); ps.push([x1, v1]); return (e.points ? e.eases : [e]).map((e, i) => ({ x: ps[i][0], d: ps[i + 1][0] - ps[i][0], a: ps[i][1], b: ps[i + 1][1], e })); };
  const map = (run, f) => run.map(p => ({ ...p, a: f(p.a), b: f(p.b) }));
  // What they are at x, and what is under them up to there
  const value = (run, x) => { const p = run.findLast(p => x >= p.x - 1e-9) ?? run[0]; return p.d > 1e-9 ? p.a + (p.b - p.a) * at(p.e, (x - p.x) / p.d) : p.b; };
  const sum = (run, x = Infinity) => { let s = 0; for (const p of run) { const u = Math.min(p.d, x - p.x); if (u > 0) s += u * p.a + (p.b - p.a) * p.d * area(p.e, u / p.d); } return s; };
  // From v0 at x0 to v1 at x1, and as it is there before and after
  const run = (e, x, x0, v0, x1, v1) => x <= x0 ? v0 : x >= x1 ? v1 : e.points ? value(pieces(e, x0, v0, x1, v1), x) : v0 + (v1 - v0) * at(e, (x - x0) / Math.max(1e-6, x1 - x0));
  // One easing as two, one up to x and one from there, that together are the same curve. And two as one again: X, Y is where they met, with no Y if they start and end at the same height.
  const near = v => Math.round(1e7 * v) / 1e7;
  function split(e, x) {
    if (e === 'hold') return ['hold', 'hold']; const s = along(e, x), m = (a, b) => a + (b - a) * s, [q, r] = [0, 1].map(k => { const a = m(0, e[k]), b = m(e[k], e[k + 2]), c = m(e[k + 2], 1), d = m(a, b), f = m(b, c), g = m(d, f); return [g < 1e-9 ? [1 / 3, 2 / 3] : [a / g, d / g], g > 1 - 1e-9 ? [1 / 3, 2 / 3] : [(f - g) / (1 - g), (c - g) / (1 - g)]]; });
    return [0, 1].map(k => [q[k][0], r[k][0], q[k][1], r[k][1]].map(near));
  }
  function join(l, r, X, Y) {
    if (l === 'hold' || r === 'hold') return l === r ? 'hold' : l === 'hold' ? r : l; const a = l[2] * X, b = X + r[0] * (1 - X), s = b - a > 1e-6 ? Math.min(0.9999, Math.max(1e-4, (X - a) / (b - a))) : 0.5, one = (p, q, G) => [p * G / s, (G + q * (1 - G) - s) / (1 - s)];
    const [x1, x2] = one(l[0], r[2], X), [y1, y2] = Y === undefined ? [x1, x2] : one(l[1], r[3], Y); return [x1, y1, x2, y2].map(v => near(Math.min(1, Math.max(0, v))));
  }
  return { pieces, map, value, sum, run, split, join, LIST, at, area, name };
})();
