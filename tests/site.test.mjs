// node --test tests/*.mjs    Checks the browser's font tracer, solver and page lines, outside the browser.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
const root = new URL('../viewer/', import.meta.url);
for (const f of ['ease', 'guise', 'sim', 'ink', 'lines', 'crowd', 'strokes', 'solver', 'fonts']) (0, eval)(readFileSync(new URL(f + '.js', root), 'utf8'));

const arrive = f => f.glyphs ? f : { ...f, ...JSON.parse(readFileSync(new URL(f.file, root), 'utf8')), rules: ASTERIZED[0].rules };   // what the site does when a font is picked

// Paint thick lines ([x, y] in pixels) into a mask, the way a font's filled glyph arrives.
function paint(w, h, lines, r, keep = () => true) {
  const data = new Uint8Array(w * h);
  for (let y = 3; y < h - 3; y++) for (let x = 3; x < w - 3; x++) for (const l of lines) for (let i = 1; i < l.length; i++) {
    const [ax, ay] = l[i - 1], bx = l[i][0] - ax, by = l[i][1] - ay, u = Math.max(0, Math.min(1, ((x - ax) * bx + (y - ay) * by) / (bx * bx + by * by)));
    if (Math.hypot(ax + u * bx - x, ay + u * by - y) <= r && keep(x, y)) data[y * w + x] = 1;
  }
  return { w, h, data };
}
const ring = (cx, cy, r) => Array.from({ length: 61 }, (_, i) => [cx + r * Math.cos(i * Math.PI / 30), cy + r * Math.sin(i * Math.PI / 30)]);

test('shapes split into strokes the way a hand would', () => {
  const pens = (lines, r, keep) => Strokes.trace(paint(280, 380, lines, r, keep), 0, 300).length;
  assert.equal(pens([[[140, 40], [140, 340]]], 15), 1, 'l');
  assert.equal(pens([ring(140, 200, 90)], 15), 1, 'o');
  assert.equal(pens([[[50, 60], [230, 320]], [[230, 60], [50, 320]]], 15), 2, 'x');
  assert.equal(pens([[[60, 80], [220, 80], [60, 300], [220, 300]]], 15), 3, 'z');
});
test('a heavy font keeps its short stems', () => {
  const h = Strokes.trace(paint(280, 380, [[[80, 105], [80, 300]], [[80, 150], [200, 150], [200, 300]]], 34), 0, 300), top = Math.max(...h.flat().map(p => p[1]));
  assert.ok(top > 0.8, `the stem of a heavy h reaches only ${top.toFixed(2)}`);
});
test('a chalky texture does not shatter into scribbles', () => {
  const speck = (x, y) => (Math.imul((x >> 2) * 73856093 ^ (y >> 2) * 19349663, 2654435761) >>> 0) / 2 ** 32 > 0.22;
  assert.ok(Strokes.trace(paint(280, 380, [[[140, 40], [140, 340]]], 24, speck), 0, 300).length <= 4);
});
test('the browser solver finds a letter gravity can draw alone', () => {
  const path = Strokes.timed(Strokes.trace(paint(280, 380, [ring(140, 200, 90).slice(5, 50)], 15), 0, 300)[0]);
  const it = Solver.solve([path], { budget: 40 }); let r, seen = 0; while (!(r = it.next()).done) { assert.equal(r.value.path.length, 3 * (r.value.path.length / 3 / 61) * 61); seen++; }
  const { ok, q, v, m, rms } = r.value; assert.ok(ok, 'solved'); assert.ok(rms < 0.004); assert.ok(seen > 5, 'has attempts to show');
  assert.ok(m.every(x => x > 0) && q.every(Number.isFinite)); for (let i = 0; i < m.length; i++) assert.ok(Math.hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]) > 0.05, 'nothing stands still');
});
test('a hard shape is shared out: strained strokes between two pens, crowded ones in parts set apart in depth', () => {
  const loop = Float64Array.from({ length: 2402 }, (_, i) => (i % 2 ? Math.sin : Math.cos)((i >> 1) / 1200 * 2 * Math.PI) * 0.8), dash = Float64Array.from({ length: 2402 }, (_, i) => i % 2 ? 0 : (i >> 1) / 1200 * 0.4 - 0.2);
  const three = Solver.halve([dash, loop]); assert.equal(three.length, 3); assert.equal(three[0], dash, 'the easy stroke is left alone');
  for (const d of [0, 1]) { assert.ok(Math.abs(three[1].at(d - 2) - three[2][d]) < 1e-9, 'the halves meet'); assert.ok(Math.abs(three[1][d] - loop[d]) < 1e-9); }
  const now = () => performance.now() / 1000, it = Solver.stack(three, { end: now() + 40, seed: 1, now, few: 2 }); let r; while (!(r = it.next()).done);
  const { ok, q, v, m, pens, paths } = r.value; assert.ok(ok, 'holds in one gravity'); assert.equal(pens, 3); assert.equal(paths.length, 3);
  const z = [0, 1, 2].map(p => q[3 * p + 2]); assert.ok(Math.max(...z) - Math.min(...z) > 4, 'the parts sit apart in depth'); assert.equal(q.length, v.length); assert.equal(q.length, 3 * m.length);
});
test('a line stamped at once matches the line flown in full', () => {
  const font = ASTERIZED[0], L = []; let x = 0; for (const c of 'free fall') { const g = font.glyphs[c]; if (!g) { x += font.space; continue; } L.push({ x, y: 0, s: 1.3, g, phase: x * 0.11 }); x += g.advance * 1.3; }
  const a = Lines.stamp(L, font), b = Lines.build(L, font), A = new Float32Array(a.trail), B = new Float32Array(b.trail), at = Lines.offsets(a.pens), from = Lines.BEFORE * Lines.PER / Lines.SLICE, to = from + Lines.PER / Lines.SLICE;
  assert.equal(a.pens, b.pens); for (let i = 5 * at[from]; i < 5 * at[to]; i++) if (i % 5 < 4) assert.ok(Math.abs(A[i] - B[i]) < 1e-4);
});
test('every font on the menu is there and complete, and the emoji are the ones promised', () => {
  const common = Object.keys(ASTERIZED[0].glyphs);
  for (const f of ASTERIZED.slice(1).map(arrive)) { assert.ok(f.space > 0 && f.softening > 0 && /./.test(f.copyright) && /./.test(f.license), f.font); assert.deepEqual(common.filter(c => !f.glyphs[c]?.m.length), [], f.font); }
  const e = arrive(EMOJI); assert.deepEqual([...EMOJI.has].sort(), Object.keys(e.glyphs).sort()); for (const [c, g] of Object.entries(e.glyphs)) assert.ok(g.pens > 0 && g.advance > 0, c);
  assert.equal(Sim.layout('a😀b', { ...ASTERIZED[0], glyphs: { ...e.glyphs, ...ASTERIZED[0].glyphs } }, 1e9).letters.length, 3, 'an emoji is one character');
});
test('the downloaded specification is valid, readable and complete', () => {
  for (const font of ASTERIZED.map(arrive)) {
    const text = Sim.spec(font); assert.deepEqual(JSON.parse(text), JSON.parse(JSON.stringify(font))); assert.ok(font.rules.steps === Sim.PER * Sim.FINE, 'the rules match the engine');
    assert.ok(text.split('\n').length > Object.keys(font.glyphs).length + 10, 'one letter per line');
  }
});

// A page-shaped crowd split into groups that only talk by message, as the page's workers do.
function crowd(rows, G) {
  const font = ASTERIZED[0], text = 'every body pulls on every other ', L = []; let c = 0;
  for (let l = 0; l < rows; l++) { let x = -20; while (x < 20) { const g = font.glyphs[text[c++ % text.length]]; if (!g) { x += font.space; continue; } L.push({ x, y: -3.05 * l, g, phase: 0.32 * l + x * 0.11 }); x += g.advance; } }
  const b = Sim.bodies(L), at = Array.from({ length: G + 1 }, (_, i) => Math.round(b.n * i / G)), inbox = Array.from({ length: G }, () => Array.from({ length: G }, () => [])), wake = Array(G).fill(null);
  const swap = me => async (list, same) => { let k = 0; for (let j = 0; j < G; j++) if (j !== me) { inbox[j][me].push(list ? list[k++] : same); wake[j]?.(); } const from = inbox[me].filter((_, j) => j !== me); while (from.some(x => !x.length)) await new Promise(f => { wake[me] = f; }); wake[me] = null; return from.map(x => x.shift()); };
  const split = a => at.slice(0, G).map((s, i) => a.slice(3 * s, 3 * at[i + 1]));
  return { ...b, q: split(b.q), v: split(b.v), whole: b.q, pulls: at.slice(0, G).map((s, i) => Crowd.share(b.m.slice(s, at[i + 1]), 0.09, swap(i))) };
}
test('the fast gravity for a whole page agrees with adding up every pair', async () => {
  const c = crowd(10, 3), got = (await Promise.all(c.pulls.map((p, i) => p(c.q[i])))).flatMap(a => [...a]), off = [];
  for (let i = 0; i < c.n; i += 7) {
    const s = [0, 0, 0]; for (let j = 0; j < c.n; j++) { const d = [0, 1, 2].map(k => c.whole[3 * j + k] - c.whole[3 * i + k]), r2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + 0.09; for (let k = 0; k < 3; k++) s[k] += d[k] * c.m[j] / r2 ** 1.5; }
    off.push(Math.hypot(...s.map((x, k) => x - got[3 * i + k])) / Math.hypot(...s));
  }
  off.sort((a, b) => a - b); assert.ok(off[off.length >> 1] < 0.04, `typical error ${off[off.length >> 1]}`); assert.ok(off[off.length * 0.95 | 0] < 0.12, `95th percentile ${off[off.length * 0.95 | 0]}`);
});
test('a whole page in one gravity runs backwards and forwards to the same place', async () => {
  const c = crowd(6, 3), start = c.q.map(q => q.slice()), far = (a, b) => Math.max(...a.map((q, i) => q.reduce((m, x, k) => Math.max(m, Math.abs(x - b[i][k])), 0)));
  await Promise.all(c.q.map((q, i) => Crowd.fly(q, c.v[i], c.pulls[i], -1 / 48, 24))); assert.ok(far(c.q, start) > 1, 'it moved');
  await Promise.all(c.q.map((q, i) => Crowd.fly(q, c.v[i], c.pulls[i], 1 / 48, 24))); assert.ok(far(c.q, start) < 1e-9, 'and came back');
});
test('pens and masses look identical at first, and all the ink shows when it is time to read', () => {
  for (const t of [-1.4, -0.6, -0.3, 2]) { const g = Guise.at(t, 9); for (const k in g.mass) assert.ok(g.pen[k] === g.mass[k] || Math.abs(g.pen[k] - g.mass[k]) < 1e-9, `${k} differs at ${t}`); assert.equal(g.dot(), g.dot(0)); }
  for (const t of [0.95, 1, 1.015, 1.1, 1.25]) assert.ok(Guise.at(t, 9).pen.life + Guise.at(t, 9).pen.fade >= t - 0.04, `ink is missing at ${t}`);
  const g = Guise.at(1.015, 9); assert.equal(g.pen.near, '#ffd36b'); assert.equal(g.pen.width, 9); assert.ok(g.mass.alpha < 0.5);
});
test('a mass is drawn as wide as a ball that heavy, half as wide as they used to be on average, and the heavier the brighter', () => {
  const { dot } = Guise.at(-1.4, 9), { dot: later } = Guise.at(1.015, 9), book = JSON.parse(readFileSync(new URL('../viewer/fonts/EBGaramond.json', import.meta.url))), all = Object.values(book.glyphs).flatMap(g => g.m); for (const m of [0.2, 1, 3]) { assert.ok(Math.abs(dot(8 * m) - 2 * dot(m)) < 1e-9); assert.equal(dot(m), later(m)); }
  const mean = all.reduce((s, m) => s + dot(m), 0) / all.length; assert.ok(mean > 0.31 && mean < 0.37, `${mean.toFixed(3)} strokes wide, and that was 0.685`);
  for (let n = 0; n < 5000; n++) { const ids = [0, 0.5, 2, 6, 14, 30].map(m => Ink.sun(n, m)); for (const i of ids) assert.ok(Number.isInteger(i) && i >= 1 && i <= 254, `star ${i}`); assert.ok(ids.slice(1, 5).every((x, i) => x > ids[i]), `${ids}`); }
});
test('any few specks in a row are a mix of stars, mostly white, and pens lose that as they take on ink', () => {
  const tint = id => { const h = id * 0.618034 % 1; return h < 0.17 ? 'blue' : h < 0.4 ? 'yellow' : h < 0.47 ? 'orange' : 'white'; }, many = Array.from({ length: 5000 }, (_, i) => Ink.star(i)), part = c => many.filter(s => tint(s) === c).length / many.length; for (const s of many) assert.ok(Number.isInteger(s) && s >= 1 && s <= 254);      // as in ink.js
  assert.ok(part('white') > 0.45 && part('blue') > 0.1 && part('yellow') > 0.15 && part('orange') < 0.12); for (let i = 0; i < 4000; i += 100) assert.ok(new Set(many.slice(i, i + 20)).size > 14);
  const far = Guise.at(-1.4, 9), near = Guise.at(1.015, 9); assert.deepEqual([far.pen.star, far.pen.vary, far.mass.star, far.mass.vary], [1, 1, 1, 1]); assert.deepEqual([near.pen.star, near.pen.vary], [0, 0]);
});
test('a page starts as a cloud, not a sheet, and still reads the same from the front', () => {
  const font = ASTERIZED[0], L = []; let x = -25; for (const c of 'every body pulls on every other body here') { const g = font.glyphs[c]; if (!g) { x += font.space; continue; } L.push({ x, y: -0.5, g, phase: x * 0.11, deep: 14 * Math.sin(x * 0.31) }); x += g.advance; }
  const field = { n: 60, radius: 25, height: 3, seed: 4 }, F = Sim.finish(Sim.flight(L, font, { ...Lines.OPT, field })), plain = Sim.finish(Sim.flight(L.map(l => ({ ...l, deep: 0 })), font, Lines.OPT)), zero = Math.round(-F.t0 * F.per);
  for (let s = 0; s <= F.per; s += 4) F.pens.forEach((p, i) => { for (const d of [0, 1]) assert.ok(Math.abs(F.pos[3 * ((zero + s) * F.n + p.body) + d] - plain.pos[3 * ((zero + s) * plain.n + plain.pens[i].body) + d]) < 1e-4, 'the front view changed'); });
  const early = Math.round(0.25 * -F.t0 * F.per), half = (list, d) => { const a = list.map(b => F.pos[3 * (early * F.n + b) + d]).sort((p, q) => p - q); return (a[a.length * 0.84 | 0] - a[a.length * 0.16 | 0]) / 2; }, pens = F.pens.map(p => p.body), free = Array.from({ length: field.n }, (_, i) => F.n - field.n + i);
  assert.ok(half(pens, 2) > 0.3 * half(pens, 0), `pens are ${half(pens, 2).toFixed(1)} deep and ${half(pens, 0).toFixed(1)} wide`); assert.ok(half(free, 2) > 0.6 * half(free, 0), 'the free masses fill the space');
  const line = Lines.build(L, font, field); assert.equal(line.specks, L.length + field.n); assert.equal(line.dust.byteLength, 20 * Lines.offsets(line.specks).at(-1));
});
