// node tools/calm.mjs <folder> ['0 g,6 o']     letters fit to share a sky for a minute, in <folder>/calm.json; or only these, as typeface and letter. BUDGET=90 tries longer at splitting a stroke, MORE=1 more ways, MORE=300 that many more speeds
//
// A letter's masses may leave in a clump that stays bound together. Alone for two seconds that is harmless, but a bound
// clump tumbles unpredictably, and over a whole page nothing near it can be planned. So take the letter that works, send
// each mass past faster, by a different amount each, and make it heavier to match: a mass that passes twice as fast must be
// twice as heavy to tug as hard. Touch it up, and keep the version in which a tiny nudge grows least.
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { crossing, engine } from './engine.mjs';
import { growth, orbits, wildness } from './growth.mjs';
import { fonts, layout } from './layout.mjs';
import { curve } from './word.mjs';
if (!isMainThread) {                                      // solve one letter with its hardest strokes halved
  let paths = workerData.target.map(t => curve(t)); for (let i = 0; i < workerData.cuts; i++) paths = Solver.halve(paths); const points = p => Array.from({ length: 41 }, (_, i) => [...Solver.thin(p, 40).slice(2 * i, 2 * i + 2)]);
  const cpu = () => performance.now() / 1000, it = Solver.solve(paths.map(points).map(t => curve(t)), { budget: +(process.env.BUDGET ?? 30), seed: workerData.seed, now: cpu }); let r; while (!(r = it.next()).done); const { ok, pens, q, v, m, paths: used } = r.value; parentPort.postMessage({ ok, pens, q, v, m, target: used.map(points) }); await new Promise(r => setTimeout(r, 100)); process.exit();
}
const FANS = [[1.3, 0.3], [1.6, 0.4], [2, 0.4], [1.5, 0.6], [2, 0.7], [2.5, 0.6], [1.2, 0.8], [1, 0.6], [1.1, 0.4], [0.9, 0.7], [1.1, 0.7], [1.3, 0.6], [1.15, 0.2], [1.4, 0.45], [1, 0.3], [1.8, 0.6], ...process.env.MORE ? Array.from({ length: +process.env.MORE > 1 ? +process.env.MORE : 48 }, (_, i) => [0.9 + 1.1 * (i * 0.618 % 1), 0.3 + 0.6 * (i * 0.414 % 1), i + 1]) : []], [folder, some] = process.argv.slice(2); mkdirSync(folder, { recursive: true });      // faster by about, give or take
const score = s => Math.max(Math.log10(s.growth), 2.5) + s.m.reduce((a, b) => a + b, 0) / 15 + (s.round < 60 ? 1 + 10 / s.round : 0), glyphs = new Map();      // light is good too: it bothers others less. A pair that circles each other is bad
for (const s of ['wide', 'tall']) for (const l of layout(s).lines) for (const k of l.letters) if ((!some || some.split(/,(?=\d )/).includes(`${l.face} ${k.c}`)) && !glyphs.has(`${l.face} ${k.c}`)) { const g = fonts[l.face].glyphs[k.c], b = { pens: g.pens, q: Float64Array.from(g.q.flat()), v: Float64Array.from(g.v.flat()), m: Float64Array.from(g.m), from: 'font' }; b.growth = wildness(b.q, b.v, b.m); b.round = orbits(b.q, b.v, b.m); glyphs.set(`${l.face} ${k.c}`, { face: l.face, c: k.c, g, was: b.growth, all: [b] }); }
const rows = a => Array.from({ length: a.length / 3 }, (_, i) => [...a.slice(3 * i, 3 * i + 3)]);
const fan = (glyph, g) => FANS.map(([f, give, dice], i) => {
  let r = dice; const roll = () => (r = r * 16807 % 2147483647) / 2147483647; for (let k = 0; k < 9; k++) roll();
  const P = g.pens, K = g.m.length - P, order = [...Array(K).keys()].sort((a, b) => g.v[P + a][2] - g.v[P + b][2]), m = [...g.m], v = g.v.map(a => [...a]), q = g.q.map(a => [...a]);
  for (let k = 0; k < K; k++) { const b = P + k, t = -q[b][2] / v[b][2], z = Math.sign(v[b][2]) * Math.max(4, Math.abs(v[b][2])) * f * (dice ? Math.exp(give * (2 * roll() - 1)) : 1 + give * (2 * ((order.indexOf(k) * 0.618 + i * 0.3) % 1) - 1)); m[b] *= z / v[b][2]; v[b][2] = z; q[b][2] = -z * t; }
  return { glyph, i, target: g.target, P, K, th: crossing({ pens: P, q, v, m }), x: 0, y: -0.5, z: 1, tau: 1, deep: 0, at: 0 };
});
async function hold(jobs, name) {
  const E = await engine(`${folder}/calm`, jobs, [], 60, 5); for (let r = 0; r < 20; r++) { const t = await E.fix(r < 14 ? 1 : 5, 1e-3, 0.003, 1); if (r % 6 === 0 || r === 19) console.log(`${name}, round ${r}: ${jobs.filter(j => j.rms < 0.006).length} of ${jobs.length} hold, ${t.s}s`); } E.stop();
  // A short look at them all, then a long one at the most promising of each letter.
  const held = new Map(); for (const j of jobs) if (j.rms < 0.008) { const s = Solver.unpack(j.th, j.P, j.K), b = { ...s, pens: j.P, from: j.i, target: j.target, growth: growth(s.q, s.v, s.m, 12), round: orbits(s.q, s.v, s.m) }; held.set(j.glyph, [...held.get(j.glyph) ?? [], b]); }
  for (const [glyph, all] of held) { glyph.held = (glyph.held ?? 0) + all.length; for (const b of all.sort((a, b) => score(a) - score(b)).slice(0, 10)) { b.growth = wildness(b.q, b.v, b.m); glyph.all.push(b); } }
}
const wild = [...glyphs.values()].filter(x => score(x.all[0]) > 3.2 && x.g.m.length < 60); console.log(`${glyphs.size} letters, ${wild.length} too wild`); await hold(wild.flatMap(x => fan(x, x.g)), 'fan');
// The big letter on the home page is one pen and thirteen masses, and says so: keep the best of those too.
const whole = glyphs.get('0 s')?.all.sort((a, b) => score(a) - score(b))[0];
// Still wild? Give its hardest strokes to more pens. Each then moves half as fast and needs a quarter of the pull.
const split = [...glyphs.values()].filter(x => score(x.all.sort((a, b) => score(a) - score(b))[0]) > 3.3 && x.g.m.length < 38), tasks = split.flatMap(x => [[1, 1], [2, 2], [1, 2], [2, 1], [3, 1], ...process.env.MORE ? [[2, 3], [3, 2], [1, 3], [2, 4], [3, 3], [2, 5]] : []].map(([cuts, seed]) => ({ x, cuts, seed }))), again = [];
if (process.env.WHOLE) tasks.length = 0;
console.log(`${split.length} still wild: ${split.map(x => x.c).join(' ')}`);
await Promise.all(Array.from({ length: 6 }, async () => { for (let t; t = tasks.shift();) { if (t.x.found >= (process.env.MORE ? 5 : 2)) continue; const s = await new Promise(done => { const w = new Worker(new URL(import.meta.url), { workerData: { target: t.x.g.target, cuts: t.cuts, seed: t.seed } }); w.on('message', done); w.on('error', () => done(null)); }); if (!s?.ok) continue; t.x.found = (t.x.found ?? 0) + 1; t.x.all.push({ ...s, from: `split ${t.cuts}`, growth: wildness(s.q, s.v, s.m), round: orbits(s.q, s.v, s.m) }); again.push([t.x, { pens: s.pens, target: s.target, q: rows(s.q), v: rows(s.v), m: [...s.m] }]); } }));
if (again.length) await hold(again.flatMap(([x, g]) => fan(x, g)), 'split');
const out = some && existsSync(`${folder}/calm.json`) ? JSON.parse(readFileSync(`${folder}/calm.json`)) : {};
if (whole) { out.whole = { pens: whole.pens, target: fonts[0].glyphs.s.target, q: rows(whole.q), v: rows(whole.v), m: [...whole.m] }; console.log(`whole s: ${whole.growth.toExponential(0)}, ${whole.m.length - whole.pens} masses`); if (process.env.WHOLE) { writeFileSync(`${folder}/calm.json`, JSON.stringify(out)); process.exit(); } }
for (const x of glyphs.values()) { const b = x.all.sort((a, b) => score(a) - score(b))[0]; (out[x.face] ??= {})[x.c] = { pens: b.pens, target: b.target ?? x.g.target, q: rows(b.q), v: rows(b.v), m: [...b.m] }; if (wild.includes(x)) console.log(`${x.face} ${x.c}  ${x.was.toExponential(0)} -> ${b.growth.toExponential(0)}  mass ${b.m.reduce((a, b) => a + b, 0).toFixed(0)}  orbit ${b.round.toFixed(0)}s  (${b.from}, ${x.held ?? 0} held)`); }
writeFileSync(`${folder}/calm.json`, JSON.stringify(out)); process.exit();
