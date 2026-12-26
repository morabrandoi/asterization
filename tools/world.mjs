// The home page as one simulation: every letter on it, and the specks between them, in one space from the first moment to the last.
//
//   node tools/world.mjs wide|tall <folder>     ->   the motion, in <folder>/<shape>   (Mac only)
//   node tools/pack.mjs wide|tall <folder>      ->   viewer/world-wide.bin or world-tall.bin
//
// Everybody pulls on everybody else until their writing starts. From then on a letter is on its own, for good: it is written, it is read, and it drifts apart
// under its own gravity. So the letters are the ones the fonts already hold, and each line can have a clock of its own that slows down while it is read
// (see layout.mjs), while the rest of the page keeps moving. And because nobody comes back, where everything was at the start, a little before the page opens at
// t = 0, takes no searching: flight.m runs the page backwards once. The proof is the recording itself: it is one run forward from there, with nobody helping, and
// here we measure how far each pen strays from its letter in it.
import { execFileSync } from 'node:child_process';
import { mkdirSync, openSync, readSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { fonts, layout } from './layout.mjs';
import { curve } from './word.mjs';
const [shape, folder] = process.argv.slice(2), dir = `${folder}/${shape}`, P = layout(shape); mkdirSync(dir, { recursive: true });
const BIG = 60, SOFT = 0.05, FAR = 1.5, SPECK = 5;      // big steps per unit of time. How soft a letter's own gravity is, for its size; then how soft the shared one is, which is as strong. SPECK: how heavy a speck is, see below
const K = (P.T + P.before) * BIG, L = P.lines.flatMap(l => l.letters.map(k => ({ line: l.id, c: k.c, g: fonts[l.face].glyphs[k.c], x: k.x, y: l.y, z: l.z, tau: l.tau / l.quick, deep: k.deep, at: Math.round((l.from + P.before) * BIG), out: Math.round((l.out + P.before) * BIG), turns: l.turns, rate: l.rate / l.quick })));
// Specks, for the sky. Each is somewhere on the page at some moment, going some way. They feel everybody, and until that moment they pull on everybody too. After it they weigh nothing: letters that joined the run backwards before them have to land where they do.
let seed = 3; const rnd = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }, normal = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd()), around = m => m * (0.4 + 1.2 * rnd());
const loose = Array.from({ length: Math.round(P.end * P.W / 90) }, (_, i, n = Math.round(P.end * P.W / 90)) => { const at = Math.floor(rnd() * K), s = 2 + 5 * rnd(), up = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), flat = Math.sqrt(1 - up * up); return { at, q: [(rnd() - 0.5) * P.W * 1.1, -P.end * i / n, (rnd() - 0.5) * 60], v: [s * flat * Math.cos(a) / 2, s * up / 2, s * flat * Math.sin(a)], m: around(SPECK) }; });

// And a swarm round the title. Most of it is known as the writing of that starts: a wide disc that turns about the middle of the word, held together by the title's own masses. Before that it is wound up with them, and from then on
// the title is on its own and lets it go. The rest is a ring that turns round the word as that can be read, held together by its own weight. Both are specks like the others.
// n: how many, and all of their weight. at: when. x, y, deep: how far out, hole: how much of that is empty. turn: how fast, next to going round in a circle, and stray: how much of that everyone has in a way of their own.
const hero = P.lines[P.hero], held = L.slice(0, hero.letters.length).reduce((s, l) => s + l.g.m.reduce((a, b) => a + b) * l.z ** 3 / l.tau ** 2, 0), [size, heavy] = shape === 'wide' ? [1, 2500] : [0.42, 1500];
const SWARM = [{ n: 1200, weight: heavy, held, at: hero.from, x: 50, y: 26, deep: 10, hole: 0, turn: 0.6, stray: 0.17 }, { n: 300, weight: heavy, held: 0, at: Pace.SET.titleRead, x: 52, y: 30, deep: 8, hole: 0.6, turn: 1, stray: 0.15 }];
for (const { n, weight, held, at, x, y, deep, hole, turn, stray } of SWARM) for (let i = 0; i < n; i++) {
  const a = 2 * Math.PI * rnd(), out = (hole + (1 - hole) * Math.sqrt(rnd())) * (0.8 + 0.4 * rnd()), q = [size * x * out * Math.cos(a), (size + 1) / 2 * y * out * Math.sin(a), size * deep * normal()], r = Math.hypot(...q), round = Math.sqrt((held + weight) * Math.min(1, r / (size * x)) / Math.hypot(r, 5));      // 5: nobody races round the middle
  loose.push({ at: Math.round((at + P.before) * BIG), q, v: [-turn * q[1] / r, turn * q[0] / r, 0].map(v => round * (v + stray * normal())), m: around(weight / n) });
}
// Each letter from its own size, place and time to the page's.
const groups = [], soft = [], small = [], rate = [], q = [], v = [], m = []; let N = 0;
for (const l of L) {
  l.from = N; const n = l.g.m.length; groups.push(N, n, l.at, l.out - l.at, 20 * l.turns); soft.push(SOFT * l.z); small.push(l.tau / 600); rate.push(l.rate); N += n;      // 600 small steps while it is written, whatever its size and however slow its clock
  for (let b = 0; b < n; b++) { q.push(l.x + l.z * l.g.q[b][0], -l.y + l.z * (l.g.q[b][1] - 0.5), l.deep + l.z * l.g.q[b][2]); v.push(...l.g.v[b].map(x => x * l.z / l.tau)); m.push(l.g.m[b] * l.z ** 3 / l.tau ** 2); }
}
for (const f of loose) { groups.push(N++, 1, f.at, 0, 0); soft.push(SOFT); small.push(0); rate.push(1); q.push(...f.q); v.push(...f.v); m.push(f.m); }
const doubles = a => Buffer.from(Float64Array.from(a).buffer), ints = a => Buffer.from(Int32Array.from(a).buffer); writeFileSync(`${dir}/page.bin`, Buffer.concat([ints([N, soft.length, K, 0]), doubles([1 / BIG, FAR]), ints(groups), doubles(soft), doubles(small), doubles(rate), doubles(q), doubles(v), doubles(m)])); console.log(`${shape}: ${L.length} letters, ${N} bodies, ${P.T + P.before} units of time`);
execFileSync('clang', ['-O3', '-ffast-math', '-fno-finite-math-only', '-mcpu=native', '-fobjc-arc', '-framework', 'Foundation', '-framework', 'Metal', fileURLToPath(new URL('flight.m', import.meta.url)), '-o', `${dir}/flight`]);
execFileSync(`${dir}/flight`, [dir, '5'], { stdio: 'inherit' });

const file = openSync(`${dir}/own.bin`); let at = 0;           // every letter on its own clock, 120 moments to a writing time
for (const l of L) {
  const w = l.g.m.length, own = Buffer.alloc(12 * w * (4 * l.turns + 1)), n = 120, aim = l.g.target.map(t => Solver.thin(curve(t), n)); readSync(file, own, 0, own.length, at); at += own.length; l.sum = l.most = 0;
  for (let i = 0; i <= n; i++) aim.forEach((t, p) => { const a = Math.max(0, i - 1), b = Math.min(n, i + 1), tx = t[2 * b] - t[2 * a], ty = t[2 * b + 1] - t[2 * a + 1], o = 12 * (w * i + p), x = (own.readFloatLE(o) - l.x) / l.z - t[2 * i], y = (own.readFloatLE(o + 4) + l.y) / l.z + 0.5 - t[2 * i + 1], e = i % n ? Math.abs(x * ty - y * tx) / (Math.hypot(tx, ty) + 1e-9) : Math.hypot(x, y); l.sum += e * e / (n + 1) / l.g.pens; l.most = Math.max(l.most, e); });
}
const off = L.map(l => Math.sqrt(l.sum)).sort((a, b) => a - b), lost = L.filter(l => !(l.most < 0.05)).sort((a, b) => b.most - a.most), proof = { letters: L.length, bodies: N, time: P.T + P.before, typical: +off[off.length >> 1].toFixed(5), worst: +Math.max(...L.map(l => l.most)).toFixed(4), lost: lost.length };
writeFileSync(`${dir}/proof.json`, JSON.stringify(proof)); console.log(JSON.stringify(proof), lost.slice(0, 8).map(l => `${l.c}@${l.line} ${l.most.toFixed(2)}`).join(', '));
