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

// And whirls, for the opening. Each has a heavy middle, and specks going round that in a plane of its own and its own way round, so together they turn no way at all. The big ones have arms, and smaller whirls riding in them. They hold together by their own
// weight until the title has gone by. Most are far in front of the page or behind it: from the front that looks the same, and closer by the title's masses would stretch them all into one big swirl. In between go loose specks.
// n: how many whirls, and each: how many bodies in one. size, turn: how far out it goes, and how long going round takes there. deep: how far from the page. drift: how fast it goes. arms, inner: how many arms, and smaller whirls. fall: the letters below pull everybody down, and this makes up for it. seed: which roll of the dice. We looked at a few and kept the liveliest.
const hero = P.lines[P.hero], UNTIL = 13, late = UNTIL - Pace.SET.titleRead, last = Math.round((UNTIL + P.before) * BIG), CORE = [0.45, 0.6], between = ([a, b]) => a + (b - a) * rnd(), sign = () => rnd() < 0.5 ? -1 : 1;
const SKY = shape === 'wide' ? { seed: 44, spread: 1.2, high: 76, middle: 3, fall: 4, stray: 300, big: { n: 9, each: 68, size: [9, 16], turn: [8.5, 12.5], deep: [80, 150], drift: 3, arms: 2, inner: 3 }, small: { n: 20, each: 18, size: [1.8, 5], turn: [2.8, 5], deep: [60, 150], drift: 3.5 } }
  : { seed: 44, spread: 1.2, high: 76, middle: 6, fall: 2.5, stray: 250, big: { n: 10, each: 62, size: [5, 9], turn: [8, 12], deep: [40, 90], drift: 2, arms: 2, inner: 3 }, small: { n: 16, each: 16, size: [1.6, 3.4], turn: [2.8, 5], deep: [30, 90], drift: 2.5 } };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = a => { const n = Math.hypot(...a); return a.map(x => x / n); };
seed = SKY.seed;
function whirl(c, go, { each, size, turn, arms = 0, inner = 0 }) {
  const R = between(size), M = 4 * Math.PI ** 2 * R ** 3 / between(turn) ** 2, core = CORE[inner ? 0 : 1], lean = 1 - 0.46 * rnd(), way = 2 * Math.PI * rnd(), flip = sign(), up = [Math.sqrt(1 - lean * lean) * Math.cos(way), Math.sqrt(1 - lean * lean) * Math.sin(way), lean].map(x => flip * x), side = unit(cross(up, [up[1], up[2], -up[0]])), other = cross(up, side), wind = 1.2 + 2 * rnd(), oval = 0.6 + 0.4 * rnd();      // leaning up to a radian away from us
  const place = (r, a) => { const v = Math.sqrt(M * (core + (1 - core) * r / R) * r * r / (r * r + FAR * FAR) ** 1.5), x = Math.cos(a), y = Math.sin(a); return { q: c.map((o, d) => o + r * (x * side[d] + oval * y * other[d]) + 0.07 * r * normal()), v: go.map((o, d) => o + v * (-y * side[d] + (0.5 + 0.5 * oval) * x * other[d] + 0.15 * normal())) }; };      // going round, give or take
  loose.push({ at: last, ...place(0, 0), m: M * core });
  for (let b = 1; b < each; b++) { const r = R * 0.12 ** (1 - rnd() ** (arms ? 0.55 : 0.75)), a = arms && rnd() < 0.8 ? 2 * Math.PI * Math.floor(arms * rnd()) / arms - wind * Math.log(r / R) + 0.35 * normal() : 2 * Math.PI * rnd(); loose.push({ at: last, ...place(r, a), m: around(M * (1 - core) / (each - 1)) }); }
  for (let i = 0; i < inner; i++) { const { q, v } = place(R * (0.35 + 0.75 * rnd()), 2 * Math.PI * rnd()); whirl(q, v, { ...SKY.small, size: SKY.small.size.map((x, i) => x * (i ? 0.7 : 1)) }); }
}
for (const w of [SKY.big, SKY.small]) for (let i = 0; i < w.n; i++) {      // spread over the window as the title can be read, with their middles off the word
  const go = [0, SKY.fall, 0].map(x => w.drift * normal() - x), R = w.size[1]; let c; do c = [((i + rnd()) / w.n - 0.5) * P.W * SKY.spread, SKY.middle + (rnd() - 0.5) * SKY.high * 1.2, sign() * between(w.deep)]; while (Math.abs(c[1]) < 1.2 * hero.z + 0.2 * R && Math.abs(c[0]) < hero.width / 2);
  whirl(c.map((x, d) => x + late * go[d]), go, w);
}
for (let i = 0; i < SKY.stray; i++) loose.push({ at: Math.round((1 + rnd() * (UNTIL - 1) + P.before) * BIG), q: [(rnd() - 0.5) * P.W * 1.15, SKY.middle + (rnd() - 0.5) * SKY.high * 1.15, 50 * normal()], v: [normal(), normal(), normal()].map(x => 4 * x), m: around(SPECK) });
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
