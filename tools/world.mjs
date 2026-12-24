// The home page as one simulation: every letter on it, and every free mass, in one space from the first moment to the last.
//
//   node tools/world.mjs wide|tall <folder> [passes, 9]     ->   the motion, in <folder>/<shape>   (Mac only)
//   node tools/pack.mjs wide|tall <folder>                  ->   viewer/world-wide.bin or world-tall.bin
//
// Every body pulls on every other, except that a letter is on its own while it is being written. So the letters are the ones
// the fonts already hold, and lines are written one after another down the page while the rest of it keeps moving. What has to
// be found is where everything was at t = 0; flight.m does that. The proof is the recording itself: it is one run forward
// from there, with nobody helping, and here we measure how far each pen strays from its letter in it.
import { execFileSync } from 'node:child_process';
import { mkdirSync, openSync, readSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { fonts, layout } from './layout.mjs';
import { curve } from './word.mjs';
const [shape, folder, passes = 9] = process.argv.slice(2), dir = `${folder}/${shape}`, P = layout(shape); mkdirSync(dir, { recursive: true });
const BIG = 60, SOFT = 0.05, PULL = 0.1, FAR = 1.5;      // big steps per unit of time. How soft a letter's own gravity is, for its size; then how hard the shared one is, and how soft
const K = P.T * BIG, L = P.lines.flatMap(l => l.letters.map(k => ({ line: l.id, c: k.c, g: fonts[l.face].glyphs[k.c], x: k.x, y: l.y, z: l.z, tau: l.tau, deep: k.deep, at: Math.round(l.from * BIG) })));
// Free masses, to fill the sky. Each is somewhere on the page at some moment, going some way, and light enough to bother no one.
let seed = 3; const rnd = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const loose = Array.from({ length: Math.round(P.end * P.W / 90) }, (_, i, n = Math.round(P.end * P.W / 90)) => { const at = Math.floor(rnd() * K), s = 2 + 5 * rnd(), up = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), flat = Math.sqrt(1 - up * up); return { at, q: [(rnd() - 0.5) * P.W * 1.1, -P.end * i / n, (rnd() - 0.5) * 60], v: [s * flat * Math.cos(a) / 2, s * up / 2, s * flat * Math.sin(a)], m: 0.02 }; });

// Each letter from its own size, place and time to the page's.
const groups = [], soft = [], q = [], v = [], m = []; let N = 0;
for (const l of L) {
  if (10 % l.tau) throw Error(`a writing time must divide 10, not ${l.tau}`); l.from = N; const n = l.g.m.length; groups.push(N, n, l.at, l.tau * BIG, 10 / l.tau); soft.push(SOFT * l.z); N += n;      // 600 small steps while it is written, whatever its size
  for (let b = 0; b < n; b++) { q.push(l.x + l.z * l.g.q[b][0], -l.y + l.z * (l.g.q[b][1] - 0.5), l.deep + l.z * l.g.q[b][2]); v.push(...l.g.v[b].map(x => x * l.z / l.tau)); m.push(l.g.m[b] * l.z ** 3 / l.tau ** 2); }
}
for (const f of loose) { groups.push(N++, 1, f.at, 0, 1); soft.push(SOFT); q.push(...f.q); v.push(...f.v); m.push(f.m); }
const doubles = a => Buffer.from(Float64Array.from(a).buffer), ints = a => Buffer.from(Int32Array.from(a).buffer); writeFileSync(`${dir}/page.bin`, Buffer.concat([ints([N, soft.length, K, 0]), doubles([1 / BIG, FAR, PULL, 0]), ints(groups), doubles(soft), doubles(q), doubles(v), doubles(m)])); console.log(`${shape}: ${L.length} letters, ${N} bodies, ${P.T} units of time`);
execFileSync('clang', ['-O3', '-ffast-math', '-fno-finite-math-only', '-mcpu=native', '-fobjc-arc', '-framework', 'Foundation', '-framework', 'Metal', fileURLToPath(new URL('flight.m', import.meta.url)), '-o', `${dir}/flight`]);
execFileSync(`${dir}/flight`, [dir, '5', String(passes)], { stdio: 'inherit' });

const file = openSync(`${dir}/run.bin`), frame = Buffer.alloc(12 * N); for (const l of L) { l.aim = l.g.target.map(t => Solver.thin(curve(t), l.tau * BIG)); l.sum = l.most = 0; }
for (let k = 0; k <= K; k++) {
  const now = L.filter(l => k >= l.at && k <= l.at + l.tau * BIG); if (!now.length) continue; readSync(file, frame, 0, 12 * N, 12 * N * k);
  for (const l of now) l.aim.forEach((t, p) => { const n = l.tau * BIG, i = k - l.at, a = Math.max(0, i - 1), b = Math.min(n, i + 1), tx = t[2 * b] - t[2 * a], ty = t[2 * b + 1] - t[2 * a + 1], o = 12 * (l.from + p), x = (frame.readFloatLE(o) - l.x) / l.z - t[2 * i], y = (frame.readFloatLE(o + 4) + l.y) / l.z + 0.5 - t[2 * i + 1], e = i % n ? Math.abs(x * ty - y * tx) / (Math.hypot(tx, ty) + 1e-9) : Math.hypot(x, y); l.sum += e * e / (n + 1) / l.g.pens; l.most = Math.max(l.most, e); });
}
const off = L.map(l => Math.sqrt(l.sum)).sort((a, b) => a - b), lost = L.filter(l => !(l.most < 0.05)).sort((a, b) => b.most - a.most), proof = { letters: L.length, bodies: N, time: P.T, typical: +off[off.length >> 1].toFixed(5), worst: +Math.max(...L.map(l => l.most)).toFixed(4), lost: lost.length };
writeFileSync(`${dir}/proof.json`, JSON.stringify(proof)); console.log(JSON.stringify(proof), lost.slice(0, 8).map(l => `${l.c}@${l.line} ${l.most.toFixed(2)}`).join(', '));
