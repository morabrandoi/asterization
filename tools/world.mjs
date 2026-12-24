// The home page as one simulation: every letter on it, and every free mass, in one gravity from the first moment to the last.
//
//   node tools/calm.mjs <folder>                ->   letters that stay predictable, in <folder>/calm.json
//   node tools/world.mjs wide|tall <folder>     ->   the motion, in <folder>/<shape>   (Mac only)
//   node tools/pack.mjs wide|tall <folder>      ->   viewer/world-wide.bin or world-tall.bin
//
// Every letter must be written at its own moment while everything else on the page pulls on it. So go round and round: work
// out the pull of everyone's present motion on everyone else, let each letter adjust its own masses to it, fly them all
// again. When nothing moves any more, that is one motion of one crowd. The proof is the last step: take where everything is
// at t = 0, and let it run forward once, with nobody helping.
import { copyFileSync, existsSync, openSync, readFileSync, readSync, writeFileSync } from 'node:fs';
import { BIG, crossing, engine } from './engine.mjs';
import { layout } from './layout.mjs';
import { curve } from './word.mjs';
const [shape, folder, only = 'all', rounds = 60, hands = 5] = process.argv.slice(2), dir = `${folder}/${shape}`, SEED = 3, began = Date.now(), log = (...a) => console.log(((Date.now() - began) / 1000).toFixed(0).padStart(4) + 's', ...a);
const P = layout(shape, only === 'all' ? undefined : +only), calm = JSON.parse(readFileSync(`${folder}/calm.json`)), K = P.T * BIG;
const L = P.lines.flatMap(l => l.letters.map((k, j) => { const g = l.id === P.letter ? calm.whole : calm[l.face][k.c]; return { key: `${l.text} ${j}`, line: l.id, c: k.c, target: g.target, P: g.pens, K: g.m.length - g.pens, th: crossing(g), x: k.x, y: l.y, z: l.z, tau: l.tau, deep: k.deep, home: k.deep, at: Math.round(l.from * BIG) }; }));
// Free masses, to fill the sky. Each is somewhere on the page at some moment, going some way, and light enough to bother no one.
let seed = SEED; const rnd = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const n = Math.round(P.end * P.W / 90), free = Array.from({ length: n }, (_, i) => { const at = Math.floor(rnd() * K), s = 2 + 5 * rnd(), up = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), flat = Math.sqrt(1 - up * up); const y = P.end * i / n, near = P.lines.reduce((a, b) => Math.abs(b.y - y) < Math.abs(a.y - y) ? b : a).base; return { at, q: [(rnd() - 0.5) * P.W * 1.1, -y, near + (rnd() - 0.5) * 200], v: [s * flat * Math.cos(a) / 2, s * up / 2, s * flat * Math.sin(a)], m: 0.02 }; });
const saved = `${dir}/letters.json`, going = process.env.RESUME && existsSync(saved) ? JSON.parse(readFileSync(saved)) : null; if (going) for (const l of L) { const was = going[l.key]; if (was?.length === l.th.length + 1 && !(process.env.FRESH ?? '').split(',').includes(`${l.line} ${l.c}`)) { l.deep = l.home + was[0]; l.th = Float64Array.from(was.slice(1)); } }      // RESUME=1 carries on from the last round, for every line whose words are the same; FRESH='29 o' starts line 29's o again
const E = await engine(dir, L, free, K, hands); log(`${L.length} letters, ${E.bodies} bodies, ${P.T} units of time`); await E.say('fly 0'); if (going) for (let i = 0; i < 3; i++) await E.say('fly 1');

// The proof. Everything starts where it is at t = 0 and runs forward once. How far is each pen from its letter?
async function prove() {
await E.say('run'); const N = E.bodies, file = openSync(`${dir}/run.bin`), frame = Buffer.alloc(12 * N);
for (const l of L) { l.aim = l.target.map(t => Solver.thin(curve(t), l.tau * BIG)); l.sum = l.most = 0; }
for (let k = 0; k <= K; k++) {
  const now = L.filter(l => k >= l.at && k <= l.at + l.tau * BIG); if (!now.length) continue; readSync(file, frame, 0, 12 * N, 12 * N * k);
  for (const l of now) l.aim.forEach((t, p) => { const n = l.tau * BIG, i = k - l.at, a = Math.max(0, i - 1), b = Math.min(n, i + 1), tx = t[2 * b] - t[2 * a], ty = t[2 * b + 1] - t[2 * a + 1], o = 12 * (l.from + p), x = (frame.readFloatLE(o) - l.x) / l.z - t[2 * i], y = (frame.readFloatLE(o + 4) + l.y) / l.z + 0.5 - t[2 * i + 1], e = i % n ? Math.abs(x * ty - y * tx) / (Math.hypot(tx, ty) + 1e-9) : Math.hypot(x, y); l.sum += e * e / (n + 1) / l.P; l.most = Math.max(l.most, e); });
}
const off = L.map(l => Math.sqrt(l.sum)).sort((a, b) => a - b), lost = L.filter(l => !(l.most < 0.05)).sort((a, b) => b.most - a.most);
return { lost, off }; }
function finish(off, lost) {
const proof = { letters: L.length, bodies: E.bodies, time: P.T, typical: +off[off.length >> 1].toFixed(5), worst: +Math.max(...L.map(l => l.most)).toFixed(4), lost: lost.length }; writeFileSync(`${dir}/proof.json`, JSON.stringify(proof));
log('done', JSON.stringify(proof));
}
// Always from its own place, and never by more than a quarter of the way to its neighbor.
const shift = l => { l.deep = l.home + (rnd() < 0.5 ? -1 : 1) * (1.5 + 3.5 * rnd()) * l.z; return E.say(`move ${L.indexOf(l)} ${l.deep}`); };
// Still lost after that? Then take the answer of a twin that lies still, or failing that send its masses past at other speeds.
const change = async l => { l.tries = (l.tries ?? 0) + 1; await shift(l); if (l.tries < 2) return; const twin = L.filter(o => o !== l && o.c === l.c && o.target === l.target && o.tau === l.tau && o.moved < 1e-4 && o.most < 0.05).sort((a, b) => a.moved - b.moved)[0]; if (twin) l.th = twin.th.slice(); await E.say(twin ? `take ${L.indexOf(l)} ${L.indexOf(twin)}` : `vary ${L.indexOf(l)} ${l.tries * 1000 + L.indexOf(l)}`); };
for (const l of L) if ((process.env.CHANGE ?? '').split(',').includes(`${l.line} ${l.c}`)) { l.tries = 1; await change(l); }      // CHANGE='26 n' does that at once
let s = going ? 1 : 0, r = 0;
for (let turn = 0; turn < 12; turn++) {
for (let good = 0; r < rounds; r++) {
  s = Math.min(1, s + 1 / 4); const f = await E.say(`fly ${s}`), x = await E.fix(!going && r < 5 ? 1 : 5, !going && r < 4 ? 1e-2 : 1e-3, !going && r < 5 ? 0 : r < 12 ? 0.0035 : 0.0045, !going && r < 4 ? 1 : 8);
  const rms = L.map(l => l.rms).sort((a, b) => a - b), bad = L.filter(l => !(l.worst < 0.03)).sort((a, b) => b.worst - a.worst);
  log(`round ${r}  pull ${s.toFixed(2)}  off by ${rms[rms.length >> 1].toFixed(4)} typical, ${rms[rms.length * 0.99 | 0].toFixed(3)} for 1 in 100  ${bad.length} not good (${bad.slice(0, 5).map(l => `${l.c}@${l.line} ${l.worst.toFixed(2)}`).join(', ')})  ${L.filter(l => !(l.rms < x.good && l.worst < 4 * x.good)).length} adjusted  moved ${f.moved.map(x => x.toPrecision(2)).join(' ')}  ${f.s}+${x.s}s`);
  // A letter stuck far from its shape starts again from the answer of the same letter elsewhere on the page, if that one holds; the second time, at another depth.
  for (const l of bad) { const stuck = l.worst > 0.7 * (l.before ?? Infinity) && l.worst > 0.06; l.before = l.worst; if (!stuck) continue; const twins = L.filter(o => o !== l && o.c === l.c && o.target === l.target && o.tau === l.tau && o.worst < 0.02), twin = twins.sort((a, b) => Math.abs(a.z - l.z) - Math.abs(b.z - l.z) || a.worst - b.worst)[(l.moves = (l.moves ?? 0) + 1) % twins.length]; if (twin) { await E.say(`take ${L.indexOf(l)} ${L.indexOf(twin)}`); l.th = twin.th.slice(); l.before = Infinity; if (l.moves > 1) await shift(l); log(`  ${l.c}@${l.line} starts again from ${twin.c}@${twin.line}`); } }
  writeFileSync(saved, JSON.stringify(Object.fromEntries(L.map(l => [l.key, [l.deep - l.home, ...l.th]])))); if (s === 1 && !bad.length) { copyFileSync(saved, saved.replace('.json', '-good.json')); if (++good > (turn ? 0 : 1)) break; } else good = 0;
}
// Everyone holds. Now fly until nobody's path changes. Letters that never settle are pairs with a near miss between them, one
// flying on from its writing and the other back from its own, each upsetting the other. Move one of them a little in depth.
let left = [], least = Infinity; for (let i = 0, idle = 0; i < 30; i++) { const { moved } = await E.say('fly 1'), b = readFileSync(`${dir}/moved.bin`); left = L.map((l, j) => [l.moved = b.readFloatLE(4 * j), l]).filter(x => x[0] > 0.3).sort((a, b) => b[0] - a[0]); log('settling', moved.map(x => x.toPrecision(2)).join(' '), ` ${left.length} still moving:`, left.slice(0, 8).map(([m, l]) => `${l.c}@${l.line} ${m.toFixed(1)}`).join(', ')); if (moved[2] < 1e-5) break; if (left.length < least) { least = left.length; idle = 0; } else if (++idle > 3) break; }
const { lost, off } = await prove(); log(`forward, unaided: ${lost.length} lost  ${lost.slice(0, 12).map(l => `${l.c}@${l.line} ${l.most.toFixed(2)}`).join(', ')}`);
if (!lost.length || turn === 11) { finish(off, lost); break; }
// Move the ones that wobble, not the ones they upset: those lie still, and the next round touches them up.
const wobble = left.slice(0, 12).filter((_, i) => !(i % 2)).map(x => x[1]); for (const l of wobble.length ? wobble : lost.filter(l => l.moved > 1e-4).slice(0, 12)) await change(l);
}
E.stop(); process.exit();
