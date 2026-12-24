// node tools/pack.mjs wide|tall <folder>     the motion found by world.mjs, made small enough for a web page
//
//   viewer/world-<shape>.bin   gzip of: length of the head, the head as JSON, then every path as numbers of 1 to 5 bytes
//
// A path is kept only while its body could be on screen: ten moments per unit of time, or about thirty across a letter
// while it is written. Each is stored as the change in its change, which is nearly always small.
import { readFileSync, openSync, readSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { layout, fonts } from './layout.mjs';
const [shape, folder, only] = process.argv.slice(2), dir = `${folder}/${shape}`, P = layout(shape, only ? +only : undefined), BIG = 60, KEY = 6, GRAIN = 32, DEEP = 4, FINE = 256;
const head = readFileSync(`${dir}/meta.bin`), N = head.readInt32LE(0), K = head.readInt32LE(8), start = readFileSync(`${dir}/start.bin`), mass = b => start.readDoubleLE(48 * N + 8 * b);
const file = openSync(`${dir}/run.bin`), X = new Float32Array(3 * N * (K + 1)); { const b = Buffer.from(X.buffer); for (let at = 0; at < b.length;) at += readSync(file, b, at, Math.min(1 << 29, b.length - at), at); }
const pos = (b, k, d) => X[3 * (N * k + b) + d], when = Y => P.first + 0.3 + P.rate * Math.max(0, Y - 10) + P.holds.filter(h => h.y < Y).reduce((s, h) => s + h.time, 0);
const front = Array.from({ length: K + 1 }, (_, k) => { let a = 0, b = P.end; for (let i = 0; i < 30; i++) { const m = (a + b) / 2; when(m) > k / BIG ? b = m : a = m; } return a; });      // where the reading line is at each moment
// A free mass belongs with whichever line it is nearest in depth when it first comes into view.
const seen0 = (b, k) => { const y = -pos(b, k, 1); return y > front[k] - 80 && y < front[k] + 40; };
let base = 0;                                            // the depth of the line being packed. Depths are kept relative to it
const [ABOVE, BELOW] = shape === 'wide' ? [84, 44] : [80, 36], seen = (b, k) => { const x = pos(b, k, 0), y = -pos(b, k, 1), z = pos(b, k, 2) - base; return y > front[k] - ABOVE && y < front[k] + BELOW && Math.abs(x) < P.W / 2 + 6 + Math.min(40, 0.35 * Math.abs(z)); };

const streams = Array.from({ length: 7 }, () => []), put = (s, x) => { let u = x < 0 ? -2 * x - 1 : 2 * x; while (u > 127) { streams[s].push(u % 128 + 128); u = Math.floor(u / 128); } streams[s].push(u); };
function path(s, n, at) { let a = 0, b = 0; for (let i = 0; i < n; i++) { const x = at(i), d = x - a; put(s, i < 1 ? x : i < 2 ? d : d - b); a = x; b = i < 1 ? 0 : d; } }
let kept = 0;
function track(b) {                                      // when it is on screen, and where
  const on = []; for (let k = 0; k <= K; k += KEY) on.push(seen(b, k)); const runs = []; for (let i = 0; i < on.length; i++) if (on[i] || on[i - 1] || on[i + 1]) { const r = runs.at(-1); r && r[0] + r[1] === i ? r[1]++ : runs.push([i, 1]); }
  put(0, runs.length); let last = 0; for (const [i, n] of runs) { put(0, i - last); put(0, n); last = i + n; kept += n; for (let d = 0; d < 3; d++) path(1 + d, n, j => Math.round((pos(b, (i + j) * KEY, d) - (d < 2 ? 0 : base)) * (d < 2 ? GRAIN : DEEP))); }
}
let b = 0; const lines = P.lines.map(l => {
  base = l.base; const pens = [], heavy = [], every = Math.max(1, Math.round(l.tau * BIG / (l.z > 3 ? 100 : 30))), steps = l.tau * BIG / every;
  for (const k of l.letters) {
    const at = b, letter = JSON.parse(JSON.stringify([k.c, k.link ? 1 : 0])), g = l.id === P.letter ? calm().whole : calm()[l.face][k.c], n = g.m.length, p = g.pens; for (let i = 0; i < p; i++) pens.push([at + i, letter[1]]); const rest = Array.from({ length: n - p }, (_, i) => at + p + i).sort((x, y) => mass(y) - mass(x)); heavy.push(...(l.z > 3 ? rest : rest.slice(0, 1))); b += n;
  }
  for (const [p] of pens) { track(p); const s = Math.round(l.from * BIG); for (let d = 0; d < 3; d++) path(4 + d, steps + 1, i => Math.round((pos(p, s + i * every, d) - (d < 2 ? 0 : base)) * (d < 2 ? FINE / Math.min(8, Math.max(1, l.z)) : DEEP))); } heavy.forEach(track);
  const { id, text, x, y, z, tau, from, end, face, tag, width, wave, base: deep, links, block } = l, r = (x, d = 4) => +x.toFixed(d); return { id, text, x: r(x), y: r(y), z: r(z), tau, from: r(from), end: r(end), face, tag, width: r(width), wave: r(wave, 1), base: deep, links, block, steps, pens: pens.length, blue: pens.flatMap(([, link], i) => link ? [i] : []), heavy: heavy.length, ...(l.id === P.letter ? { m: heavy.map(b => +(mass(b) * l.tau ** 2 / l.z ** 3).toFixed(3)) } : {}) };
});
function calm() { return calm.it ??= JSON.parse(readFileSync(`${folder}/calm.json`)); }
const home = b => { let k = 0; while (k < K && !seen0(b, k)) k += KEY; const z = pos(b, Math.min(k, K), 2); return P.lines.reduce((a, l) => Math.abs(l.base - z) < Math.abs(a.base - z) ? l : a).base; };
const free = N - b, loose = []; for (; b < N; b++) { base = home(b); loose.push(base); track(b); }
const json = Buffer.from(JSON.stringify({ W: P.W, T: K / BIG, rate: P.rate, first: P.first, end: P.end, holds: P.holds, film: P.film, hero: P.hero, mine: P.mine, letter: P.letter, input: P.input, bodies: N, proof: JSON.parse(readFileSync(`${dir}/proof.json`)), loose, key: KEY / BIG, grain: [GRAIN, DEEP, FINE], lines, sizes: streams.map(s => s.length) })), size = Buffer.alloc(4); size.writeUInt32LE(json.length);
const out = gzipSync(Buffer.concat([size, json, ...streams.map(s => Buffer.from(s))]), { level: 9 }); writeFileSync(new URL(`../viewer/world-${shape}.bin`, import.meta.url), out);
console.log(`${shape}: ${N} bodies, ${lines.reduce((s, l) => s + l.pens + l.heavy, free)} drawn, ${kept} moments, ${(out.length / 1e6).toFixed(2)} MB  (${streams.map(s => (s.length / 1e3).toFixed(0)).join('+')} KB before gzip)`);
