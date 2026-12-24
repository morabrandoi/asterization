// Starts tools/flight.m on a set of letters and free masses, and talks to it.
import { execFileSync, spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { curve } from './word.mjs';
export const BIG = 60, SOFT = 0.05;                       // big steps per unit of time
const fine = tau => { if (10 % tau) throw Error(`a writing time must divide 10, not ${tau}`); return 10 / tau; };      // small steps in each: 600 while a letter is written, whatever its size
export const crossing = g => { const th = [], P = g.pens; for (let i = 0; i < P; i++) th.push(...g.q[i], ...g.v[i]); for (let i = P; i < g.m.length; i++) { const q = g.q[i], v = g.v[i], t = -q[2] / v[2]; th.push(q[0] + v[0] * t, q[1] + v[1] * t, t, ...v, Math.log(g.m[i])); } return Float64Array.from(th); };
const bytes = a => Buffer.from(a.buffer, a.byteOffset, a.byteLength);
// letters: [{ target, P, K, th, x, y, z, tau, deep, at }], at in big steps. free: [{ q, v, m, at }]. K: how many big steps in all.
export async function engine(dir, letters, free, K, hands) {
  mkdirSync(dir, { recursive: true }); const groups = [], parts = []; let k = 0;
  for (const l of letters) { l.from = k; const len = l.tau * BIG, n = len * fine(l.tau); groups.push(k, l.P + l.K, l.at, len, fine(l.tau), l.P); k += l.P + l.K; parts.push(bytes(Float64Array.of(l.x, -l.y - l.z / 2, l.z, l.tau, l.deep)), bytes(l.th)); for (const t of l.target) parts.push(bytes(Solver.thin(curve(t), n))); }
  for (const f of free) { groups.push(k++, 1, f.at, 0, 1, 0); parts.push(bytes(Float64Array.of(...f.q, ...f.v, f.m))); }
  const head = Buffer.alloc(32); [k, letters.length + free.length, K, 0].forEach((x, i) => head.writeInt32LE(x, 4 * i)); head.writeDoubleLE(1 / BIG, 16); head.writeDoubleLE(SOFT, 24); writeFileSync(`${dir}/meta.bin`, Buffer.concat([head, bytes(Int32Array.from(groups))])); writeFileSync(`${dir}/letters.bin`, Buffer.concat(parts));
  const exe = `${dir}/flight`; execFileSync('clang', ['-O3', '-ffast-math', '-fno-finite-math-only', '-mcpu=native', '-fobjc-arc', '-framework', 'Foundation', '-framework', 'Metal', fileURLToPath(new URL('flight.m', import.meta.url)), '-o', exe]);
  const run = spawn(exe, [dir, String(hands)], { stdio: ['pipe', 'pipe', 'inherit'] }), heard = []; let ear; createInterface({ input: run.stdout }).on('line', s => { heard.push(JSON.parse(s)); ear?.(); }); run.on('exit', c => { if (c) { console.error('flight stopped', c); process.exit(1); } });
  const say = async s => { if (s) run.stdin.write(s + '\n'); while (!heard.length) await new Promise(r => { ear = r; }); return heard.shift(); }; await say();
  return {
    bodies: k, say, stop: () => run.stdin.end(),
    // One step of every letter towards its shape. Gives how far off each was before it, and what it is now.
    async fix(fit, firm, good, tries) { const r = await say(`fix ${fit} ${firm} ${good} ${tries}`), b = readFileSync(`${dir}/found.bin`), f = new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); let o = 0; for (const l of letters) { l.rms = f[o]; l.worst = f[o + 1]; const D = 6 * l.P + 7 * l.K; l.th = f.slice(o + 2, o + 2 + D); o += 2 + D; } return { ...r, good }; },
  };
}
