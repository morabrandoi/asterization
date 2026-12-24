// node --test tests/*.mjs    Checks the engine the viewer really runs, on the fonts it really ships.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
const root = new URL('..', import.meta.url);
(0, eval)(readFileSync(new URL('viewer/sim.js', root), 'utf8'));
const fonts = readdirSync(new URL('fonts/', root)).filter(f => f.endsWith('.asterized.json')).map(f => JSON.parse(readFileSync(new URL('fonts/' + f, root), 'utf8')));

// Distance from each drawn point to the nearest bit of its target stroke.
function offLine(F, font) {
  const zero = Math.round(-F.t0 * F.per), out = [];
  for (const p of F.pens) {
    const L = F.letters[p.letter], line = font.glyphs[L.c].target[p.stroke].map(([x, y]) => [x + L.x, y + L.y]);
    let worst = 0;
    for (let s = 0; s <= F.per; s += 5) {
      const o = 3 * ((zero + s) * F.n + p.body), x = F.pos[o], y = F.pos[o + 1]; let best = 9;
      for (let i = 1; i < line.length; i++) {
        const [ax, ay] = line[i - 1], bx = line[i][0] - ax, by = line[i][1] - ay, u = Math.max(0, Math.min(1, ((x - ax) * bx + (y - ay) * by) / (bx * bx + by * by || 1)));
        best = Math.min(best, Math.hypot(ax + u * bx - x, ay + u * by - y));
      }
      worst = Math.max(worst, best);
    }
    out.push([L.c, worst]);
  }
  return out;
}

for (const font of fonts) {
  const chars = Object.keys(font.glyphs).filter(c => font.glyphs[c].fit?.ok);
  test(`${font.font}: every solved letter is drawn on its line`, () => {
    for (let i = 0; i < chars.length; i += 8) {
      const F = Sim.finish(Sim.run(chars.slice(i, i + 8).join(''), font));
      for (const [c, d] of offLine(F, font)) assert.ok(d < 0.035, `${c} strays ${d.toFixed(3)}`);
    }
  });
  test(`${font.font}: no body stands still, none is pinned`, () => {
    for (let i = 0; i < chars.length; i += 8) {                 // how far each travels while writing: a pen may turn on the spot for an instant
      const F = Sim.finish(Sim.run(chars.slice(i, i + 8).join(''), font)), zero = Math.round(-F.t0 * F.per), far = new Float64Array(F.n);
      for (let k = zero; k < zero + F.per; k++) for (let b = 0; b < F.n; b++) { const o = 3 * (k * F.n + b), u = o + 3 * F.n; far[b] += Math.hypot(F.pos[u] - F.pos[o], F.pos[u + 1] - F.pos[o + 1], F.pos[u + 2] - F.pos[o + 2]); }
      far.forEach((d, b) => assert.ok(d > 0.3, `body ${b} of ${chars.slice(i, i + 8).join('')} moves only ${d.toFixed(2)}`));
    }
  });
}

test('fly forward from the rewound past, shared then private gravity, and the words appear', () => {
  const font = fonts[0], F = Sim.finish(Sim.run('gravity', font)), e2 = font.softening ** 2;
  const nb = Math.round(-F.t0 * F.per), q = F.start.q.slice(), v = F.start.v.slice();   // the state at the very start
  let ends = 0;
  for (const _ of Sim.march(q, v, F.m, [[0, F.n]], e2, 1, Sim.SHARED, nb, (s, p) => { if (s === nb) p.forEach((x, i) => { ends = Math.max(ends, Math.abs(x - F.pos[3 * nb * F.n + i])); }); }));
  assert.ok(ends < 1e-5, `start of writing missed by ${ends}`);
  const pos = F.pos.slice(); let k = nb;
  for (const _ of Sim.march(q, v, F.m, F.groups, e2, 1, Sim.FINE, F.per, (s, p) => pos.set(p, (nb + s) * 3 * F.n)));
  for (const [c, d] of offLine({ ...F, pos }, font)) assert.ok(d < 0.035, `${c} strays ${d.toFixed(3)}`);
  console.log(`# rewound ${-F.t0} writing-times with ${F.n} bodies in one gravity, came back within ${ends.toExponential(1)}`);
});
