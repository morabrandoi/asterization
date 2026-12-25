// One stretch of a page. All stretches fly together, step by step, and tell each other where their bodies are, so every
// body on the page pulls on every other. Afterwards this worker hands out finished lines on request.
importScripts('sim.js', 'ink.js', 'lines.js', 'crowd.js');
const { BEFORE, AFTER, PER, COARSE } = Lines, SOFT = 0.3;             // softer than writing: a crowd this size only has to flow
let fonts = [], lines = [], run = 0;
onmessage = async ({ data, ports }) => {
  if (data.id !== undefined) { const l = lines.find(l => l.id === data.id), r = Lines.weave(l.letters, fonts[0], l.early, l.late, l.wander); postMessage({ id: l.id, run, crowd: true, ...r }, [r.trail, r.dust]); return; }
  ({ fonts, run } = data); lines = data.lines.map(l => ({ ...l, letters: l.letters.map(k => ({ ...k, g: fonts[k.f].glyphs[k.c] })) }));
  const inbox = ports.map(() => []); let wake = null; ports.forEach((p, i) => { p.onmessage = e => { inbox[i].push(e.data); wake?.(); }; });
  const swap = async (list, same) => { ports.forEach((p, i) => list ? p.postMessage(list[i], [list[i].buffer]) : p.postMessage(same)); while (inbox.some(b => !b.length)) await new Promise(f => { wake = f; }); wake = null; return inbox.map(b => b.shift()); };

  // Where everything is when writing starts and when it stops.
  const n = lines.reduce((s, l) => s + l.letters.reduce((s, k) => s + k.g.m.length, l.field.n), 0), q0 = new Float64Array(3 * n), v0 = new Float64Array(3 * n), q1 = new Float64Array(3 * n), v1 = new Float64Array(3 * n), m = new Float64Array(n); let k = 0;
  for (const l of lines) {
    const b = Sim.bodies(l.letters); q0.set(b.q, 3 * k); v0.set(b.v, 3 * k); m.set(b.m, k); l.watch = []; const heavy = [];
    l.letters.forEach((c, i) => {
      const w = Lines.alone(c.g, fonts[0]), { z, drift, depth } = Sim.stance(c, i), from = k; heavy.push(from + Lines.heaviest(c.g.m, c.g.pens, w.n));
      for (let j = 0; j < w.n; j++, k++) { const o = 3 * k, u = 3 * j; q0[o + 1] += l.up; q1[o] = c.x + z * w.q[u]; q1[o + 1] = l.up + c.y + z * w.q[u + 1]; q1[o + 2] = depth + drift + z * w.q[u + 2]; for (let d = 0; d < 3; d++) v1[o + d] = z * w.v[u + d]; v1[o + 2] += drift; if (j < c.g.pens) l.watch.push(k); }
    });
    // The line's free masses drift among themselves while the letters are written.
    const f = Sim.strays(l.field), c = l.field.n, place = (to, from, up) => { for (let i = 0; i < 3 * c; i++) to[3 * k + i] = from[i] + (i % 3 === 1 ? up : 0); }; place(q0, f.q, l.up); place(v0, f.v, 0); m.set(f.m, k); l.wander = new Float32Array(3 * c * (PER + 1)); l.wander.set(f.q);
    for (const _ of Sim.march(f.q, f.v, f.m, [[0, c]], fonts[0].softening ** 2, 1, 4, PER, (s, q) => l.wander.set(q, 3 * c * s), PER)); place(q1, f.q, l.up); place(v1, f.v, 0);
    l.watch.push(...heavy); for (let i = 0; i < c; i++) l.watch.push(k++); l.early = new Float32Array(3 * l.watch.length * BEFORE * PER / COARSE); l.late = new Float32Array(3 * l.watch.length * AFTER * PER / COARSE);
  }
  const pull = Crowd.share(m, SOFT ** 2, swap), steps = (BEFORE + AFTER) * PER; let done = 0;
  const keep = name => (s, q) => {
    if (++done % 4 === 0) postMessage({ part: done / steps, run }); if (s % COARSE) return;
    for (const l of lines) { let o = 3 * l.watch.length * (s / COARSE - 1); for (const b of l.watch) { l[name][o++] = q[3 * b]; l[name][o++] = q[3 * b + 1] - l.up; l[name][o++] = q[3 * b + 2]; } }
  };
  await Crowd.fly(q1, v1, pull, 1 / PER, AFTER * PER, keep('late')); await Crowd.fly(q0, v0, pull, -1 / PER, BEFORE * PER, keep('early'));
  ports.forEach(p => p.close()); postMessage({ part: 1, run, ready: true });
};
