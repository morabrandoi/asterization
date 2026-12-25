// One line of a page as drawable strips. All bodies in the line share one gravity before and after it is written.
// Points are stored in slices of 1/8 writing-time, so a line at rest only draws the slices its ink is in.
globalThis.Lines = (() => {
  const BEFORE = 1.75, AFTER = 1, PER = 48, SLICE = 6, TOTAL = Math.round((BEFORE + 1 + AFTER) * PER / SLICE);
  const COARSE = 2, OPT = { before: BEFORE, after: AFTER, per: PER, fine: 20, shared: 2, soft: 0.15 };   // the shared drift may be softer: only the writing must be exact
  const writing = c => c * SLICE >= BEFORE * PER && c * SLICE < (BEFORE + 1) * PER, points = c => (writing(c) ? SLICE : SLICE / COARSE) + 1;
  function offsets(bodies) { const o = [0]; for (let c = 0; c < TOTAL; c++) o.push(o[c] + bodies * points(c)); return o; }
  const SIZE = 20;
  // Points for a list of bodies. at(body, sample, out) fills a position; samples outside [0, last] are left out.
  function pack(list, last, pair, at, only = () => true) {
    const from = offsets(list.length), buf = new ArrayBuffer(SIZE * from[TOTAL]), f = new Float32Array(buf), u = new Uint8Array(buf), p = [0, 0, 0], stars = list.map((_, i) => Ink.star(i)); let k = 0;
    for (let c = 0; c < TOTAL; c++) {
      const step = writing(c) ? 1 : COARSE, s0 = c * SLICE, on = s0 + SLICE <= last && only(c);
      for (const [i, b] of list.entries()) for (let j = 0; j <= SLICE; j += step, k++) {
        if (on) at(b, s0 + j, p); f[5 * k] = p[0]; f[5 * k + 1] = p[1]; f[5 * k + 2] = p[2]; f[5 * k + 3] = (s0 + j) / PER - BEFORE;
        u[20 * k + 16] = on && j < SLICE ? stars[i] : 0; u[20 * k + 17] = 64; u[20 * k + 18] = pair(b);
      }
    }
    return buf;
  }
  const heaviest = (m, a, b) => { let k = a; for (let j = a; j < b; j++) if (m[j] > m[k]) k = j; return k; };

  // letters: [{ x, y, s, g, phase, link }]. One line in its own gravity.
  function build(letters, font, field) {
    const F = Sim.finish(Sim.flight(letters, font, { ...OPT, field })), heavy = letters.map((l, i) => ({ body: heaviest(F.m, F.groups[i][0] + l.g.pens, F.groups[i][1]) })); for (let i = 0; i < (field?.n ?? 0); i++) heavy.push({ body: F.n - field.n + i });
    const at = (b, s, p) => { const o = 3 * (s * F.n + b.body); p[0] = F.pos[o]; p[1] = F.pos[o + 1]; p[2] = F.pos[o + 2]; };
    return { trail: pack(F.pens, F.samples - 1, p => letters[p.letter].link ? 255 : 0, at), dust: pack(heavy, F.samples - 1, () => 0, at), pens: F.pens.length, specks: heavy.length, bodies: F.n };
  }

  // Alone in its gravity a letter always flies the same path while it is written, so each is flown one time and then
  // stamped: moved, scaled, and given its own drift in depth.
  const flown = new WeakMap(), WRITE = BEFORE * PER;
  function alone(g, font) {
    if (!flown.has(g)) {
      const b = Sim.bodies([{ x: 0, y: 0, g }]), n = g.m.length, pos = new Float32Array(3 * n * (PER + 1)), { drift, depth } = Sim.stance({}, 0), put = (s, q) => { for (let k = 0; k < n; k++) { const o = 3 * (s * n + k); pos[o] = q[3 * k]; pos[o + 1] = q[3 * k + 1]; pos[o + 2] = q[3 * k + 2] - depth - drift * s / PER; } };
      put(0, b.q); for (const _ of Sim.march(b.q, b.v, b.m, b.groups, font.softening ** 2, 1, OPT.fine, PER, put, PER)); for (let k = 0; k < n; k++) { b.q[3 * k + 2] -= depth + drift; b.v[3 * k + 2] -= drift; }
      flown.set(g, { pos, n, q: b.q, v: b.v });                       // q, v: where it all ends up when writing stops
    }
    return flown.get(g);
  }
  const roster = letters => letters.flatMap((l, i) => Array.from({ length: l.g.pens }, (_, k) => ({ l, k, still: Sim.stance(l, i), i })));
  function drawn(font) { return (b, s, p) => { const { l, k, still: { z, drift, depth } } = b, w = alone(l.g, font), t = s - WRITE, o = 3 * (t * w.n + k); p[0] = l.x + z * w.pos[o]; p[1] = l.y + z * w.pos[o + 1]; p[2] = depth + z * w.pos[o + 2] + drift * t / PER; }; }
  // The written part only, at once.
  function stamp(letters, font) { const pens = roster(letters); return { trail: pack(pens, Infinity, b => b.l.link ? 255 : 0, drawn(font), writing), pens: pens.length }; }

  // A line whose bodies also felt the rest of the page. early and late hold the watched bodies at every COARSE sample
  // before and after writing: pens in order, then each letter's heaviest mass, then the free masses, whose positions
  // during writing are in wander.
  function weave(letters, font, early, late, wander) {
    const pens = roster(letters), heavy = letters.map((l, i) => ({ l, k: heaviest(l.g.m, l.g.pens, l.g.m.length), still: Sim.stance(l, i), i })), free = Array.from({ length: wander.length / 3 / (PER + 1) }, (_, i) => ({ free: i })), n = pens.length + heavy.length + free.length, inside = drawn(font); [...pens, ...heavy, ...free].forEach((b, i) => { b.row = i; });
    const at = (b, s, p) => { const t = s - WRITE; if (t >= 0 && t <= PER) { if (b.free === undefined) return inside(b, s, p); const o = 3 * (t * free.length + b.free); p[0] = wander[o]; p[1] = wander[o + 1]; p[2] = wander[o + 2]; return; } const [from, i] = t < 0 ? [early, -t / COARSE - 1] : [late, (t - PER) / COARSE - 1], o = 3 * (i * n + b.row); p[0] = from[o]; p[1] = from[o + 1]; p[2] = from[o + 2]; };
    return { trail: pack(pens, Infinity, b => b.l.link ? 255 : 0, at), dust: pack([...heavy, ...free], Infinity, () => 0, at), pens: pens.length, specks: heavy.length + free.length, bodies: letters.reduce((s, l) => s + l.g.m.length, free.length) };
  }
  return { build, stamp, weave, alone, heaviest, offsets, OPT, COARSE, BEFORE, AFTER, PER, SLICE, TOTAL };
})();
