// Gravity for asterized text. Units: x-height = 1, G = 1, one writing-time = 1. Writing runs from t = 0 to 1.
//
//   t < 0   every body in the sentence pulls on every other (found by running gravity backwards from t = 0)
//   0..1    each letter feels only its own masses, so its solved flight plays out exactly
//   t > 1   everything pulls on everything again
globalThis.Sim = (() => {
  const BEFORE = 2.4, AFTER = 1.1, PER = 300;
  const FINE = 4, SHARED = 2;   // steps per saved sample: writing is exacting, the shared drift is not

  // Place letters on lines. Returns bodies at t = 0, grouped by letter.
  function layout(text, font, maxWidth) {
    const words = text.trim().split(/\s+/).filter(Boolean), lines = [[]], missing = new Set();
    const adv = c => font.glyphs[c]?.advance ?? 0, wide = w => [...w].reduce((s, c) => s + adv(c), 0);
    let x = 0;
    for (const w of words) {
      const len = wide(w);
      if (x > 0 && x + font.space + len > maxWidth) { lines.push([]); x = 0; }
      if (x > 0) x += font.space;
      for (const c of w) {
        if (!font.glyphs[c]) { missing.add(c); continue; }
        lines.at(-1).push([c, x]); x += adv(c);
      }
    }
    const pitch = 2.5, span = l => l.length ? l.at(-1)[1] + adv(l.at(-1)[0]) : 0, letters = [];
    lines.forEach((l, i) => {
      const ox = -span(l) / 2, oy = ((lines.length - 1) / 2 - i) * pitch - 0.5;
      for (const [c, cx] of l) letters.push({ c, x: ox + cx, y: oy, g: font.glyphs[c] });
    });
    return { letters, width: Math.max(1, ...lines.map(span)), height: (lines.length - 1) * pitch + 2, missing: [...missing] };
  }

  // A letter alone in its own gravity draws the same from the front at any depth and any steady drift in depth.
  // So each gets its own, and the words line up from straight on and nowhere else. Both change smoothly along the
  // line, so depth reads as a surface rather than noise.
  function stance(l, i) {
    const z = l.s ?? 1, at = l.phase ?? i, drift = (1.9 + 1.1 * Math.sin(at * 0.9)) * z + (l.deep ?? 0);
    return { z, drift, depth: 1.2 * Math.sin(at * 0.55 + 0.8) * z - drift / 2 };
  }

  // Free masses that belong to no letter. They appear at the instant writing starts, scattered through a volume as deep as
  // the page is wide, moving every which way; running time backwards finds where they must have come from. While letters
  // are written they feel only each other, so they cannot smudge anything. field: { n, radius, height, seed }.
  function strays({ n, radius, height, seed }) {
    let s = seed * 7919 + 1 | 0; const rnd = () => { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const q = new Float64Array(3 * n), v = new Float64Array(3 * n), m = new Float64Array(n);
    for (let i = 0; i < 3 * n; i += 3) {
      const r = radius * Math.sqrt(rnd()), a = 2 * Math.PI * rnd(), speed = 5 + 13 * rnd(), up = 2 * rnd() - 1, h = 2 * Math.PI * rnd(), flat = Math.sqrt(1 - up * up);
      q[i] = r * Math.cos(a); q[i + 1] = (rnd() - 0.5) * height; q[i + 2] = r * Math.sin(a); v[i] = speed * flat * Math.cos(h); v[i + 1] = speed * up; v[i + 2] = speed * flat * Math.sin(h); m[i / 3] = 0.4 * 12 ** rnd();
    }
    return { q, v, m };
  }

  function bodies(letters, field) {
    const extra = field ? strays(field) : null, n = letters.reduce((s, l) => s + l.g.m.length, 0) + (field?.n ?? 0);
    const q = new Float64Array(3 * n), v = new Float64Array(3 * n), m = new Float64Array(n), groups = [], pens = [];
    let k = 0;
    letters.forEach((l, i) => {
      const { z, drift, depth } = stance(l, i);
      groups.push([k, k + l.g.m.length, z * z]);
      l.g.m.forEach((mass, j) => {
        m[k] = mass * z ** 3;   // scaling lengths by z and mass by z^3 leaves the timing unchanged
        for (let d = 0; d < 3; d++) { q[3 * k + d] = l.g.q[j][d] * z; v[3 * k + d] = l.g.v[j][d] * z; }
        q[3 * k] += l.x; q[3 * k + 1] += l.y; q[3 * k + 2] += depth; v[3 * k + 2] += drift;
        if (j < l.g.pens) pens.push({ body: k, letter: i, stroke: j });
        k++;
      });
    });
    if (extra) { q.set(extra.q, 3 * k); v.set(extra.v, 3 * k); m.set(extra.m, k); groups.push([k, n, 1]); }
    return { n, q, v, m, groups, pens };
  }

  // Pairs, each visited once. x, y, z sit in their own arrays because that is markedly faster than one packed array.
  let X = new Float64Array(0), Y = X, Z = X, AX = X, AY = X, AZ = X;
  function pull(q, m, a, lo, hi, e2) {
    if (X.length < hi) [X, Y, Z, AX, AY, AZ] = Array.from({ length: 6 }, () => new Float64Array(hi * 2));
    for (let i = lo; i < hi; i++) { X[i] = q[3 * i]; Y[i] = q[3 * i + 1]; Z[i] = q[3 * i + 2]; AX[i] = AY[i] = AZ[i] = 0; }
    for (let i = lo; i < hi; i++) {
      const x = X[i], y = Y[i], z = Z[i], mi = m[i]; let ax = 0, ay = 0, az = 0;
      for (let j = i + 1; j < hi; j++) {
        const dx = X[j] - x, dy = Y[j] - y, dz = Z[j] - z, r2 = dx * dx + dy * dy + dz * dz + e2, f = 1 / (r2 * Math.sqrt(r2)), fj = f * m[j], fi = f * mi;
        ax += dx * fj; ay += dy * fj; az += dz * fj; AX[j] -= dx * fi; AY[j] -= dy * fi; AZ[j] -= dz * fi;
      }
      AX[i] += ax; AY[i] += ay; AZ[i] += az;
    }
    for (let i = lo; i < hi; i++) { a[3 * i] = AX[i]; a[3 * i + 1] = AY[i]; a[3 * i + 2] = AZ[i]; }
  }

  // Leapfrog. way = -1 runs the same motion backwards.
  function* march(q, v, m, groups, e2, way, sub, samples, put, per = PER) {
    const dt = way / (per * sub), a = new Float64Array(q.length), all = () => { for (const [l, h, s] of groups) pull(q, m, a, l, h, e2 * (s ?? 1)); };
    all();
    for (let s = 1; s <= samples; s++) {
      for (let k = 0; k < sub; k++) {
        for (let i = 0; i < q.length; i++) { v[i] += 0.5 * dt * a[i]; q[i] += dt * v[i]; }
        all();
        for (let i = 0; i < q.length; i++) v[i] += 0.5 * dt * a[i];
      }
      put(s, q);
      yield;
    }
  }

  // Generator, so a page can spread the work over frames. Yields progress 0..1, returns the flight.
  // letters: [{ x, y, g: solved glyph, s: size, phase }]
  function* flight(letters, font, { before = BEFORE, after = AFTER, per = PER, fine = FINE, shared = SHARED, soft = font.softening, field } = {}) {
    const b = bodies(letters, field), nb = Math.round(before * per), na = Math.round(after * per), total = nb + per + na;
    const pos = new Float32Array((total + 1) * 3 * b.n), at = s => (_, q) => pos.set(q, s(_) * 3 * b.n);
    const q0 = b.q.slice(), v0 = b.v.slice(), one = [[0, b.n]]; let done = 0;
    pos.set(b.q, nb * 3 * b.n);
    for (const _ of march(b.q, b.v, b.m, b.groups, font.softening ** 2, 1, fine, per, at(s => nb + s), per)) yield ++done / total;
    for (const _ of march(b.q, b.v, b.m, one, soft ** 2, 1, shared, na, at(s => nb + per + s), per)) yield ++done / total;
    for (const _ of march(q0, v0, b.m, one, soft ** 2, -1, shared, nb, at(s => nb - s), per)) yield ++done / total;
    return { ...b, pos, start: { q: q0, v: v0 }, samples: total + 1, t0: -before, t1: 1 + after, per };
  }
  function* run(text, font, maxWidth = 1e9) { const L = layout(text, font, maxWidth); return { ...L, ...(yield* flight(L.letters, font)) }; }

  // The font as a file anyone can replay: the rules on top, then one letter per line.
  function spec({ glyphs, ...head }) {
    const lines = Object.entries(glyphs).map(([c, g]) => `  ${JSON.stringify(c)}: ${JSON.stringify(g)}`);
    return `${JSON.stringify(head, null, 2).slice(0, -2)},\n  "glyphs": {\n${lines.join(',\n')}\n  }\n}\n`;
  }

  const finish = g => { let r; while (!(r = g.next()).done); return r.value; };
  return { run, flight, stance, strays, bodies, spec, finish, march, layout, BEFORE, AFTER, PER, FINE, SHARED };
})();
