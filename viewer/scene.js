// Draws one flight (a word, or a single letter) on a WebGL canvas, for the home and discovery pages.
globalThis.Scene = (() => {
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, SKY = '#17131a', REVEAL = 1.015;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), smooth = (a, b, x) => { x = clamp((x - a) / (b - a)); return x * x * (3 - 2 * x); }, mix = (a, b, f) => a + (b - a) * f;
function show(F) {
  const pens = new Set(F.pens.map(p => p.body)), pack = Ink.pack, trail = pack(F.pens.length * F.samples), dust = pack((F.n - pens.size) * Math.ceil(F.samples / 3));
  const put = (to, b, step) => { for (let s = 0; s < F.samples; s += step) { const o = 3 * (s * F.n + b); to.put(F.pos[o], F.pos[o + 1], F.pos[o + 2], F.t0 + s / F.per, s + step < F.samples, 1, 0, 0, Ink.star(b)); } };
  for (let b = 0; b < F.n; b++) pens.has(b) ? put(trail, b, 1) : put(dust, b, 3);
  return { F, pens, trail, dust, on: new Map() };
}
const strip = (S, ink, name) => { if (!S.on.has(ink)) S.on.set(ink, {}); const o = S.on.get(ink); return o[name] ??= ink.strip(S[name].buffer, S[name].count); };
const fresh = (S, ink, name, p) => { if (!S.on.has(ink)) S.on.set(ink, {}); const o = S.on.get(ink); return o[name] = ink.strip(p.buffer, p.count, o[name] ?? {}); };      // redrawn every frame
const free = S => S?.on.forEach((o, ink) => Object.values(o).forEach(ink.free));
const where = (F, t, b) => { const s = clamp((t - F.t0) * F.per, 0, F.samples - 1.001), i = s | 0, f = s - i, o = 3 * (i * F.n + b), p = o + 3 * F.n; return [0, 1, 2].map(d => F.pos[o + d] * (1 - f) + F.pos[p + d] * f); };
const FLAT = { t: 1, life: 9, fade: 0.1 };
// at: { x, y, dy, scale, yaw, pitch, t, alpha, thick }
function draw(S, ink, { x, y, dy = 0, scale, yaw = 0, pitch = 0, t, alpha = 1, thick = 0.09, extra, told, set }) {
  const { F } = S; if (alpha < 0.01) return; const width = Math.max(1.6, scale * thick), range = (F.deep ?? 2.3) * Math.abs(Math.cos(yaw)) + F.width / 2 * Math.abs(Math.sin(yaw)), base = { x, y, dy, scale, yaw, pitch, range }, look = Guise.at(told ? REVEAL : t, width, set);
  if (told) { look.pen.life = Math.max(0.05, t); look.mass.alpha = 0.95; look.mass.life = 0.1; }      // told: pens and masses look different from the start
  ink.draw(strip(S, ink, 'dust'), { ...base, ...look.mass, t, alpha: look.mass.alpha * alpha }); extra?.(base);
  ink.draw(strip(S, ink, 'trail'), { ...base, ...look.pen, t, alpha: look.pen.alpha * alpha });
  const to = Ink.pack(2 * F.n); for (let b = 0; b < F.n; b++) { const pen = S.pens.has(b), q = where(F, t, b), size = look.dot(pen ? undefined : 0.45 + 0.22 * Math.log1p(F.m[b])); to.put(...q, 0, true, size, pen ? 0 : 1, 0, Ink.star(b)); to.put(...q, 0, false, size, pen ? 0 : 1); }
  ink.draw(fresh(S, ink, 'dots', to), { ...base, ...FLAT, near: look.pen.near, far: look.pen.far, near2: look.mass.near, far2: look.mass.far, width: Math.max(3.4, width), alpha, star: told ? 0 : look.pen.star, star2: told ? 0 : look.mass.star, vary: told ? 0 : look.pen.vary });
}
// One clock per word: gathers, lingers when it reads best, scatters, and starts over. hold: stay at the reading moment.
function Clock(hold) {
  let rest = 0; return { t: calm ? REVEAL : -0.75, again() { this.t = calm ? REVEAL : -0.75; rest = 0; }, get settled() { return this.t > 1; },
    step(dt, still) {
      if (calm) return; if (hold && this.t >= 1) { rest += dt; this.t = 1.015 + 0.03 * Math.sin(rest * 0.7); return; }                 // sways, so nothing ever stands still
      const near = 1 - smooth(0.012, 0.09, Math.abs(this.t - REVEAL)); if (still && near > 0.5) return;
      this.t += dt / (hold ? 2.1 : 2.6) * (1 - (hold ? 0.3 : 0.955) * near) * (this.t > REVEAL ? 0.7 : 1); if (this.t > 2.02 && (rest += dt) > 0.4) this.again();
    } };
}
const lean = t => calm ? 0 : 1 - smooth(-0.7, 0.93, t);              // every run starts from the side and swings round to the front
// Something centred, with no depth or drift of its own (see stance in sim.js): what you see is just what its masses do.
const loner = g => { const phase = -0.8 / 0.55; return { x: -(g.advance ?? g.width) / 2, y: -0.5, g, phase, deep: -(1.9 + 1.1 * Math.sin(phase * 0.9)) }; };
return { show, draw, where, fresh, free, Clock, lean, loner, clamp, smooth, mix, calm, SKY, REVEAL, FLAT };
})();
