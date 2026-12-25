// Type words, watch them form.
{
const $ = id => document.getElementById(id), { smooth } = Library, cv = $('sky'), ink = Ink(cv), HINT = $('note').textContent;
let flight = null, strips = null, job = null, asks = 0, asked = 0, t = 0, last = 0;
const reel = Reel({ play: $('play'), time: $('time'), mark: $('mark') }), lean = reel.lean;
const view = { on: false, enter() { if (!flight && !job) start(); } };
const tilt = Tilt(cv, { onGrab(s) { s.yaw += lean(); s.pitch += 0.32 * lean(); reel.face(); } });

async function start() {
  const mine = ++asks, text = Library.plain($('text').value), emoji = await Library.lend(text); if (mine !== asks) return;
  const font = emoji ? { ...Library.font, glyphs: { ...emoji.glyphs, ...Library.font.glyphs } } : Library.font;
  asked = performance.now(); const { width: W, height: H } = cv.getBoundingClientRect(), all = Sim.layout(text, font, 1e9).width;
  let lines = 1; while (lines < 4 && all / lines / (lines * 2.5) > W / H * 1.3) lines++;
  job = Sim.run(text, font, lines > 1 ? all / lines * 1.18 : 1e9);
}
function pack(F) {                                   // trails never change once flown, so they go to the graphics card once
  const pens = new Set(F.pens.map(p => p.body)), trail = ink.pack(F.pens.length * F.samples), dust = ink.pack((F.n - pens.size) * Math.ceil(F.samples / 3));
  const at = (b, s) => 3 * (s * F.n + b), put = (to, b, step) => { for (let s = 0; s < F.samples; s += step) { const o = at(b, s); to.put(F.pos[o], F.pos[o + 1], F.pos[o + 2], F.t0 + s / F.per, s + step < F.samples, 1, 0, 0, Ink.star(b)); } };
  for (let b = 0; b < F.n; b++) pens.has(b) ? put(trail, b, 1) : put(dust, b, 3);
  if (strips) for (const s of Object.values(strips)) ink.free(s);
  strips = { trail: ink.strip(trail.buffer, trail.count), dust: ink.strip(dust.buffer, dust.count), dots: ink.strip(new ArrayBuffer(20), 1, {}) }; F.isPen = pens;
}
function work(dt) {
  const end = performance.now() + (flight ? Math.max(12, dt * 500) : 90); let r;
  while (performance.now() < end) if ((r = job.next()).done) {
    job = null; flight = r.value; pack(flight); reel.load(flight.t0 + 1, flight.t1);
    $('note').textContent = flight.missing.length ? `This font has no asterized shape for ${flight.missing.join(' ')}` : HINT; return;
  }
  if (performance.now() - asked > 900) $('note').textContent = `Rewinding gravity, ${Math.round(100 * r.value)}%`;
}
function dots(F, look) {                                   // where every body is right now
  const s = Math.min(F.samples - 1.001, Math.max(0, (t - F.t0) * F.per)), i = s | 0, f = s - i, to = ink.pack(2 * F.n), masses = $('masses').checked;
  for (let b = 0; b < F.n; b++) {
    const pen = F.isPen.has(b); if (!pen && !masses) continue;
    const o = 3 * (i * F.n + b), p = o + 3 * F.n, q = [0, 1, 2].map(d => F.pos[o + d] * (1 - f) + F.pos[p + d] * f), size = look.dot(pen ? undefined : 0.45 + 0.22 * Math.log1p(F.m[b]));
    to.put(...q, 0, true, size, pen ? 0 : 1, 0, Ink.star(b)); to.put(...q, 0, false, size, pen ? 0 : 1);
  }
  return ink.strip(to.buffer, to.count, strips.dots);
}
function draw(dt) {
  const { W, H } = ink.begin(Library.SKY); tilt.step(dt); if (!flight?.n) return;
  const yaw = tilt.yaw + lean(), pitch = tilt.pitch + 0.32 * lean(), scale = Math.min(W * 0.86 / flight.width, H * 0.62 / flight.height, H * 0.3) * (0.5 + 0.5 * smooth(-1.3, 0.55, t));
  const width = Math.max(1.6, scale * 0.09), range = 2.3 * Math.abs(Math.cos(yaw)) + flight.width / 2 * Math.abs(Math.sin(yaw)), base = { x: W / 2, y: H / 2, scale, yaw, pitch, range }, look = Guise.at(t, width);
  if ($('masses').checked) ink.draw(strips.dust, { ...base, ...look.mass, t });
  ink.draw(strips.trail, { ...base, ...look.pen, t });
  strips.dots = dots(flight, look); ink.draw(strips.dots, { ...base, near: look.pen.near, far: look.pen.far, near2: look.mass.near, far2: look.mass.far, t: 1, life: 9, fade: 0.1, width: Math.max(3.4, width), star: look.pen.star, star2: look.mass.star, vary: look.pen.vary });
}
function frame(now) {
  requestAnimationFrame(frame); const dt = Math.min(0.05, (now - last) / 1000 || 0); last = now; if (!view.on) return;
  if (job) work(dt); reel.step(dt, !!tilt.held); t = reel.t; draw(dt);
}
let wait; $('text').addEventListener('input', () => { clearTimeout(wait); wait = setTimeout(start, 350); });
// Every symbol there is, to tap. Faces first.
const faces = $('faces'), open = $('emoji'); open.hidden = !Library.emoji.length;
open.addEventListener('click', () => {
  faces.hidden = !faces.hidden; open.setAttribute('aria-expanded', !faces.hidden); if (faces.children.length) return;
  faces.replaceChildren(...Library.emoji.sort((a, b) => b.length - a.length).map(c => { const b = document.createElement('button'); b.textContent = c; return b; }));
});
faces.addEventListener('click', e => {
  const c = e.target.closest('button')?.textContent, box = $('text'); if (!c || box.value.length + c.length > box.maxLength) return;
  box.setRangeText(c, box.selectionStart, box.selectionEnd, 'end'); start();
});
cv.addEventListener('keydown', e => { if (e.key === ' ') { e.preventDefault(); reel.set(!reel.playing); } });
Library.changed(() => { flight ? start() : 0; });
const hot = window.claude?.hot; hot?.snapshot?.(() => ({ text: $('text').value })); const boot = d => { if (d?.text) { $('text').value = d.text; start(); } }; hot?.ready ? hot.ready(boot) : boot(hot?.data);
if (!ink) $('note').textContent = 'This browser cannot draw 3D graphics (WebGL 2), which these letters need.'; else { Library.view('write', view); requestAnimationFrame(frame); }
globalThis.writer = { get state() { return { t, yaw: tilt.yaw, held: !!tilt.held, playing: reel.playing, busy: !!job, n: flight?.n }; }, seek: reel.seek };
}
