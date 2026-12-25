// The home page. With Asterize on, the whole page is one recorded simulation and scrolling moves its time (world.js). Off, it
// is plain type and the pictures sit in frames.
{
const $ = id => document.getElementById(id), root = document.documentElement, all = s => [...document.querySelectorAll(s)];
const { show, draw, where, fresh, free, Clock, lean, loner, clamp, smooth, mix, calm, SKY, REVEAL, FLAT } = Scene, PULL = '#a9e4ff';
const ink = Ink($('sky')), frameInk = { get it() { return this.made ??= Ink(document.createElement('canvas')); } };
let on = root.dataset.mode === 'on', font = null, film = null, last = 0, world = null;

// ---- the pictures. box is where to draw, p how far through, 0 to 1 ----
const hero = { clock: Clock(true) }, mine = { clock: Clock(false) }; let single = null, tilts = [], clockwork = 0;
const turned = () => tilts.reduce((s, t) => s + t.yaw, 0), tipped = () => tilts.reduce((s, t) => s + t.pitch, 0), grabbed = () => tilts.some(t => t.held);
const fit = (S, box, tall = 0.3) => Math.min(box.w * 0.86 / S.F.width, box.h * tall);
const pictures = {
  side(ink, box, p) {
    if (!hero.show) return; const { t } = hero.clock, l = lean(t), turn = 1.25 * smooth(0.1, 0.45, p) * (1 - smooth(0.62, 0.92, p));
    draw(hero.show, ink, { x: box.x + box.w / 2, y: box.y + box.h / 2, scale: fit(hero.show, box, 0.34) * mix(1, 0.8, l), yaw: turned() + l + turn, pitch: tipped() + 0.32 * l + 0.12 * turn, t });
  },
  gravity(ink, box, p) {
    if (!single) return; const t = calm ? REVEAL : mix(-0.4, 1.03, clamp((p - 0.04) / 0.84)), scale = Math.min(box.w * 0.42, box.h * 0.7), { F } = single;
    draw(single, ink, { x: box.x + box.w / 2, y: box.y + box.h * 0.52, scale, yaw: 0.55 * (1 - smooth(-0.2, 0.75, t)), t, thick: 0.065, told: true, extra(base) {
      const to = Ink.pack(2 * F.n), pen = where(F, t, 0); for (let b = 1; b < F.n; b++) { const q = where(F, t, b), r2 = q.reduce((s, x, d) => s + (x - pen[d]) ** 2, 0.0025), size = Math.min(3.9, F.m[b] / r2 / 9); to.put(...q, 0, true, size); to.put(...pen, 0, false, size); }
      ink.draw(fresh(single, ink, 'pull', to), { ...base, ...FLAT, near: PULL, far: '#5f7fc4', width: Math.max(1.2, scale * 0.012), alpha: 0.8 * smooth(-0.35, 0, t) * (1 - smooth(1, 1.03, t)) });      // who is pulling, and how hard
    } });
  },
  solve(ink, box, p, alpha = 1) {
    if (!film) return; const n = film.looks.length - 1, at = calm ? n : clamp((p - 0.04) / 0.82) * n, i = Math.min(n - 1, at | 0), f = at - i, A = film.looks[i], B = film.looks[i + 1], P = 61, { yaw = 0, pitch = 0, dy = 0 } = box;
    const xy = k => [0, 1].map(d => mix(A.pen[2 * k + d], B.pen[2 * k + d], f)), aim = k => [film.aim[2 * k], film.aim[2 * k + 1]], half = film.advance / 2, scale = box.scale ?? Math.min(box.w * 0.42, box.h * 0.7);
    const base = { x: box.x + box.w / 2, y: box.y + box.h * 0.52, dy, scale, range: 1, yaw, pitch, ...FLAT }, put = (to, [x, y], join) => to.put(x - half, y - 0.5, 0, 0, join), path = (at, step = 1) => { const to = Ink.pack(P); for (let k = 0; k < P; k += step) put(to, at(k), k + step < P); return to; };
    ink.draw(fresh(film, ink, 'aim', path(aim)), { ...base, near: '#4a404e', far: '#4a404e', width: scale * 0.15, alpha });
    const off = Ink.pack(2 * P); for (let k = 0; k < P; k += 3) { put(off, xy(k), true); put(off, aim(k), false); }
    ink.draw(fresh(film, ink, 'off', off), { ...base, near: '#ff6d5e', far: '#ff6d5e', width: Math.max(1.2, scale * 0.012), alpha: 0.9 * alpha });      // how far off it still is
    const seen = Ink.pack(2 * A.cross.length); for (const c of A.cross) { put(seen, c, true); put(seen, c, false); }
    if (seen.count) ink.draw(fresh(film, ink, 'cross', seen), { ...base, near: PULL, far: PULL, width: Math.max(4, scale * 0.045), alpha: 0.75 * alpha });      // where masses cross the page
    ink.draw(fresh(film, ink, 'pen', path(xy)), { ...base, near: '#ffd36b', far: '#ffd36b', width: Math.max(1.6, scale * 0.065), alpha });
  },
  // Tap and drag, drawn like the solver's picture: gray where the finger is going, gold where it has been. x, y: where it taps. long: how far it drags, at: how far it is. down, 0 to 1: touching
  hand(ink, { x, y, size, long, at, down, ring, alpha }) {
    if (alpha < 0.01) return; const S = hand, flat = { x, y, scale: 1, range: 1, ...FLAT }, line = (a, b) => { const to = Ink.pack(2); to.put(a, 0, 0, 0, true); to.put(b, 0, 0, 0, false); return to; };
    ink.draw(fresh(S, ink, 'way', line(0, long)), { ...flat, near: '#4a404e', far: '#4a404e', width: size * 0.24, alpha }); if (Math.abs(at) > 1) ink.draw(fresh(S, ink, 'gone', line(0, at)), { ...flat, near: '#ffd36b', far: '#ffd36b', width: size * 0.075, alpha });
    if (ring > 0 && ring < 1) { const to = Ink.pack(49), r = size * (0.12 + 0.5 * Math.sqrt(ring)); for (let k = 0; k < 49; k++) to.put(r * Math.cos(k / 24 * Math.PI), r * Math.sin(k / 24 * Math.PI), 0, 0, k < 48); ink.draw(fresh(S, ink, 'ring', to), { ...flat, near: PULL, far: PULL, width: size * 0.05, alpha: alpha * (1 - ring) }); }
    const up = 1 - down, base = { x: x + at + size * 0.2 * up, y: y + size * 0.2 * up, scale: size * (1 + 0.12 * up), yaw: 0.5 + 0.3 * at / long, pitch: 0.5 - 0.3 * up, range: 0.75, ...FLAT, near: '#ffd36b', far: '#ff6d5e' };
    for (const [name, width, dim] of [['back', 0.035, 0.45], ['front', 0.075, 1]]) ink.draw(fresh(S, ink, name, S[name]), { ...base, width: size * width, alpha: alpha * dim });
  },
  yours(ink, box) {
    const S = mine.show; if (!S?.F.n) return; const t = mine.clock.t, l = lean(t); draw(S, ink, { x: box.x + box.w / 2, y: box.y + box.h / 2, scale: fit(S, box) * mix(1, 0.8, l), yaw: turned() + l, pitch: tipped() + 0.32 * l, t });
  },
};

// A pointing hand in three dimensions: its outline, fingertip first, and the same again behind it for thickness. The fingertip is on the page and the wrist comes towards you.
const hand = (() => {
  const P = [[-0.13, -0.14], [-0.09, -0.04], [0, 0], [0.09, -0.04], [0.13, -0.14], [0.135, -0.4], [0.14, -0.6], [0.17, -0.49], [0.26, -0.44], [0.35, -0.49], [0.385, -0.66], [0.41, -0.55], [0.5, -0.5], [0.585, -0.56], [0.615, -0.73], [0.64, -0.64], [0.72, -0.59], [0.8, -0.66], [0.83, -0.82], [0.82, -1.05], [0.75, -1.28], [0.66, -1.46], [0.65, -1.62], [0.09, -1.62], [0.07, -1.46], [-0.07, -1.24], [-0.27, -1.02], [-0.42, -0.86], [-0.41, -0.75], [-0.3, -0.72], [-0.14, -0.85], [-0.13, -0.5]];
  const n = P.length, at = (i, f) => { const [a, b, c, d] = [-1, 0, 1, 2].map(k => P[(i + k + n) % n]); return [0, 1].map(k => b[k] + f / 2 * (c[k] - a[k] + f * (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k] + f * (3 * (b[k] - c[k]) + d[k] - a[k])))); };
  const outline = deep => { const to = Ink.pack(6 * n + 1); for (let k = 0; k <= 6 * n; k++) { const [x, y] = at((k / 6 | 0) % n, k % 6 / 6); to.put(x, y, -0.5 * y - deep, 0, k < 6 * n); } return to; };
  return { on: new Map(), front: outline(0), back: outline(0.2) };
})();

// ---- every frame ----
const closing = $('yours'), plates = all('.plate').map(cv => ({ cv, cx: cv.getContext('2d'), name: cv.closest('section').dataset.figure, clock: 0 }));
const near = yes => { if (yes && !mine.near) mine.clock.again(); mine.near = yes; };      // start from the beginning when it comes into view
const LOOP = { side: 11, gravity: 9, solve: 11, yours: 1 };
function playing(dt) { hero.clock.step(dt, grabbed()); mine.clock.step(dt, grabbed()); }
function frames(dt) {
  near(closing.getBoundingClientRect().top < 0.75 * innerHeight);
  for (const p of plates) {
    const r = p.cv.getBoundingClientRect(); if (r.bottom < 0 || r.top > innerHeight || !r.width) continue; const dpr = Math.min(2, devicePixelRatio || 1), w = Math.round(r.width * dpr), h = Math.round(r.height * dpr); if (p.cv.width !== w || p.cv.height !== h) { p.cv.width = w; p.cv.height = h; }
    if (!grabbed()) p.clock = (p.clock + dt / LOOP[p.name]) % 1; const g = frameInk.it; g.begin(SKY, { width: r.width, height: r.height }); pictures[p.name](g, { x: 0, y: 0, w: r.width, h: r.height }, calm ? 1 : p.clock); p.cx.drawImage(g.canvas, 0, 0, w, h);
  }
}
function frame(now) {
  requestAnimationFrame(frame); const dt = Math.min(0.05, (now - last) / 1000 || 0); last = now;
  work(); playing(dt); tilts.forEach(t => t.step(dt)); clockwork = (clockwork + dt / LOOP.solve) % 1; if (on) world.frame(dt, turned(), tipped()); else frames(dt);
}
const jobs = []; function fly(text, then, from = font) { jobs.push({ it: Sim.run(text, from), then }); }
function work() { const end = performance.now() + (hero.show || on ? 3 : 12);      // once there is something to watch, leave the frame to it
  while (jobs.length && performance.now() < end) { const r = jobs[0].it.next(); if (r.done) jobs.shift().then(r.value); } }

// ---- the switch ----
const dials = all('#mode input'), mark = () => { root.dataset.mode = on ? 'on' : 'off'; dials.forEach(d => { d.checked = d.value === root.dataset.mode; }); };
const heads = () => all('main>section').map(s => ({ s, y: world.data?.lines.find(l => l.text === s.querySelector('h1,h2').textContent || s.querySelector('h1,h2').textContent.startsWith(l.text + ' '))?.y ?? 0 }));
function set(yes, keep = true) {                                         // and stay at the same part of the page. keep: remember it for next time
  if (yes === on) return; const H = innerHeight, here = (!on ? all('main>section').findLast(s => s.getBoundingClientRect().top < H * 0.5) : world.data && heads().findLast(h => h.y <= (world.where().y ?? 0) + 1)?.s) || $('hero'), first = here.id === 'hero';
  on = yes; mark(); if (keep) try { localStorage.setItem('asterize-mode', root.dataset.mode); } catch { }
  if (on) { world.measure(true); if (first) world.again(); else world.seek(heads().find(h => h.s === here).y + 9); }
  else scrollTo({ top: first ? 0 : here.getBoundingClientRect().top + scrollY + 1, behavior: 'instant' });
}
mark(); dials.forEach(d => d.addEventListener('change', () => set(d.value === 'on'))); $('on').onclick = () => { set(true); world.again(); };
// Typing "debug" anywhere brings up a choice of view: without perspective, as the letters are solved, or with. Escape puts it away.
const lens = $('lens'), look = v => { Ink.eye = +v; lens.querySelector(`[value="${v}"]`).checked = true; }; let typed = '';
lens.addEventListener('change', e => look(e.target.value)); look('0'); addEventListener('input', e => { if (/debug$/i.test(e.target.value)) lens.hidden = false; });
addEventListener('keydown', e => { if (e.key === 'Escape' && !lens.hidden) { lens.hidden = true; look('0'); } if (e.key.length === 1) typed = (typed + e.key.toLowerCase()).slice(-5); if (typed === 'debug') { lens.hidden = false; typed = ''; } });
let asked = 0, emoji = null;
async function write() {
  const turn = ++asked, text = $('words').value.trim().replace(/[\ufe0e\ufe0f\u200d]/g, ''); if (!text) return;
  if (/[^\x20-\x7e]/.test(text)) { try { emoji ??= (await (await fetch('fonts/Emoji.json')).json()).glyphs; } catch { } if (turn !== asked) return; }      // only fetched when someone types one
  jobs.splice(0, jobs.length, ...jobs.filter(j => j.keep)); fly(text, F => {
    $('lacks').hidden = !F.missing.length; $('lacks').textContent = `No asterized shape for ${F.missing.join(' ')} yet.`; if (F.n) { free(mine.show); mine.show = show(F); mine.clock.again(); }
  }, { ...font, glyphs: { ...emoji, ...font.glyphs } });
}
let wait; for (const [a, b] of [['words', 'say'], ['say', 'words']]) $(a).addEventListener('input', () => { $(b).value = $(a).value; clearTimeout(wait); wait = setTimeout(write, 300); });

async function begin() {
  if (!ink) throw Error('no WebGL 2');
  world = World.create(ink, { root, sheet: $('sheet'), text: $('type'), track: $('track'), clock: $('clock'), field: $('field'), pictures: {
    film: b => pictures.solve(ink, { x: b.x, y: b.y, w: 0, h: 0, scale: b.side, yaw: b.yaw, pitch: b.pitch, dy: b.dy }, calm ? 1 : clockwork, b.alpha),
    hand: b => pictures.hand(ink, b),
    typed: () => $('say').value.trim() !== 'hello',                       // the word in the recording. Any other is flown here and now, on its own
    mine(b) { near(true); const S = mine.show; if (this.typed() && S?.F.n) draw(S, ink, { x: b.x, y: b.y, dy: b.dy, scale: Math.min(b.width / S.F.width, b.tall / 1.9), yaw: b.yaw + lean(mine.clock.t), pitch: b.pitch, t: mine.clock.t }); },
  } }); world.failed = () => { if (on) set(false, false); }; $('type').addEventListener('pointerdown', e => { if (e.target.closest('.read')) e.stopPropagation(); }); $('field').addEventListener('pointerdown', e => e.stopPropagation());
  tilts = all('[data-drag]').map(e => Tilt(e, { scrolls: true, back: 4 })); requestAnimationFrame(frame);
  const get = async f => { const r = await fetch(f); if (!r.ok) throw Error(f); return r.json(); }, [book, demo] = await Promise.all([get('fonts/EBGaramond.json'), get('demo.json')]);
  font = book; film = { ...demo.film, on: new Map() };
  fly('asterization', F => { hero.show = show(F); hero.clock.again(); }); jobs[0].keep = true;
  jobs.push({ keep: true, it: Sim.flight([loner(film)], book, { before: 0.6, after: 0.3, soft: 0.05 }), then: F => { single = show({ ...F, width: film.advance }); } }); write();
}
begin().catch(e => { console.warn(e); on = false; mark(); root.dataset.plain = ''; $('mode').disabled = true; $('on').hidden = true; document.querySelector('.switch legend').textContent = 'Asterize needs WebGL 2'; });
globalThis.home = { set, find: t => world.find(t), get state() { return { on, world: world?.state, hero: hero.clock.t, shown: !!hero.show, single: !!single, mine: mine.show?.F.n ?? 0, jobs: jobs.length, tilt: turned(), tip: tipped() }; } };
}
