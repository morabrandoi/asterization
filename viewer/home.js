// The home page: one recorded simulation, whose time scrolling moves (world.js), and the three pictures that are not part of it.
{
const $ = id => document.getElementById(id), root = document.documentElement;
const { show, draw, fresh, free, Clock, lean, clamp, mix, calm, FLAT } = Scene, PULL = '#a9e4ff';
const ink = Ink($('sky')); let live = true, font = null, film = null, last = 0, world = null;

// ---- the pictures ----
const mine = { clock: Clock(false) }; let tilt = null, clockwork = 0, masses = { ...Guise.SET, massChange: World.SET.massChange };
const pictures = {
  solve(ink, box, p, alpha = 1) {
    if (!film) return; const n = film.looks.length - 1, at = calm ? n : clamp((p - 0.04) / 0.82) * n, i = Math.min(n - 1, at | 0), f = at - i, A = film.looks[i], B = film.looks[i + 1], P = 61, { yaw = 0, pitch = 0, dy = 0 } = box;
    const xy = k => [0, 1].map(d => mix(A.pen[2 * k + d], B.pen[2 * k + d], f)), aim = k => [film.aim[2 * k], film.aim[2 * k + 1]], half = film.advance / 2, scale = box.scale;
    const base = { x: box.x, y: box.y, dy, scale, range: 1, yaw, pitch, ...FLAT }, put = (to, [x, y], join) => to.put(x - half, y - 0.5, 0, 0, join), path = (at, step = 1) => { const to = Ink.pack(P); for (let k = 0; k < P; k += step) put(to, at(k), k + step < P); return to; };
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
};

// A pointing hand in three dimensions: its outline, fingertip first, and the same again behind it for thickness. The fingertip is on the page and the wrist comes towards you.
const hand = (() => {
  const P = [[-0.13, -0.14], [-0.09, -0.04], [0, 0], [0.09, -0.04], [0.13, -0.14], [0.135, -0.4], [0.14, -0.6], [0.17, -0.49], [0.26, -0.44], [0.35, -0.49], [0.385, -0.66], [0.41, -0.55], [0.5, -0.5], [0.585, -0.56], [0.615, -0.73], [0.64, -0.64], [0.72, -0.59], [0.8, -0.66], [0.83, -0.82], [0.82, -1.05], [0.75, -1.28], [0.66, -1.46], [0.65, -1.62], [0.09, -1.62], [0.07, -1.46], [-0.07, -1.24], [-0.27, -1.02], [-0.42, -0.86], [-0.41, -0.75], [-0.3, -0.72], [-0.14, -0.85], [-0.13, -0.5]];
  const n = P.length, at = (i, f) => { const [a, b, c, d] = [-1, 0, 1, 2].map(k => P[(i + k + n) % n]); return [0, 1].map(k => b[k] + f / 2 * (c[k] - a[k] + f * (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k] + f * (3 * (b[k] - c[k]) + d[k] - a[k])))); };
  const outline = deep => { const to = Ink.pack(6 * n + 1); for (let k = 0; k <= 6 * n; k++) { const [x, y] = at((k / 6 | 0) % n, k % 6 / 6); to.put(x, y, -0.5 * y - deep, 0, k < 6 * n); } return to; };
  return { on: new Map(), front: outline(0), back: outline(0.2) };
})();

// ---- every frame ----
function frame(now) {
  if (!live) return; requestAnimationFrame(frame); const dt = Math.min(0.05, (now - last) / 1000 || 0); last = now;
  work(); mine.clock.step(dt, tilt.held); tilt.step(dt); clockwork = (clockwork + dt / 11) % 1; world.frame(dt, tilt.yaw, tilt.pitch); menu?.step();
}
const jobs = []; function work() { const end = performance.now() + 3; while (jobs.length && performance.now() < end) { const r = jobs[0].it.next(); if (r.done) jobs.shift().then(r.value); } }      // leaves the rest of the frame to the page

// Typing "debug" anywhere brings up a menu of everything that can be tuned (tune.js), and a choice of view: without perspective, as the letters are
// solved, or with. Escape puts them away.
const debug = $('debug'), lens = $('lens'), look = v => { Ink.eye = +v; lens.querySelector(`[value="${v}"]`).checked = true; }; let typed = '', menu = null;
lens.addEventListener('change', e => look(e.target.value)); look('0'); addEventListener('input', e => { if (/debug$/i.test(e.target.value)) debug.hidden = false; });
addEventListener('keydown', e => { if (e.key === 'Escape' && !debug.hidden) { debug.hidden = true; menu?.open(false); look('0'); } if (e.key.length === 1) typed = (typed + e.key.toLowerCase()).slice(-5); if (typed === 'debug') { debug.hidden = false; typed = ''; } });

// The word at the end is part of the recording until someone types another, which is flown here and now, on its own.
let asked = 0, emoji = null;
async function write() {
  const turn = ++asked, text = $('say').value.trim().replace(/[\ufe0e\ufe0f\u200d]/g, ''); if (!text || !font) return;
  if (/[^\x20-\x7e]/.test(text)) { try { emoji ??= (await (await fetch('fonts/Emoji.json')).json()).glyphs; } catch { } if (turn !== asked) return; }      // only fetched when someone types one
  jobs.splice(0, jobs.length, { it: Sim.run(text, { ...font, glyphs: { ...emoji, ...font.glyphs } }), then: F => { if (F.n) { free(mine.show); mine.show = show(F); mine.clock.again(); } } });
}
let wait; $('say').addEventListener('input', () => { clearTimeout(wait); wait = setTimeout(write, 300); });

// The same words in ordinary type, where the simulation cannot run.
function plain(why) { live = false; delete root.dataset.live; if (why) $('why').textContent = why; if (location.hash) $(location.hash.slice(1))?.scrollIntoView(); }

async function begin() {
  const other = () => $('say').value.trim() !== 'hello';
  world = World.create(ink, { sheet: $('sheet'), text: $('type'), track: $('track'), clock: $('clock'), field: $('field'), pictures: {
    typed: other, hand: b => pictures.hand(ink, b),
    film: b => pictures.solve(ink, { x: b.x, y: b.y, scale: b.side, yaw: b.yaw, pitch: b.pitch, dy: b.dy }, calm ? 1 : clockwork, b.alpha),
    mine(b) { const S = mine.show, { t } = mine.clock; if (other() && S?.F.n) draw(S, ink, { x: b.x, y: b.y, dy: b.dy, scale: Math.min(b.width / S.F.width, b.tall / 1.9), yaw: b.yaw + lean(t), pitch: b.pitch, t, set: masses }); },
  } }); world.failed = () => plain('This page is a simulation, and it did not load. Here is what it says. Reload to try again.');
  $('type').addEventListener('pointerdown', e => { if (e.target.closest('.read')) e.stopPropagation(); }); $('field').addEventListener('pointerdown', e => e.stopPropagation());
  document.querySelector('.mark').addEventListener('click', e => { if (live && !(e.metaKey || e.ctrlKey || e.shiftKey)) { e.preventDefault(); history.replaceState(null, '', './'); world.again(); } });
  document.querySelector('a[href="#how"]').addEventListener('click', () => { if (live) world.how(true); }); if (location.hash === '#how') world.how();
  tilt = Tilt($('view'), { scrolls: true, back: World.SET.back });
  menu = Tune.create($('tune'), $('tuning'), { SET: World.SET, graphs: $('curve'), clocks: world.clocks, use(set) { world.tune(set); tilt.back = set.back ?? World.SET.back; masses = { ...Guise.SET, massChange: set.massChange ?? World.SET.massChange }; } }); if (menu.changed) debug.hidden = false; requestAnimationFrame(frame);
  const get = async f => { const r = await fetch(f); if (!r.ok) throw Error(f); return r.json(); }, [book, demo] = await Promise.all([get('fonts/EBGaramond.json'), get('demo.json')]);
  font = book; film = { ...demo.film, on: new Map() }; if (other()) write();
}
if (ink) begin().catch(console.warn); else plain();
globalThis.home = { find: t => world.find(t), get state() { return { live, world: world?.state, mine: mine.show?.F.n ?? 0, jobs: jobs.length, tilt: tilt?.yaw, tip: tilt?.pitch }; } };
}
