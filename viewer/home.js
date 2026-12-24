// The home page. With Asterize on, every line of ordinary text is found where the browser laid it out and drawn there by
// gravity, and scrolling drives the pictures. Full, the page is one recorded simulation instead (world.js). Off, it is
// plain type and the pictures sit in frames.
{
const $ = id => document.getElementById(id), root = document.documentElement, all = s => [...document.querySelectorAll(s)];
const { show, draw, where, fresh, free, Clock, lean, loner, clamp, smooth, mix, calm, SKY, REVEAL, FLAT } = Scene, START = -0.62, GONE = 1.95, PULL = '#a9e4ff';
const EM = [0.409, 0.3543, 0.5473, 0.4661, 0.5201, 0.4752, 0.4955, 0.5473];      // each font's x-height at 1px, in the order of data-face
const ink = Ink($('sky')), frameInk = { get it() { return this.made ??= Ink(document.createElement('canvas')); } };
let mode = root.dataset.mode, on = mode === 'on', fonts = null, film = null, H = innerHeight, W = root.clientWidth, last = 0, pace = 0, wasTop = 0, leaving = 0, top = null, world = null;

// ---- the pictures. box is where to draw, p how far through, 0 to 1 ----
const hero = { clock: Clock(true) }, mine = { clock: Clock(false) }; let job = null, single = null, tilts = [], clockwork = 0;
const turned = () => tilts.reduce((s, t) => s + t.yaw, 0), tipped = () => tilts.reduce((s, t) => s + t.pitch, 0), grabbed = () => tilts.some(t => t.held);
const fit = (S, box, tall = 0.3) => Math.min(box.w * 0.86 / S.F.width, box.h * tall);
const pictures = {
  side(ink, box, p, alpha = 1, t = hero.clock.t) {
    if (!hero.show) return; const l = lean(t), turn = 1.25 * smooth(0.1, 0.45, p) * (1 - smooth(0.62, 0.92, p));
    draw(hero.show, ink, { x: box.x + box.w / 2, y: box.y + box.h / 2, scale: fit(hero.show, box, 0.34) * mix(1, 0.8, l), yaw: turned() + l + turn, pitch: tipped() + 0.32 * l + 0.12 * turn, t, alpha });
  },
  gravity(ink, box, p, alpha = 1) {
    if (!single) return; const t = calm ? REVEAL : mix(-0.4, 1.03, clamp((p - 0.04) / 0.84)), scale = Math.min(box.w * 0.42, box.h * 0.7), { F } = single;
    draw(single, ink, { x: box.x + box.w / 2, y: box.y + box.h * 0.52, scale, yaw: 0.55 * (1 - smooth(-0.2, 0.75, t)), t, alpha, thick: 0.065, told: true, extra(base) {
      const to = Ink.pack(2 * F.n), pen = where(F, t, 0); for (let b = 1; b < F.n; b++) { const q = where(F, t, b), r2 = q.reduce((s, x, d) => s + (x - pen[d]) ** 2, 0.0025), size = Math.min(3.9, F.m[b] / r2 / 9); to.put(...q, 0, true, size); to.put(...pen, 0, false, size); }
      ink.draw(fresh(single, ink, 'pull', to), { ...base, ...FLAT, near: PULL, far: '#5f7fc4', width: Math.max(1.2, scale * 0.012), alpha: 0.8 * alpha * smooth(-0.35, 0, t) * (1 - smooth(1, 1.03, t)) });      // who is pulling, and how hard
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
  yours(ink, box, p, alpha = 1) {
    const S = mine.show; if (!S?.F.n) return; const t = mine.clock.t, l = lean(t); draw(S, ink, { x: box.x + box.w / 2, y: box.y + box.h / 2, scale: fit(S, box) * mix(1, 0.8, l), yaw: turned() + l, pitch: tipped() + 0.32 * l, t, alpha });
  },
};

// ---- the page's own words ----
let lines = [], crew = [], run = 0, stamped = 0; const pen = document.createElement('canvas').getContext('2d');
const swell = (x, y) => 14 * (Math.sin(x * 0.31 + y * 0.83) + Math.sin(x * 0.17 - y * 0.57 + 2) + 0.8 * Math.sin(x * 0.53 + y * 1.9 + 4)) / 1.7;      // as on the Read page: drift in depth, which the front view cannot show
function collect() {
  run++; lines.forEach(drop); lines = []; const range = document.createRange();
  for (const el of all('[data-a]')) {
    const box = el.getBoundingClientRect(), f = +(el.dataset.face ?? 0), walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT); let line = null, node;
    while (node = walk.nextNode()) {
      const own = node.parentElement; if (!own.getClientRects().length) continue;
      const css = getComputedStyle(own), size = parseFloat(css.fontSize), S = size * EM[f], link = own.closest('a') ? 1 : 0, block = own.closest('h2,p,li'); pen.font = `${size}px ${css.fontFamily}`;
      const m = pen.measureText('x'), rise = m.fontBoundingBoxAscent / (m.fontBoundingBoxAscent + m.fontBoundingBoxDescent); let x = null, i = 0;
      for (const c of node.data) {
        const from = i; i += c.length; if (/\s/.test(c)) { x = null; continue; } const g = fonts[f].glyphs[c]; if (!g) continue;
        if (x === null) {                                              // each word starts where the browser put it
          range.setStart(node, from); range.setEnd(node, i); const r = range.getBoundingClientRect(); if (!r.width) continue; x = r.left - box.left; const y = r.top - box.top + rise * r.height - 0.5 * S;
          if (!line || line.block !== block || Math.abs(line.y - y) > size * 0.5) lines.push(line = { el, block, y, S, letters: [], section: el.closest('section'), t: START });
        }
        line.letters.push({ f, c, x, link }); x += g.advance * S; line.end = x;
      }
    }
  }
  lines.forEach((l, i) => {
    const a = l.letters[0].x; l.x = (a + l.end) / 2; l.order = lines.filter(o => o.block === l.block).indexOf(l); const wide = (l.end - a) / l.S;
    l.letters = l.letters.map(k => { const x = (k.x - l.x) / l.S; return { ...k, x, y: -0.5, phase: i * 0.32 + x * 0.11, deep: swell(x, i * 3) }; }); l.field = { n: Math.round(clamp(wide * 0.8, 8, 60)), radius: Math.max(6, wide / 2), height: 3, seed: i };
    crew[i % crew.length].postMessage({ id: i, run, letters: l.letters, field: l.field });
  });
}
function hire() {
  const slim = fonts.map(f => ({ softening: 0.05, glyphs: Object.fromEntries(Object.entries(f.glyphs).map(([c, g]) => [c, { pens: g.pens, q: g.q, v: g.v, m: g.m }])) }));
  crew = Array.from({ length: clamp((navigator.hardwareConcurrency || 4) - 2, 1, 5) }, () => { const w = new Worker('lines-worker.js'); w.onmessage = ({ data: d }) => { if (d.run === run) { hang(lines[d.id], d); lines[d.id].full = true; } }; w.postMessage({ fonts: slim }); return w; });
}
function hang(l, d) { drop(l); l.trail = ink.strip(d.trail, d.trail.byteLength / 20); l.at = Lines.offsets(d.pens); if (d.dust) { l.dust = ink.strip(d.dust, d.dust.byteLength / 20); l.dustAt = Lines.offsets(d.specks); } }
function drop(l) { for (const k of ['trail', 'dust']) if (l[k]) { ink.free(l[k]); l[k] = null; } }
function aim(l, y, r, end) {                                             // the moment a line is heading for. r: its section on screen
  if (calm) return REVEAL; if (leaving) return GONE; const a = -r.top - behind(), arrive = f => mix(START, REVEAL, 1 - (1 - clamp(f)) ** 1.4), leave = f => mix(REVEAL, GONE, clamp(f) ** 1.4), late = 0.05 * Math.min(4, l.order);
  if (l.section.id === 'hero') return a > 0.02 * H ? leave(a / (0.35 * H)) : hero.ready ? REVEAL : START;
  if (l.section.classList.contains('scene')) { const out = a - (r.height - H); return out > 0 ? leave(out / (0.42 * H) + late) : arrive((a + 0.62 * H) / (0.5 * H) - late); }
  const into = 1 - 0.16 * smooth(0, 0.3 * H, end), u = y / H; return u > into ? arrive(1 - (u - into) / (1.03 - into)) : u < 0.13 ? leave((0.13 - u) / 0.15) : REVEAL;
}
// What is drawn follows the scroll a few hundredths of a second behind, which evens out the steps a wheel or trackpad moves in.
const behind = () => (top ?? scrollY) - scrollY;
function lag(sec, r) { const d = -behind(); if (!sec.classList.contains('scene')) return d; const pin = y => y + clamp(-y, 0, r.height - H); return pin(r.top + d) - pin(r.top); }      // a pinned picture stays put while its section moves
function words(dt, now) {
  stamped = 0; const boxes = new Map(), box = e => { if (!boxes.has(e)) boxes.set(e, e.getBoundingClientRect()); return boxes.get(e); }, end = root.scrollHeight - H - scrollY - behind();
  for (const l of lines) {
    if (!leaving) { const r = box(l.el); l.sx = r.left + l.x; l.sy = r.top + l.y + lag(l.section, box(l.section)); } const y = l.sy; if (y < -l.S * 3 || y > H + l.S * 3) { l.seen = false; continue; }
    const goal = aim(l, y, box(l.section), end); if (!l.seen) l.t = calm ? REVEAL : goal > REVEAL ? GONE : START; l.seen = true;
    if (!l.trail && stamped++) continue;                                  // one a frame, or scrolling would catch
    if (!l.trail) hang(l, Lines.stamp(l.letters.map(k => ({ ...k, g: fonts[k.f].glyphs[k.c] })), fonts[0])); if (!l.full) l.t = Math.max(l.t, 0);      // no flight yet: write it without the gathering
    const gap = goal - l.t; l.t += Math.sign(gap) * Math.min(Math.abs(gap), dt * Math.max(0.03, Math.min(0.8 + 9 * Math.abs(pace), Math.abs(gap) * (5 + 12 * Math.abs(pace)))));
    const t = l.t, look = Guise.at(t, Math.max(1.2, l.S * 0.15)), base = { t, x: l.sx, y, scale: l.S, range: 3.6 + 26 * Math.max(0, -t, t - 1) }, cut = (t, x) => clamp(Math.floor((t + Lines.BEFORE) * Lines.PER / Lines.SLICE) + x, 0, Lines.TOTAL);
    const part = (strip, at, style) => { const p = cut(t - style.life - style.fade, 0), q = cut(t, 1); if (q > p) ink.draw(strip, { ...base, ...style, from: at[p], count: at[q] - at[p] }); }, shy = l.section.id === 'hero' ? smooth(-0.6, 0.6, t) : 1;
    if (l.dust) part(l.dust, l.dustAt, { ...look.mass, alpha: look.mass.alpha * shy }); part(l.trail, l.at, { ...look.pen, alpha: look.pen.alpha * shy });
  }
}

// ---- every frame ----
const scenes = all('.scene'), closing = $('yours'), plates = all('.plate').map(cv => ({ cv, cx: cv.getContext('2d'), name: cv.closest('section').dataset.figure, clock: 0 }));
const near = yes => { if (yes && !mine.near) mine.clock.again(); mine.near = yes; };      // start from the beginning when it comes into view
const LOOP = { side: 11, gravity: 9, solve: 11, yours: 1 };
function playing(dt) { hero.clock.step(dt, grabbed()); mine.clock.step(dt, grabbed()); if (hero.clock.settled) hero.ready ||= (hero.wait = (hero.wait ?? 0) + dt) > 1.2; }
function sky(dt, now) {
  ink.begin(SKY); const r = scenes.map(s => { const r = s.getBoundingClientRect(); return { top: r.top - behind(), height: r.height }; });
  if (!leaving) {
    const a = -r[0].top, out = a - (r[0].height - H), up = smooth(-H, -0.25 * H, a), gone = clamp(out / (0.55 * H));
    if (gone < 1) pictures.side(ink, { x: 0, y: mix(0, -0.17 * H, up), w: W, h: H }, a / (r[0].height - H), 1 - smooth(0.55, 1, gone), out > 0 ? mix(REVEAL, GONE, gone ** 1.3) : undefined);
    for (const i of [1, 2]) { const a = -r[i].top, out = a - (r[i].height - H), alpha = smooth(-0.5 * H, -0.08 * H, a) * (1 - smooth(0.02 * H, 0.5 * H, out)); if (alpha > 0.01) pictures[scenes[i].dataset.figure](ink, { x: 0, y: H * 0.05, w: W, h: H * 0.58 }, clamp(a / (r[i].height - H)), alpha); }
    const b = closing.getBoundingClientRect().top - behind(); near(b < 0.75 * H); if (b < H) pictures.yours(ink, { x: 0, y: b + H * 0.04, w: W, h: H * 0.54 }, 0, smooth(H, 0.3 * H, b));
  } else pictures.side(ink, { x: 0, y: 0, w: W, h: H }, 0, scrollY < H ? 1 : 0, mix(REVEAL, GONE, smooth(leaving, leaving + 700, now)));
  words(dt, now);
}
function frames(dt) {
  near(closing.getBoundingClientRect().top < 0.75 * H);
  for (const p of plates) {
    const r = p.cv.getBoundingClientRect(); if (r.bottom < 0 || r.top > innerHeight || !r.width) continue; const dpr = Math.min(2, devicePixelRatio || 1), w = Math.round(r.width * dpr), h = Math.round(r.height * dpr); if (p.cv.width !== w || p.cv.height !== h) { p.cv.width = w; p.cv.height = h; }
    if (!grabbed()) p.clock = (p.clock + dt / LOOP[p.name]) % 1; const g = frameInk.it; g.begin(SKY, { width: r.width, height: r.height }); pictures[p.name](g, { x: 0, y: 0, w: r.width, h: r.height }, calm ? 1 : p.clock); p.cx.drawImage(g.canvas, 0, 0, w, h);
  }
}
function frame(now) {
  requestAnimationFrame(frame); const dt = Math.min(0.05, (now - last) / 1000 || 0); last = now; H = innerHeight; W = root.clientWidth;
  top = top === null || calm ? scrollY : scrollY + (top - scrollY) * Math.exp(-dt / 0.07); if (Math.abs(top - scrollY) < 0.05) top = scrollY;
  pace += ((top - wasTop) / H / Math.max(dt, 0.008) - pace) * Math.min(1, dt * 8); wasTop = top; work(); playing(dt); tilts.forEach(t => t.step(dt)); clockwork = (clockwork + dt / LOOP.solve) % 1;
  if (leaving && now > leaving + 750) { leaving = 0; lines.forEach(l => { l.seen = false; }); } if (mode === 'full') return world.frame(dt, turned(), tipped()); if (on || leaving) sky(dt, now); if (!on) frames(dt);
}
const jobs = []; function fly(text, then, font = fonts[0]) { jobs.push({ it: Sim.run(text, font), then }); }
function work() { const end = performance.now() + (hero.show || mode === 'full' ? 3 : 12);      // once there is something to watch, leave the frame to it
  while (jobs.length && performance.now() < end) { const r = jobs[0].it.next(); if (r.done) jobs.shift().then(r.value); } }

// ---- the switch ----
const dials = all('#mode input'), mark = v => dials.forEach(d => { d.checked = d.value === v; }), heads = () => all('main>section').map(s => ({ s, y: world.data?.lines.find(l => l.text === s.querySelector('h1,h2').textContent || s.querySelector('h1,h2').textContent.startsWith(l.text + ' '))?.y ?? 0 }));
function set(v) {
  if (v === mode) return; const from = mode, here = from === 'full' && !world.data ? $('hero') : from === 'full' ? heads().findLast(h => h.y <= (world.where().y ?? 0) + 1)?.s ?? $('hero') : all('main>section').findLast(s => s.getBoundingClientRect().top < H * 0.5) ?? $('hero'), first = here.id === 'hero';
  if (on && v === 'off') leaving = performance.now(); mode = v; on = v === 'on'; root.dataset.mode = v; mark(v); try { localStorage.setItem('asterize-mode', v); } catch { }
  if (v === 'full') { leaving = 0; world.measure(true); if (first) { world.again(); scrollTo({ top: 0, behavior: 'instant' }); } else world.seek(heads().find(h => h.s === here).y + 9); }
  else scrollTo({ top: first ? 0 : here.getBoundingClientRect().top + scrollY + (on ? 0 : 1), behavior: 'instant' });
  top = null; wasTop = scrollY; pace = 0; if (on) { leaving = 0; if (fonts) collect(); hero.clock.again(); hero.ready = false; hero.wait = 0; }
}
mark(mode); dials.forEach(d => d.addEventListener('change', () => set(d.value))); $('on').onclick = () => { set('full'); scrollTo({ top: 0, behavior: 'instant' }); };
// Typing "debug" anywhere brings up a choice of view: without perspective, as the letters are solved, or with. Escape puts it away.
const lens = $('lens'), look = v => { Ink.eye = +v; lens.querySelector(`[value="${v}"]`).checked = true; }; let typed = '';
lens.addEventListener('change', e => look(e.target.value)); look('0'); addEventListener('input', e => { if (/debug$/i.test(e.target.value)) lens.hidden = false; });
addEventListener('keydown', e => { if (e.key === 'Escape' && !lens.hidden) { lens.hidden = true; look('0'); } if (e.key.length === 1) typed = (typed + e.key.toLowerCase()).slice(-5); if (typed === 'debug') { lens.hidden = false; typed = ''; } });
let asked = 0, emoji = null;
async function write() {
  const mark = ++asked, text = $('words').value.trim().replace(/[\ufe0e\ufe0f\u200d]/g, ''); if (!text) return;
  if (/[^\x20-\x7e]/.test(text)) { try { emoji ??= (await (await fetch('fonts/Emoji.json')).json()).glyphs; } catch { } if (mark !== asked) return; }      // only fetched when someone types one
  jobs.splice(0, jobs.length, ...jobs.filter(j => j.keep)); fly(text, F => {
    $('lacks').hidden = !F.missing.length; $('lacks').textContent = `No asterized shape for ${F.missing.join(' ')} yet.`; if (F.n) { free(mine.show); mine.show = show(F); mine.clock.again(); }
  }, { ...fonts[0], glyphs: { ...emoji, ...fonts[0].glyphs } });
}
let wait; for (const [a, b] of [['words', 'say'], ['say', 'words']]) $(a).addEventListener('input', () => { $(b).value = $(a).value; clearTimeout(wait); wait = setTimeout(write, 300); });
let size = [W, H], settle; addEventListener('resize', () => { clearTimeout(settle); settle = setTimeout(() => { if (on && (Math.abs(W - size[0]) > 2 || Math.abs(H - size[1]) > 130)) collect(); size = [W, H]; }, 180); });

async function begin() {
  if (!ink) throw Error('no WebGL 2');
  world = World.create(ink, { root, sheet: $('sheet'), text: $('type'), track: $('track'), clock: $('clock'), field: $('field'), pictures: {
    film: b => pictures.solve(ink, { x: b.x, y: b.y, w: 0, h: 0, scale: b.side, yaw: b.yaw, pitch: b.pitch, dy: b.dy }, calm ? 1 : clockwork, b.alpha),
    typed: () => $('say').value.trim() !== 'hello',                       // the word in the recording. Any other is flown here and now, on its own
    mine(b) { near(true); const S = mine.show; if (this.typed() && S?.F.n) draw(S, ink, { x: b.x, y: b.y, dy: b.dy, scale: Math.min(b.width / S.F.width, b.tall / 1.9), yaw: b.yaw + lean(mine.clock.t), pitch: b.pitch, t: mine.clock.t }); },
  } }); world.failed = () => { if (mode === 'full') set('on'); }; $('type').addEventListener('pointerdown', e => { if (e.target.closest('.read')) e.stopPropagation(); }); $('field').addEventListener('pointerdown', e => e.stopPropagation());
  tilts = all('[data-drag]').map(e => Tilt(e, { scrolls: true })); requestAnimationFrame(frame);
  const get = async f => { const r = await fetch(f); if (!r.ok) throw Error(f); return r.json(); }, [book, demo] = await Promise.all([get('fonts/EBGaramond.json'), get('demo.json')]);
  fonts = [book, ...demo.fonts]; film = { ...demo.film, on: new Map() }; hire();
  fly('asterization', F => { hero.show = show(F); hero.clock.again(); }); jobs[0].keep = true;
  jobs.push({ keep: true, it: Sim.flight([loner(film)], book, { before: 0.6, after: 0.3, soft: 0.05 }), then: F => { single = show({ ...F, width: film.advance }); } }); write();
  await Promise.race([Promise.all(['EB Garamond', 'Caveat', 'Grenze Gotisch', 'Oxanium', 'Pacifico', 'Space Mono'].map(f => document.fonts.load(`40px "${f}"`))), new Promise(r => setTimeout(r, 2500))]).catch(() => {}); if (on) collect();
}
begin().catch(e => { console.warn(e); mode = root.dataset.mode = 'off'; root.dataset.plain = ''; on = false; mark('off'); $('mode').disabled = true; $('on').hidden = true; document.querySelector('.switch legend').textContent = 'Asterize needs WebGL 2'; });
globalThis.home = { set, get state() { return { mode, on, world: world?.state, lines: lines.length, full: lines.filter(l => l.full).length, seen: lines.filter(l => l.seen).length, read: lines.filter(l => l.seen && Math.abs(l.t - REVEAL) < 0.02).length, hero: hero.clock.t, shown: !!hero.show, single: !!single, mine: mine.show?.F.n ?? 0, jobs: jobs.length, tilt: turned(), tip: tipped() }; } };
}
