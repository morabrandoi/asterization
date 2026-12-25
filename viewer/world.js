// The whole home page as one recorded simulation (see tools/world.mjs). Scrolling pans down the page and moves its time.
// Nothing here steers anything: every body is drawn where the simulation had it at that moment.
globalThis.World = (() => {
const { clamp, smooth, mix, calm, SKY, FLAT } = Scene, SPAN = 4, CUT = 3, INK = 2, PULL = '#a9e4ff', LINE = 0.74;      // LINE: how far down the window a line is finished
const spline = (a, b, c, d, f) => b + f / 2 * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)));

async function load(shape) {
  const r = await fetch(`world-${shape}.bin`); if (!r.ok) throw Error(`world-${shape}`);
  return parse(new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()));
}
function parse(raw) {                                     // see tools/pack.mjs
  const size = new DataView(raw.buffer).getUint32(0, true), P = JSON.parse(new TextDecoder().decode(raw.subarray(4, 4 + size)));
  const at = []; P.sizes.reduce((o, n) => { at.push(o); return o + n; }, 4 + size);
  const get = s => { let u = 0, f = 1, b; do { b = raw[at[s]++]; u += (b & 127) * f; f *= 128; } while (b > 127); return u % 2 ? -(u + 1) / 2 : u / 2; }, [GRAIN, DEEP, FINE] = P.grain;
  const path = (s, n, unit) => { const out = new Float32Array(n); let a = 0, d = 0; for (let i = 0; i < n; i++) { const x = get(s); if (!i) a = x; else { d = i < 2 ? x : d + x; a += d; } out[i] = a / unit; } return out; };
  const track = () => { const runs = []; let last = 0; for (let n = get(0); n--;) { const from = last + get(0), count = get(0); last = from + count; runs.push({ from, count, x: path(1, count, GRAIN), y: path(2, count, GRAIN), z: path(3, count, DEEP) }); } return runs; };
  for (const l of P.lines) {
    const fine = FINE / Math.min(8, Math.max(1, l.z)), n = l.steps + 1; l.ink = []; l.pen = []; l.mass = [];
    for (let i = 0; i < l.pens; i++) { l.pen.push(track()); l.ink.push({ x: path(4, n, fine), y: path(5, n, fine), z: path(6, n, fine / 4) }); } for (let i = 0; i < l.heavy; i++) l.mass.push(track());
  }
  P.loose = Array.from({ length: P.loose }, track); return P;
}
// A set of bodies as one strip of points, sorted by stretches of time so that only the present one is drawn.
function specks(ink, bodies, P, big = () => 1) {
  const S = Math.ceil(P.T / P.key / SPAN), bins = Array.from({ length: S }, () => []); let n = 0;
  bodies.forEach((runs, b) => { for (const r of runs) for (let s = Math.floor(r.from / SPAN); s * SPAN < r.from + r.count - 1; s++) { const a = Math.max(r.from, s * SPAN), z = Math.min(r.from + r.count - 1, (s + 1) * SPAN); if (z > a) { bins[s].push(r, a, z, b); n += (z - a) * CUT + 1; } } });
  if (!n) return null; const to = Ink.pack(n), from = [0], v = (r, d, i, f) => { const q = r[d], c = r.count - 1; return spline(i ? q[i - 1] : 2 * q[0] - q[1], q[i], q[i + 1], i + 2 > c ? 2 * q[c] - q[c - 1] : q[i + 2], f); };
  for (const bin of bins) { for (let e = 0; e < bin.length; e += 4) { const r = bin[e], a = bin[e + 1], z = bin[e + 2], w = big(bin[e + 3]); for (let k = 0; k <= (z - a) * CUT; k++) { const i = Math.min(z - 1, a + (k / CUT | 0)), f = a + k / CUT - i; to.put(v(r, 'x', i - r.from, f), v(r, 'y', i - r.from, f), v(r, 'z', i - r.from, f), (i + f) * P.key, k < (z - a) * CUT, w); } } from.push(to.count); }
  const strip = ink.strip(to.buffer, to.count), cut = (t, up) => clamp(Math.floor(t / P.key / SPAN) + up, 0, S);
  return { strip, draw(base, style) { const a = from[cut(style.t - style.life - style.fade, 0)], b = from[cut(style.t, 1)]; if (b - a > 1 && style.alpha > 0.01) ink.draw(strip, { ...base, ...style, from: a, count: b - a }); } };
}
function writing(ink, l) {
  const n = l.steps, to = Ink.pack(l.pens * (n * INK + 1)), blue = new Set(l.blue);
  l.ink.forEach((p, b) => { const v = (d, i, f) => { const q = p[d]; return spline(i ? q[i - 1] : 2 * q[0] - q[1], q[i], q[i + 1], i + 2 > n ? 2 * q[n] - q[n - 1] : q[i + 2], f); }; for (let k = 0; k <= n * INK; k++) { const i = Math.min(n - 1, k / INK | 0), f = k / INK - i; to.put(v('x', i, f), v('y', i, f), v('z', i, f), l.from + (i + f) / n * l.tau, k < n * INK, 1, blue.has(b) ? 1 : 0); } });
  return ink.strip(to.buffer, to.count);
}
const spot = (l, list, b, t, key) => { for (const r of list[b]) { const s = t / key - r.from; if (s >= 0 && s <= r.count - 1) { const i = Math.min(r.count - 2, s | 0), f = s - i, v = q => spline(i ? q[i - 1] : 2 * q[0] - q[1], q[i], q[i + 1], i + 2 >= r.count ? 2 * q[i + 1] - q[i] : q[i + 2], f); return [v(r.x), v(r.y), v(r.z)]; } } return null; };

// ---- the real text, see-through, on top of the drawing: it can be selected, copied, followed and read aloud ----
const FACE = ['EB Garamond', 'Caveat', 'DejaVu Sans', 'Grenze Gotisch', 'Oxanium', 'Pacifico', 'Space Mono', ''], EM = [0.409, 0.3543, 0.5473, 0.4661, 0.5201, 0.4752, 0.4955, 0.5473];
function type(P, sheet) {
  sheet.replaceChildren(); const pen = document.createElement('canvas').getContext('2d'), blocks = []; let list = null;
  for (const l of P.lines) {
    if (l.tag === 'i') continue; const last = blocks.at(-1); if (l.block !== undefined && last?.block === l.block) { last.el.append(document.createElement('br'), words(l)); last.lines.push(l); continue; }
    const el = document.createElement(l.tag), size = l.z / EM[l.face], font = FACE[l.face] ? `"${FACE[l.face]}", ${l.face ? 'sans-serif' : 'serif'}` : 'sans-serif'; pen.font = `100px ${font}`; const m = pen.measureText('x'), up = m.fontBoundingBoxAscent / 100, down = m.fontBoundingBoxDescent / 100;
    const next = P.lines.find(k => k !== l && k.block === l.block && l.block !== undefined), pitch = next ? next.y - l.y : size * (up + down), top = l.y - ((pitch - size * (up + down)) / 2 + size * up - l.z / 2);      // the middle of the small letters sits at y
    el.style.cssText = `left:calc(var(--u)*${l.x + P.W / 2});top:calc(var(--u)*${top});font:400 calc(var(--u)*${size})/calc(var(--u)*${pitch}) ${font}`; el.append(words(l)); if (l.tag === 'li') { if (!list) { list = document.createElement('ul'); sheet.append(list); } list.append(el); } else sheet.append(el); blocks.push({ el, block: l.block ?? null, lines: [l] });
  }
  function words(l) { const out = document.createDocumentFragment(); let at = 0; for (const k of l.links) { out.append(l.text.slice(at, k.from)); const a = document.createElement('a'); a.href = k.href; a.textContent = l.text.slice(k.from, k.to); out.append(a); at = k.to; } out.append(l.text.slice(at)); return out; }
  return blocks;
}

// ---- scroll to time ----
// The page stands still at each stop while time goes on, and moves down between them. EASE: how much of a window's height it takes to get up to speed or slow down.
const EASE = 0.15;
function route(P, H, unit) {                              // H: the window's height, in units
  const when = Y => P.first + 0.3 + P.rate * Math.max(0, Y - 10) + P.holds.reduce((s, h) => s + (h.y < Y ? h.time : 0), 0), legs = []; let y = (1 - LINE - 0.02) * H, t = 0, px = 0; const start = when(Math.min(y, P.holds[0]?.y ?? y));
  const go = (to, until, long, hold) => { if (long > 0) legs.push({ px, long, y0: y, y1: to, t0: t, t1: until, hold }); px += Math.max(0, long); y = to; t = until; };
  const [stop] = P.holds; go(y, start, start * (stop ? stop.screens / stop.time : 0.25) * H * unit, { opening: true }); const open = px;      // from t = 0 until the title is up, at the pace of the stop it leads into
  for (const h of P.holds) { if (h.y > y) go(h.y, when(h.y), (h.y - y) * unit); go(y, when(y + 1e-6), h.screens * H * unit, h); } go(Math.max(y, P.end), when(P.end), (P.end - y) * unit);
  const at = s => {                                       // the average over a stretch around s turns every sudden change of pace into a steady one
    s = clamp(s, 0, px); const l = legs.find(l => s < l.px + l.long) ?? legs.at(-1), f = clamp((s - l.px) / l.long), w = Math.min(EASE * H * unit, s, px - s); let y = 0, t = 0;
    if (w < 1e-3) { y = mix(l.y0, l.y1, f); t = mix(l.t0, l.t1, f); } else for (const l of legs) { const a = Math.max(s - w, l.px), b = Math.min(s + w, l.px + l.long); if (b > a) { const f = ((a + b) / 2 - l.px) / l.long, part = (b - a) / (2 * w); y += part * mix(l.y0, l.y1, f); t += part * mix(l.t0, l.t1, f); } }
    return { y, t, hold: l.hold, f };
  }, turn = P.holds.find(h => h.turn);
  return { length: px, start, open, turn: turn ? when(turn.y) : Infinity, at, find(t) { let a = 0, b = px; for (let i = 0; i < 40; i++) { const m = (a + b) / 2; at(m).t < t ? a = m : b = m; } return b; }, back(y) { const l = legs.find(l => !l.hold && y <= l.y1) ?? legs.at(-1); return l.px + l.long * clamp((y - l.y0) / (l.y1 - l.y0 || 1)); } };
}
// At the stop after the title a hand shows that the page can be dragged: it taps, drags the page aside and lets go. As the page swings back the title
// starts to go, slowly at first and at full speed a second later. All in time since the page stopped there.
const GO = 2.94, pull = s => -0.65 * smooth(0.38, 1.9, s), sway = s => pull(s) * (1 - smooth(GO, 4.5, s)), going = s => 0.85 * (s < GO ? 0 : s < GO + 1 ? (s - GO) ** 2 / 2 : s - GO - 0.5);

// ink: the shared canvas. sheet: holds the text. pictures: { film(box), mine(box), hand(box) }, the three things that are not part of the simulation.
function create(ink, { sheet, text, track, clock, field, pictures }) {
  let P = null, shape = '', blocks = [], way = null, unit = 1, W = 1, H = 1, seen = 0, eased = null, now = {}, asking = null, playing = true, played = 0, put = 0; const cache = {}, touch = matchMedia('(pointer: coarse)').matches;
  const fits = w => w < 760 ? 'tall' : 'wide';
  async function pick(name) {
    const d = await (cache[name] ??= load(name).then(P => { for (const l of P.lines) { l.trail = writing(ink, l); l.pens3 = specks(ink, l.pen, P); const big = l.z > 3; l.mass3 = specks(ink, l.mass, P, big ? b => clamp(1.3 - 0.028 * b, 0.8, 1.3) : undefined); } P.dust = specks(ink, P.loose, P); return P; })); if (name !== asking) return; P = d; shape = name; blocks = type(P, text); measure(true);
  }
  function measure(force) {
    const w = document.documentElement.clientWidth, h = innerHeight; if (fits(w) !== asking) { const name = asking = fits(w); pick(name).catch(e => { console.warn(e); delete cache[name]; if (asking === name) { asking = null; api.failed?.(e); } }); } if (!P || (!force && w === W && h === seen)) return; seen = h;
    if (!force && w === W && touch && Math.abs(h - H) < 130) { track.style.height = `${way.length + h}px`; return; }      // a phone's address bar coming or going
    const was = way && now.t; W = w; H = h; unit = Math.min(W / P.W, shape === 'wide' ? 15 : 17); way = route(P, H / unit, unit); track.style.height = `${way.length + H}px`; sheet.style.setProperty('--u', `${unit}px`); sheet.style.width = `${P.W * unit}px`; sheet.style.left = `${(W - P.W * unit) / 2}px`;
    field.style.cssText = `left:calc(var(--u)*${P.input.x + P.W / 2});top:calc(var(--u)*${P.input.y} - 34px)`; if (was && !force && !playing) scrollTo({ top: way.find(was), behavior: 'instant' }); eased = null;
  }
  // The opening scrolls by itself, a second a second, and slows to a stop over the last one. Any scrolling takes over from there.
  const again = () => { playing = true; played = put = 0; eased = null; scrollTo({ top: 0, behavior: 'instant' }); }, take = () => { playing = false; };
  function play(dt) {
    if (Math.abs(scrollY - put) > 2) return take(); const left = way.start - played; played = calm || left < 1e-3 ? way.start : played + dt * Math.min(1, Math.sqrt(left)); if (played === way.start) take();
    eased = way.open * played / way.start; scrollTo({ top: eased, behavior: 'instant' }); put = scrollY;
  }
  let finger = null; addEventListener('wheel', e => { if (e.deltaY && !e.ctrlKey) take(); }, { passive: true }); addEventListener('keydown', e => { if ([' ', 'ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End'].includes(e.key)) take(); });
  addEventListener('touchstart', e => { finger = e.touches[0]; }, { passive: true }); addEventListener('touchmove', e => { const n = e.touches[0], up = Math.abs(n.clientY - finger.clientY); if (up > 6 && up > Math.abs(n.clientX - finger.clientX)) take(); }, { passive: true });
  function frame(dt, yaw, pitch) {
    measure(); ink.begin(SKY); if (!P) return; if (playing) play(dt); const s = clamp(scrollY, 0, way.length); if (!playing) eased = eased === null || calm ? s : s + (eased - s) * Math.exp(-dt / 0.07); if (Math.abs(eased - s) < 0.05) eased = s;
    const goal = way.at(eased), { t } = goal, h = H / unit, top = goal.y - LINE * h, turn = calm ? 0 : sway(t - way.turn); now = { ...goal, top };
    sheet.style.transform = `translate3d(0,${-top * unit}px,0)`; clock.textContent = `t = ${t.toFixed(1)} s`;
    const place = y => ({ x: W / 2, y: H / 2, dy: H / 2 - y }), base = { ...place(-top * unit), scale: unit, yaw: yaw + turn, pitch }, straight = 1 - smooth(0, 0.02, Math.hypot(base.yaw, pitch)), far = Guise.at(-9, 1);
    P.dust?.draw({ ...base, range: 100 }, { ...far.mass, t });
    for (const l of P.lines) {
      const own = (t - l.from) / l.tau, wide = Math.max(1.3, l.z * unit * (l.z > 3 ? 0.095 : 0.15)), look = Guise.at(own > 1 ? 1.12 + 2.2 * (own - 1) : own, wide), big = l.z > 3, b = { ...base, range: l.wave }, typed = l.id === P.mine && pictures.typed(), here = (l.y - top) * unit;
      l.mass3?.draw(b, { ...look.mass, t, width: look.mass.width * (big ? mix(1, 2.6, look.apart) : 1), alpha: look.mass.alpha * (big ? mix(1, 1.7, look.apart) : 1) }); if (own < 0 || own > 1) l.pens3?.draw(b, { ...look.pen, life: far.pen.life, width: Math.min(look.pen.width, 5), t });
      const gone = clamp(Math.max((0.13 * H - here - 0.5 * l.z * unit * (big ? 1 : 0)) / (0.15 * H), l.id === P.hero ? going(t - way.turn) : 0)); l.read = own > 0.96 && gone < 0.5 && here < H;
      if (own > 0 && gone < 1 && here < H + 2 * l.z * unit && !typed) ink.draw(l.trail, { ...b, ...(own > 1 ? Guise.at(1.1, wide) : look).pen, t: Math.min(t, l.end), life: gone ? mix(l.tau, 0, gone) : 1.1 * l.tau, fade: 0.08 * l.tau, alpha: 1 - smooth(0.6, 1, gone) });
      if (l.m && own > -0.04 && own < 1.1) pulling(l, b, t, own);
    }
    const film = (P.film.y - top) * unit, side = P.film.z * unit; if (film > -side && film < H + side) pictures.film({ ...place(film), side, yaw: base.yaw, pitch, alpha: smooth(H + side * 0.4, H - side * 0.6, film) });
    const m = P.lines[P.mine], y = (m.y - top) * unit; if (y < H + 200) pictures.mine({ ...place(y), width: (P.W - 8) * unit, tall: 1.9 * m.z * unit, yaw: base.yaw, pitch });
    const past = t - way.turn; if (past > -0.25 && past < 3.5 && !calm) { const far = a => Math.atanh(a / 1.5) * 1.5 / 2.6 * Math.min(W, 700), long = far(-0.65); pictures.hand({ x: W / 2 - long / 2, y: 0.8 * H, size: clamp(0.076 * H, 38, 70), long, at: far(pull(past)), down: smooth(0.08, 0.34, past) * (1 - smooth(GO - 0.1, GO + 0.2, past)), ring: (past - 0.3) / 0.7, alpha: smooth(-0.25, 0.1, past) * (1 - smooth(GO + 0.05, 3.5, past)) * (1 - smooth(0.02, 0.2, Math.hypot(yaw, pitch))) }); }      // it moves as far as a real drag has to for the same turn (see Tilt in ink.js)
    for (const k of blocks) { const on = straight > 0.5 && k.lines.some(l => l.read); if (on !== k.on) k.el.classList.toggle('read', k.on = on); } const ready = smooth(P.input.y - 0.26 * h, P.input.y + 1, goal.y); field.style.opacity = ready * straight; field.inert = ready < 0.5;
  }
  let lines = null, dots = null;
  function pulling(l, base, t, own) {                      // the one big letter: every mass, and how hard each is pulling
    const s = clamp(own, 0, 1) * l.steps, i = Math.min(l.steps - 1, s | 0), f = s - i, pen = own < 0 ? spot(l, l.pen, 0, t, P.key) : ['x', 'y', 'z'].map(d => mix(l.ink[0][d][i], l.ink[0][d][i + 1], f)), show = smooth(-0.04, 0.05, own) * (1 - smooth(1, 1.02, own)); if (!pen) return;
    const a = Ink.pack(2 * l.heavy), b = Ink.pack(2 * l.heavy + 2); for (let k = 0; k < l.heavy; k++) { const q = spot(l, l.mass, k, t, P.key); if (!q) continue; const r2 = q.reduce((n, x, d) => n + ((x - pen[d]) / l.z) ** 2, 0.0025), hard = Math.min(3.9, l.m[k] / r2 / 9); a.put(...q, 0, true, hard); a.put(...pen, 0, false, hard); const size = 0.5 + 0.25 * Math.log1p(l.m[k]); b.put(...q, 0, true, size); b.put(...q, 0, false, size); }
    if (!a.count) return; lines = ink.strip(a.buffer, a.count, lines ?? {}); dots = ink.strip(b.buffer, b.count, dots ?? {}); const px = l.z * unit; ink.draw(lines, { ...base, ...FLAT, near: PULL, far: '#5f7fc4', width: Math.max(1.2, px * 0.012), alpha: 0.8 * show }); ink.draw(dots, { ...base, ...FLAT, near: '#a08fa8', far: '#85758e', width: Math.max(6, px * 0.06), alpha: 0.95 * (1 - smooth(1, 1.1, own)) });
  }
  sheet.addEventListener('copy', e => { const s = String(getSelection()).replace(/([^\n])\n(?!\n)/g, '$1 '); if (s) { e.clipboardData.setData('text/plain', s); e.preventDefault(); } });      // lines of one paragraph copy as a paragraph
  const api = { frame, measure, again, seek(y) { take(); if (way) scrollTo({ top: way.back(y), behavior: 'instant' }); }, where: () => now, find: t => way.find(t), get state() { return { ready: !!P, shape, arrived: !!P && !playing, ...now, bodies: P?.bodies, read: P?.lines.filter(l => l.read).length, length: way?.length, open: way?.open }; }, get data() { return P; } };
  return api;
}
return { create, parse, route };
})();
