// The whole home page as one recorded simulation (see tools/world.mjs). Scrolling pans down the page and moves its time.
// Nothing here steers anything: every body is drawn where the simulation had it at that moment. A line of type has a clock of its own while
// its letters are on their own, from when its writing starts (see pace.js), and all its bodies are drawn by that clock, before that too, where it runs with everybody's.
globalThis.World = (() => {
const { clamp, smooth, mix, calm, SKY, FLAT } = Scene, SPAN = 0.4, CUT = 3, PULL = '#a9e4ff', LINE = 0.74;      // LINE: how far down the window a line is finished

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
    const F = FINE / Math.min(8, Math.max(1, l.z)), own = (n, a, b) => ({ n, x: path(4, n + 1, a), y: path(5, n + 1, a), z: path(6, n + 1, b) }), body = (fine, a, b) => knots(l, track(), own(fine * l.turns, a, b), P);
    const ride = of => l.wave.flatMap((w, i) => Array(of[i]).fill(w)); [l.pensOn, l.massOn] = l.of.map(ride);      // where on the page's wave each body's letter is
    l.pen = Array.from({ length: l.pens }, () => body(l.fine, F, F / 4)); l.mass = Array.from({ length: l.heavy }, () => body(l.rough, GRAIN, DEEP));
  }
  P.loose = Array.from({ length: P.loose }, () => track().map(r => ({ w: Float32Array.from(r.x, (_, i) => (r.from + i) * P.key - P.before), x: r.x, y: r.y, z: r.z }))); return P;
}
// One body of a line, as pieces of path by the line's own clock: where it was before its letter was on its own, then, and after. A piece is where it was, x, y, z, at each w.
// What is very close to a join is left out: places are rounded, so two of them that close say nothing about speed.
function knots(l, runs, own, { key, before }) {
  const all = [], full = l.turns / 30 * l.tau; let p, last = -Infinity; const reach = t => { if (t - last > key * 1.6) all.push(p = { w: [], x: [], y: [], z: [] }); last = t; }, put = (w, r, i) => { p.w.push(w); for (const d of ['x', 'y', 'z']) p[d].push(r[d][i]); };
  let alone = () => { reach(l.from); for (let i = 0; i <= own.n; i++) put(full * i / own.n, own, i); last = l.out; alone = null; };
  for (const r of runs) for (let i = 0; i < r.x.length; i++) { const t = (r.from + i) * key - before; if (t > l.from) alone?.(); if (Math.min(Math.abs(t - l.from), Math.abs(t - l.out)) < key / 2) continue; reach(t); put(t < l.from ? t - l.from : full + l.rate * (t - l.out), r, i); if (r.from + i === 0) p.open = true; }
  alone?.(); return all;
}
// Where a body was long before the recording, if it was in sight as that starts. Its line may well play that (see pace.js). That far from everybody it flies straight on: over the last eight units of time before the
// title's writing nobody on their way there gets faster by more than a few percent.
const early = p => { const i = Math.max(1, p.w.findLastIndex(w => w <= p.w[0] + 0.3)); return ['x', 'y', 'z'].map(d => p[d][0] - (p[d][i] - p[d][0]) / (p.w[i] - p.w[0]) * Pace.LEAD); };
// Somewhere along a piece, f of the way from knot i to the next. Knots need not be evenly spaced.
function along(p, d, i, f) {
  const q = p[d], w = p.w, n = q.length - 1, h = w[i + 1] - w[i], s = (q[i + 1] - q[i]) / h, side = (j, s, h) => { if (j < 0 || j >= n) return s; const k = w[j + 1] - w[j], r = (q[j + 1] - q[j]) / k; return (r * h + s * k) / (h + k); }, a = side(i - 1, s, h) * h, b = side(i + 1, s, h) * h, c = q[i + 1] - q[i];
  return q[i] + f * (a + f * (3 * c - 2 * a - b + f * (a + b - 2 * c)));
}
const spot = (body, w) => { const p = body.find(p => w >= p.w[0] && w <= p.w.at(-1)); if (!p) return null; let i = p.w.findLastIndex(x => x <= w); i = Math.min(i, p.w.length - 2); return ['x', 'y', 'z'].map(d => along(p, d, i, (w - p.w[i]) / (p.w[i + 1] - p.w[i]))); };
// Where a body is by its line's clock, before the recording too
const where = (body, w) => { const p = body[0], q = spot(body, w); if (q || !p.open || w > p.w[0]) return q; const e = early(p), f = (w - p.w[0]) / Pace.LEAD; return ['x', 'y', 'z'].map((d, k) => p[d][0] + (p[d][0] - e[k]) * f); };
// The masses of the title all get there as its writing starts, the fast ones from far away. So long before that only the slow ones would be in sight, and the closer it gets the faster everything would seem to go.
// So before one of them comes into sight there is another one, going the same way just as fast, and before that another. As the writing starts these are further out than everybody. They pull on nobody and fly
// straight on. box: what is in sight, { half, top, foot } with y down. long: how far back they go, in the title's own time. Gives a list of { w, at, v, b }: where each leaves the box and when, how fast, and whose it is.
function relay(l, { half, top, foot }, long = 150) {
  let seed = 11; const rnd = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }, out = [];
  const sees = p => p && Math.abs(p[0]) < half && -p[1] > top && -p[1] < foot;
  l.mass.forEach((body, b) => {
    if (!sees(where(body, -0.02))) return; let w = -0.02; while (w > -long && sees(where(body, w - 0.1))) w -= 0.1; if (w <= -long) return; const a = where(body, w), c = where(body, w + 0.3); if (!a || !c) return; const v = a.map((x, d) => (c[d] - x) / 0.3);
    while (w > -long) { const q = [(2 * rnd() - 1) * half, -(top + rnd() * (foot - top)), l.deep * (2 * rnd() - 1)], ends = [[half, 0], [-half, 0], [-foot, 1], [-top, 1]].map(([edge, d]) => (edge - q[d]) / v[d]).filter(Number.isFinite), on = Math.min(...ends.filter(t => t > 0)), back = Math.max(...ends.filter(t => t <= 0)); out.push({ w, at: q.map((x, d) => x + on * v[d]), v, b, long: on - back }); w -= Math.max(0.05, on - back); }
  }); return out;
}
// A set of bodies as one strip of points, sorted by stretches of time so that only the present one is drawn. big: how thick each is, blue: which are links, on: where on the wave, cut: points per knot, stars: from which number on they are stars (see ink.js).
function strip(ink, bodies, { big = () => 1, blue, on, cut = CUT, stars = 0 } = {}) {
  let lo = Infinity, hi = -Infinity, n = 0; for (const b of bodies) for (const p of b) { lo = Math.min(lo, p.w[0]); hi = Math.max(hi, p.w.at(-1)); } if (!(hi > lo)) return null;
  const bins = Array.from({ length: Math.ceil((hi - lo) / SPAN) + 1 }, () => []), of = w => Math.floor((w - lo) / SPAN); bodies.forEach((body, b) => { for (const p of body) for (let i = 0, a = 0; i < p.w.length - 1; i++) if (i + 2 === p.w.length || of(p.w[i + 1]) !== of(p.w[i])) { bins[of(p.w[i])].push(p, a, i + 1, b); n += (i + 1 - a) * cut + 1; a = i + 1; } });
  const to = Ink.pack(n), from = [0]; for (const bin of bins) { for (let e = 0; e < bin.length; e += 4) { const [p, a, z, b] = bin.slice(e, e + 4), size = big(b), pair = blue?.has(b) ? 1 : 0, star = Ink.star(stars + b); for (let k = 0; k <= (z - a) * cut; k++) { const i = Math.min(z - 1, a + (k / cut | 0)), f = a + k / cut - i; to.put(along(p, 'x', i, f), along(p, 'y', i, f), along(p, 'z', i, f), mix(p.w[i], p.w[i + 1], f), k < (z - a) * cut, size, pair, on?.[b], star); } } from.push(to.count); }
  const open = bodies.flatMap((body, b) => body.filter(p => p.open && p.w.length > 1).map(p => [p, b])), old = Ink.pack(2 * open.length); for (const [p, b] of open) { const more = [big(b), blue?.has(b) ? 1 : 0, on?.[b], Ink.star(stars + b)]; old.put(...early(p), p.w[0] - Pace.LEAD, true, ...more); old.put(p.x[0], p.y[0], p.z[0], p.w[0], false, ...more); } const past = open.length ? ink.strip(old.buffer, old.count) : null;
  const it = ink.strip(to.buffer, to.count), at = w => clamp(of(w), 0, bins.length); return { draw(base, style) { if (past && style.t - style.life - style.fade < lo && style.alpha > 0.01) ink.draw(past, { ...base, ...style }); const a = from[clamp(at(style.t - style.life - style.fade) - 1, 0, bins.length)], b = from[clamp(at(style.t) + 1, 0, bins.length)]; if (b - a > 1 && style.alpha > 0.01) ink.draw(it, { ...base, ...style, from: a, count: b - a }); } };
}

// Those as a strip. Each goes on some way past what is in sight, so that nobody appears or vanishes when looked at from the side.
function passing(ink, all, big) {
  if (!all.length) return null; const to = Ink.pack(2 * all.length), last = Math.max(...all.map(p => p.w + 90 / Math.hypot(...p.v))); for (const [i, { w, at, v, b, long }] of all.entries()) { const more = 90 / Math.hypot(...v), put = (s, on) => to.put(...at.map((x, d) => x + (s - w) * v[d]), s, on, big(b), 0, 0, Ink.star(i)); put(w - long - more, true); put(w + more, false); }
  const it = ink.strip(to.buffer, to.count); return { draw(base, style) { if (style.t - style.life - style.fade < last && style.alpha > 0.01) ink.draw(it, { ...base, ...style }); } };
}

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

// The numbers of the stars that the bodies of a line are before and after they write
const starry = l => 1009 * l.id;
// What is in sight in the opening, with a little to spare
const sight = (P, w = document.documentElement.clientWidth, h = innerHeight) => { const unit = scale(P, w, h), H = h / unit, way = route(P, H, unit), top = way.at(way.find(P.lines[P.hero].from)).y - LINE * H; return { half: w / unit / 2 + 1, top: top - 1, foot: top + H + 1 }; };

// ---- scroll to time ----
// The page stands still at each stop while time goes on, and moves down between them.
// wave: whether the letters ride a slow wave in depth, which gives them their colors, or stand on a flat page in the same ones. stops: how much of a window's height it takes to get up to speed or slow down. opening: over how long the opening comes to a stop. back: how long the page takes to swing back from a quarter turn or more.
// cueAfter: how long the page stands at the title before it says to scroll, and cueOver: over how long that shows up, both in real seconds.
const SET = { ...Pace.SET, ...Guise.SET, penFrom: -4, penIn: [0.1, 1, 0, 1], widthFrom: -4, widthIn: [1, 0, 1, 0], tailFrom: -4, tailIn: [1, 0, 0.85, 0.3], massChange: false, penBack: 1.09, penGone: 1.42, widthBack: 1.09, widthGone: 1.42, massBack: 1.09, massGone: 1.42, inkBack: 1.1, inkGone: 1.42, wave: true, stops: 0.15, opening: 1, back: 4, cueAfter: 3, cueOver: 1.5 };
// How many pixels one unit of the page is. A window shows enough of it that a line has let go by the time it gets to the links at the top.
const fits = (w, h) => w < 760 || h > w ? 'tall' : 'wide', scale = (P, w, h) => Math.min(w / P.W, P.W < 60 ? 17 : 15, h / (P.W < 60 ? 72 : 66));
function route(P, H, unit, ease = SET.stops, late = 0) {      // H: the window's height, in units. late: how much earlier in the simulation the page opens
  const when = Y => Pace.when(P, Y), legs = []; let y = (1 - LINE - 0.02) * H, t = -late, px = 0; const start = when(Math.min(y, P.holds[0]?.y ?? y));
  const go = (to, until, long, hold) => { if (long > 0) legs.push({ px, long, y0: y, y1: to, t0: t, t1: until, hold }); px += Math.max(0, long); y = to; t = until; };
  const [stop] = P.holds; go(y, start, (start + late) * (stop ? stop.screens / stop.time : 0.25) * H * unit, { opening: true });      // from when it opens until the title is up, at the pace of the stop it leads into
  for (const h of P.holds) { if (h.y > y) go(h.y, when(h.y), (h.y - y) * unit); go(y, when(y + 1e-6), h.screens * H * unit, h); } go(Math.max(y, P.end), when(P.end), (P.end - y) * unit);
  const at = s => {                                       // the average over a stretch around s turns every sudden change of pace into a steady one
    s = clamp(s, 0, px); const l = legs.find(l => s < l.px + l.long) ?? legs.at(-1), f = clamp((s - l.px) / l.long), w = Math.min(ease * H * unit, s, px - s); let y = 0, t = 0;
    if (w < 1e-3) { y = mix(l.y0, l.y1, f); t = mix(l.t0, l.t1, f); } else for (const l of legs) { const a = Math.max(s - w, l.px), b = Math.min(s + w, l.px + l.long); if (b > a) { const f = ((a + b) / 2 - l.px) / l.long, part = (b - a) / (2 * w); y += part * mix(l.y0, l.y1, f); t += part * mix(l.t0, l.t1, f); } }
    return { y, t, hold: l.hold, f };
  }, turn = P.holds.find(h => h.turn);
  return { length: px, late, turn: turn ? when(turn.y) : Infinity, at, find(t) { let a = 0, b = px; for (let i = 0; i < 40; i++) { const m = (a + b) / 2; at(m).t < t ? a = m : b = m; } return b; } };
}
// At the stop after the title, where that lets go, a hand shows that the page can be dragged: it taps, drags the page aside and lets go. All in time since the page stopped there.
const GO = 2.94, pull = s => -0.65 * smooth(0.38, 1.9, s), sway = s => pull(s) * (1 - smooth(GO, 4.5, s));

// ink: the shared canvas. sheet: holds the text. pictures: { film(box), mine(box), hand(box) }, the three things that are not part of the simulation.
function create(ink, { sheet, text, track, clock, field, pictures }) {
  let P = null, shape = '', blocks = [], way = null, unit = 1, W = 1, H = 1, seen = 0, eased = null, now = {}, asking = null, playing = true, resting = false, played = null, put = 0, first = false, stood = 0, cued = 0, K = { ...SET }; const cache = {}, touch = matchMedia('(pointer: coarse)').matches;
  async function pick(name) {
    const d = await (cache[name] ??= load(name).then(P => { for (const l of P.lines) { const big = l.z > 3; l.pens3 = strip(ink, l.pen, { blue: new Set(l.blue), on: l.pensOn, cut: 2, stars: starry(l) }); const size = b => clamp(1.3 - 0.028 * b, 0.8, 1.3); l.mass3 = strip(ink, l.mass, { big: big ? size : undefined, on: l.massOn, cut: big ? 2 : CUT, stars: starry(l) + 500 }); if (l.id === P.hero) l.pass3 = passing(ink, relay(l, sight(P)), size); if (l.id !== P.letter) l.pen = l.mass = null; } P.dust = strip(ink, P.loose, { stars: 77 }); P.loose = null; return P; })); if (name !== asking) return; P = d; shape = name; blocks = type(P, text); wind(); measure(true); if (first) how();
  }
  const wind = () => { for (const l of P.lines) l.clock = Pace.line(l, P, K); };      // every line's clock
  function tune(to) { K = { ...SET, ...to }; if (!P) return; const { t } = now; const still = resting && Math.abs(scrollY - put) < 2; wind(); measure(true); if (still) reach(goal()); else if (!playing) { scrollTo({ top: way.find(t), behavior: 'instant' }); eased = null; } }      // nobody has scrolled since the opening: stay with the title
  function measure(force) {
    const w = document.documentElement.clientWidth, h = innerHeight; if (fits(w, h) !== asking) { const name = asking = fits(w, h); pick(name).catch(e => { console.warn(e); delete cache[name]; if (asking === name) { asking = null; api.failed?.(e); } }); } if (!P || (!force && w === W && h === seen)) return; seen = h;
    if (!force && w === W && touch && Math.abs(h - H) < 130) { track.style.height = `${way.length + h}px`; return; }      // a phone's address bar coming or going
    const was = way && now.t; W = w; H = h; unit = scale(P, W, H); way = route(P, H / unit, unit, K.stops, Pace.late(P, K)); track.style.height = `${way.length + H}px`; sheet.style.setProperty('--u', `${unit}px`); sheet.style.width = `${P.W * unit}px`; sheet.style.left = `${(W - P.W * unit) / 2}px`;
    field.style.cssText = `left:calc(var(--u)*${P.input.x + P.W / 2});top:calc(var(--u)*${P.input.y} - 34px)`; if (was && !force && !playing) scrollTo({ top: way.find(was), behavior: 'instant' }); eased = null;
  }
  // The opening scrolls by itself, a second a second, and slows to a stop when the title is there. Any scrolling takes over from there.
  const again = () => { playing = true; resting = false; played = null; put = 0; eased = null; scrollTo({ top: 0, behavior: 'instant' }); }, take = () => { playing = resting = false; }, goal = () => Pace.rest(P, K);
  const reach = t => { played = Math.max(t, -way.late); eased = way.find(played); scrollTo({ top: eased, behavior: 'instant' }); put = scrollY; };
  const how = glide => { if (way) { take(); first = false; scrollTo({ top: way.find(way.turn), behavior: glide && !calm ? 'smooth' : 'instant' }); } else first = true; };      // to the stop after the title, or there as soon as the recording has arrived
  function play(dt) {
    if (Math.abs(scrollY - put) > 2) return take(); played ??= -way.late; const end = goal(), left = end - played; if (calm || left < 1e-3) { reach(end); playing = false; resting = true; } else reach(played + dt * Math.min(1, Math.sqrt(left / K.opening)));
  }
  let finger = null; addEventListener('wheel', e => { if (e.deltaY && !e.ctrlKey) take(); }, { passive: true }); addEventListener('keydown', e => { if ([' ', 'ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End'].includes(e.key) && !e.target.matches?.('input')) take(); });
  addEventListener('touchstart', e => { finger = e.touches[0]; }, { passive: true }); addEventListener('touchmove', e => { const n = e.touches[0], up = Math.abs(n.clientY - finger.clientY); if (up > 6 && up > Math.abs(n.clientX - finger.clientX)) take(); }, { passive: true });
  function frame(dt, yaw, pitch) {
    measure(); ink.begin(SKY); if (!P) return; if (playing) play(dt); const s = clamp(scrollY, 0, way.length); if (!playing) eased = eased === null || calm ? s : s + (eased - s) * Math.exp(-dt / 0.07); if (Math.abs(eased - s) < 0.05) eased = s;
    const goal = way.at(eased), { t } = goal, h = H / unit, top = goal.y - LINE * h, turn = calm ? 0 : sway(t - way.turn); now = { ...goal, top };
    sheet.style.transform = `translate3d(0,${-top * unit}px,0)`; clock.textContent = `t = ${Math.max(0, t + way.late).toFixed(1)} s`;
    const place = y => ({ x: W / 2, y: H / 2, dy: H / 2 - y }), base = { ...place(-top * unit), scale: unit, yaw: yaw + turn, pitch }, straight = 1 - smooth(0, 0.02, Math.hypot(base.yaw, pitch)), far = Guise.at(-99, 1, K);
    // The word scroll and its arrow are written along with the title, but by pens that look like any other speck. Only once the title has been there to read for a while do they take on the looks of a pen at that
    // moment, ink and all. t stands still by then, so this one thing on the page goes by real time. Back before the title can be read they are specks again.
    const there = t > Pace.rest(P, K) - 0.02, ask = there && stood >= K.cueAfter ? 1 : 0; stood = there ? stood + dt : 0; cued += clamp(ask - cued, -dt / K.cueOver, dt / K.cueOver); const cue = Ease.at(Ease.LIST['Ease in-out'], cued);
    P.dust?.draw({ ...base, range: 100 }, { ...far.mass, t });
    for (const l of P.lines) {
      const w = Pace.at(l.clock, t), own = w / l.tau, big = l.z > 3, b = { ...base, range: l.range, flat: K.wave ? 0 : l.deep }, here = (l.y - top) * unit, wide = Math.max(1.3, l.z * unit * (big ? 0.095 : 0.15)), run = s => ({ ...s, t: w, life: s.life * l.tau, fade: s.fade * l.tau }), taken = Ease.at(K.tailOut, (own - K.inkBack) / (K.inkGone - K.inkBack));
      const fast = Math.max(0.02, Pace.speed(l.clock, t));      // tails are in seconds of the page, so whoever goes faster has a longer one, and whoever stops has none
      const look = Guise.at(own, wide, K, fast / l.tau, Pace.stage(l.clock, t), l.clock.first / l.tau, l.cue ? cue : 1); look.pen.fade *= 1 - 0.97 * (l.cue ? cue : 1) * smooth(0, 0.1, own) * (1 - Math.min(1, 4 * taken)); l.read = own > 0.93 && own < 1.2 && here > 0 && here < H && (!l.cue || cue > 0.5);      // while a stroke stands, its first end is as clean as its last
      l.pass3?.draw(b, { ...far.mass, t: w, life: far.mass.life * fast, fade: far.mass.fade * fast }); l.mass3?.draw(b, { ...run(look.mass), width: look.mass.width * (big ? mix(1, 2.6, look.set) : 1), alpha: look.mass.alpha * (big ? mix(1, 1.7, look.set) : 1) }); if (own < 0 || l.id !== P.mine || !pictures.typed()) l.pens3?.draw(b, run(look.pen));
      if (l.id === P.letter && own > -0.3 && own < (K.massChange ? K : SET).massGone) pulling(l, b, w, own);
    }
    const film = (P.film.y - top) * unit, side = P.film.z * unit; if (film > -side && film < H + side) pictures.film({ ...place(film), side, yaw: base.yaw, pitch, alpha: smooth(H + side * 0.4, H - side * 0.6, film) });
    const m = P.lines[P.mine], y = (m.y - top) * unit; if (y < H + 200) pictures.mine({ ...place(y), width: (P.W - 8) * unit, tall: 1.9 * m.z * unit, yaw: base.yaw, pitch });
    const past = t - way.turn; if (past > -0.25 && past < 3.5 && !calm) { const far = a => a / 2.6 * Math.min(W, 700), long = far(-0.65); pictures.hand({ x: W / 2 - long / 2, y: 0.8 * H, size: clamp(0.076 * H, 38, 70), long, at: far(pull(past)), down: smooth(0.08, 0.34, past) * (1 - smooth(GO - 0.1, GO + 0.2, past)), ring: (past - 0.3) / 0.7, alpha: smooth(-0.25, 0.1, past) * (1 - smooth(GO + 0.05, 3.5, past)) * (1 - smooth(0.02, 0.2, Math.hypot(yaw, pitch))) }); }      // it moves as far as a real drag has to for the same turn (see Tilt in ink.js)
    for (const k of blocks) { const on = straight > 0.5 && k.lines.some(l => l.read); if (on !== k.on) k.el.classList.toggle('read', k.on = on); } const ready = smooth(P.input.y - 0.26 * h, P.input.y + 1, goal.y); field.style.opacity = ready * straight; field.inert = ready < 0.5;
  }
  let lines = null, dots = null;
  function pulling(l, base, w, own) {                      // the one big letter: every mass, and how hard each is pulling
    const { massBack, massGone } = K.massChange ? K : SET, pen = spot(l.pen[0], w), show = smooth(-0.04, 0.05, own) * (1 - smooth(1.05, massBack + 0.06, own)), f = K.massChange ? smooth(-0.3, 0, own) * (1 - smooth(massBack, massGone, own)) : 0, { SPECK } = Guise; if (!pen) return;
    const a = Ink.pack(2 * l.heavy), b = Ink.pack(2 * l.heavy); for (let k = 0; k < l.heavy; k++) { const q = spot(l.mass[k], w); if (!q) continue; const r2 = q.reduce((n, x, d) => n + ((x - pen[d]) / l.z) ** 2, 0.0025), hard = Math.min(3.9, l.m[k] / r2 / 9); a.put(...q, 0, true, hard, 0, l.wave[0]); a.put(...pen, 0, false, hard, 0, l.wave[0]); const size = mix(1, 0.5 + 0.25 * Math.log1p(l.m[k]), f); b.put(...q, 0, true, size, 0, l.wave[0], Ink.star(starry(l) + 500 + k)); b.put(...q, 0, false, size, 0, l.wave[0]); }
    if (!a.count) return; lines = ink.strip(a.buffer, a.count, lines ?? {}); dots = ink.strip(b.buffer, b.count, dots ?? {}); const px = l.z * unit; ink.draw(lines, { ...base, ...FLAT, near: PULL, far: '#5f7fc4', width: Math.max(1.2, px * 0.012), alpha: 0.8 * show });
    ink.draw(dots, { ...base, ...FLAT, near: Guise.blend(SPECK.near, '#a08fa8', f), far: Guise.blend(SPECK.far, '#85758e', f), width: mix(SPECK.width, Math.max(6, px * 0.06), f), alpha: mix(SPECK.alpha, 0.95, f), star: mix(1, Guise.MASS.star, f), vary: 1 - f });      // and they come out of the specks and go back into them
  }
  sheet.addEventListener('copy', e => { const s = String(getSelection()).replace(/([^\n])\n(?!\n)/g, '$1 '); if (s) { e.clipboardData.setData('text/plain', s); e.preventDefault(); } });      // lines of one paragraph copy as a paragraph
  // For the graphs in the menu: the clocks of the title and of a heading, how much later than in the recording the page is, when it stops after the title, and what time it is.
  const clocks = () => { if (!way) return null; const line = P.lines.find(l => l.tau === 2); return { title: P.lines[P.hero].clock, line: line.clock, text: line.text, tau: line.tau, late: way.late, turn: way.turn, t: now.t }; };
  const api = { frame, again, how, tune, clocks, find: t => way.find(t - way.late), get turn() { return way && way.turn + way.late; }, get state() { return { ready: !!P, shape, arrived: !!P && !playing, ...now, t: way && now.t + way.late, bodies: P?.bodies, cue: cued, read: P?.lines.filter(l => l.read).length, length: way?.length }; } };
  return api;
}
return { SET, create, parse, early, where, relay, sight, route, scale, along };
})();
