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
    for (let i = 0; i < l.pens; i++) { l.pen.push(track()); l.ink.push({ x: path(4, n, fine), y: path(5, n, fine), z: path(6, n, DEEP) }); } for (let i = 0; i < l.heavy; i++) l.mass.push(track());
  }
  P.loose = P.loose.map(base => Object.assign(track(), { base })); return P;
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
function route(P, H, unit) {                              // H: the window's height, in units
  const when = Y => P.first + 0.3 + P.rate * Math.max(0, Y - 10) + P.holds.reduce((s, h) => s + (h.y < Y ? h.time : 0), 0), legs = []; let y = (1 - LINE - 0.02) * H, t = when(Math.min(y, P.holds[0]?.y ?? y)), px = 0; const start = t;
  const go = (to, until, long, hold) => { if (long > 0) legs.push({ px, long, y0: y, y1: to, t0: t, t1: until, hold }); px += Math.max(0, long); y = to; t = until; };
  for (const h of P.holds) { if (h.y > y) go(h.y, when(h.y), (h.y - y) * unit); go(y, when(y + 1e-6), h.screens * H * unit, h); } go(Math.max(y, P.end), when(P.end), (P.end - y) * unit);
  return { length: px, start, at(s) { const l = legs.find(l => s < l.px + l.long) ?? legs.at(-1), f = clamp((s - l.px) / l.long); return { y: mix(l.y0, l.y1, f), t: mix(l.t0, l.t1, f), hold: l.hold, f }; }, back(y) { const l = legs.find(l => !l.hold && y <= l.y1) ?? legs.at(-1); return l.px + l.long * clamp((y - l.y0) / (l.y1 - l.y0 || 1)); } };
}

// ink: the shared canvas. sheet: holds the text. pictures: { film(box), mine(box) }, the two things that are not part of the simulation.
function create(ink, { sheet, text, track, clock, field, pictures }) {
  let pivot = 0, hand = 0; addEventListener('pointerdown', e => { hand = e.clientY; }, true); addEventListener('keydown', () => { hand = 0; });
  let P = null, shape = '', blocks = [], way = null, unit = 1, W = 1, H = 1, eased = null, played = 0, now = {}, asking = null; const cache = {};
  const fits = w => w < 760 ? 'tall' : 'wide';
  async function pick(name) {
    const d = await (cache[name] ??= load(name).then(P => { for (const l of P.lines) { l.trail = writing(ink, l); l.pens3 = specks(ink, l.pen, P); const big = l.z > 3; l.mass3 = specks(ink, l.mass, P, big ? b => clamp(1.3 - 0.028 * b, 0.8, 1.3) : undefined); l.wide = l.wave; } const sets = Map.groupBy ? Map.groupBy(P.loose.keys(), i => P.loose[i].base) : P.loose.reduce((m, p, i) => m.set(p.base, [...(m.get(p.base) ?? []), i]), new Map()); P.dust = [...sets].map(([base, all]) => { const s = specks(ink, all.map(i => P.loose[i]), P); return s && { ...s, base }; }).filter(Boolean); return P; })); if (name !== asking) return; P = d; shape = name; blocks = type(P, text); measure(true);
  }
  function measure(force) {
    const w = document.documentElement.clientWidth, h = innerHeight; if (fits(w) !== asking) { asking = fits(w); pick(asking).catch(e => { console.warn(e); api.failed?.(e); }); } if (!P || (!force && w === W && h === H)) return;
    const was = way && now.y; W = w; H = h; unit = Math.min(W / P.W, shape === 'wide' ? 15 : 17); way = route(P, H / unit, unit); track.style.height = `${way.length + H}px`; sheet.style.setProperty('--u', `${unit}px`); sheet.style.width = `${P.W * unit}px`; sheet.style.left = `${(W - P.W * unit) / 2}px`;
    field.style.cssText = `left:calc(var(--u)*${P.input.x + P.W / 2});top:calc(var(--u)*${P.input.y} - 34px)`; if (was && !force && scrollY > 4) scrollTo({ top: way.back(was), behavior: 'instant' }); eased = null;
  }
  function frame(dt, yaw) {
    measure(); ink.begin(SKY); if (!P) return; const s = clamp(scrollY, 0, way.length); eased = eased === null || calm ? s : s + (eased - s) * Math.exp(-dt / 0.07); if (Math.abs(eased - s) < 0.05) eased = s;
    const goal = way.at(eased), left = goal.t - played; if (!api.arrived) { played = calm ? goal.t : Math.min(goal.t, played + dt * (1 + 5 * Math.max(0, goal.t - way.start))); if (goal.t - played < 1e-3) api.arrived = true; }      // at first time runs by itself, a second a second, until the first word is up
    const t = api.arrived ? goal.t : played, h = H / unit, top = goal.y - LINE * h, turn = goal.hold?.turn && !calm ? -0.3 * smooth(0.06, 0.42, goal.f) * (1 - smooth(0.6, 0.94, goal.f)) : 0; now = { ...goal, t, top };
    sheet.style.transform = `translate3d(0,${-top * unit}px,0)`; clock.textContent = `t = ${t.toFixed(1)} s`;
    const base = { x: W / 2, y: -top * unit, scale: unit, yaw: yaw + turn }, straight = 1 - smooth(0, 0.02, Math.abs(base.yaw)), far = Guise.at(-9, 1);
    if (Math.abs(base.yaw) < 0.002) { const y = goal.hold?.turn && !yaw ? 0 : top + (hand || 0.42 * H) / unit; pivot = P.lines.reduce((a, b) => Math.abs(b.y - y) < Math.abs(a.y - y) ? b : a).base; }      // the camera turns about one line; the rest of the page is thousands of units in front of it or behind
    for (const d of P.dust) d.draw({ ...base, dz: (d.base - pivot) * unit, range: 100 }, { ...far.mass, t });
    for (const l of P.lines) {
      const own = (t - l.from) / l.tau, wide = Math.max(1.3, l.z * unit * (l.z > 3 ? 0.095 : 0.15)), look = Guise.at(own > 1 ? 1.12 + 2.2 * (own - 1) : own, wide), big = l.z > 3, b = { ...base, dz: (l.base - pivot) * unit, range: l.wide }, typed = l.id === P.mine && pictures.typed(), here = (l.y - top) * unit;
      l.mass3?.draw(b, { ...look.mass, t, width: look.mass.width * (big ? mix(1, 2.6, look.apart) : 1), alpha: look.mass.alpha * (big ? mix(1, 1.7, look.apart) : 1) }); if (own < 0 || own > 1) l.pens3?.draw(b, { ...look.pen, life: far.pen.life, width: Math.min(look.pen.width, 5), t });
      const gone = clamp((0.13 * H - here - 0.5 * l.z * unit * (big ? 1 : 0)) / (0.15 * H)); l.read = own > 0.96 && gone < 0.5 && here < H;
      if (own > 0 && gone < 1 && here < H + 2 * l.z * unit && !typed) ink.draw(l.trail, { ...b, ...(own > 1 ? Guise.at(1.1, wide) : look).pen, t: Math.min(t, l.end), life: gone ? mix(l.tau, 0, gone) : 1.1 * l.tau, fade: 0.08 * l.tau, alpha: 1 - smooth(0.6, 1, gone) });
      if (l.m && own > -0.04 && own < 1.1) pulling(l, b, t, own);
    }
    const film = (P.film.y - top) * unit, side = P.film.z * unit; if (film > -side && film < H + side) pictures.film({ x: W / 2, y: film, side, yaw: base.yaw, alpha: smooth(H + side * 0.4, H - side * 0.6, film) });
    const m = P.lines[P.mine], y = (m.y - top) * unit; if (y < H + 200) pictures.mine({ x: W / 2, y, width: (P.W - 8) * unit, tall: 1.9 * m.z * unit, yaw: base.yaw });
    for (const k of blocks) { const on = straight > 0.5 && k.lines.some(l => l.read); if (on !== k.on) k.el.classList.toggle('read', k.on = on); } const ready = smooth(P.input.y - 0.26 * h, P.input.y + 1, goal.y); field.style.opacity = ready * straight; field.inert = ready < 0.5;
  }
  let lines = null, dots = null;
  function pulling(l, base, t, own) {                      // the one big letter: every mass, and how hard each is pulling
    const s = clamp(own, 0, 1) * l.steps, i = Math.min(l.steps - 1, s | 0), f = s - i, pen = own < 0 ? spot(l, l.pen, 0, t, P.key) : ['x', 'y', 'z'].map(d => mix(l.ink[0][d][i], l.ink[0][d][i + 1], f)), show = smooth(-0.04, 0.05, own) * (1 - smooth(1, 1.02, own)); if (!pen) return;
    const a = Ink.pack(2 * l.heavy), b = Ink.pack(2 * l.heavy + 2); for (let k = 0; k < l.heavy; k++) { const q = spot(l, l.mass, k, t, P.key); if (!q) continue; const r2 = q.reduce((n, x, d) => n + ((x - pen[d]) / l.z) ** 2, 0.0025), hard = Math.min(3.9, l.m[k] / r2 / 9); a.put(...q, 0, true, hard); a.put(...pen, 0, false, hard); const size = 0.5 + 0.25 * Math.log1p(l.m[k]); b.put(...q, 0, true, size); b.put(...q, 0, false, size); }
    if (!a.count) return; lines = ink.strip(a.buffer, a.count, lines ?? {}); dots = ink.strip(b.buffer, b.count, dots ?? {}); const px = l.z * unit; ink.draw(lines, { ...base, ...FLAT, near: PULL, far: '#5f7fc4', width: Math.max(1.2, px * 0.012), alpha: 0.8 * show }); ink.draw(dots, { ...base, ...FLAT, near: '#a08fa8', far: '#85758e', width: Math.max(6, px * 0.06), alpha: 0.95 * (1 - smooth(1, 1.1, own)) });
  }
  sheet.addEventListener('copy', e => { const s = String(getSelection()).replace(/([^\n])\n(?!\n)/g, '$1 '); if (s) { e.clipboardData.setData('text/plain', s); e.preventDefault(); } });      // lines of one paragraph copy as a paragraph
  const api = { frame, measure, arrived: false, again() { played = 0; api.arrived = false; eased = null; }, seek: y => way && scrollTo({ top: way.back(y), behavior: 'instant' }), where: () => now, get state() { return { ready: !!P, shape, arrived: api.arrived, ...now, bodies: P?.bodies, read: P?.lines.filter(l => l.read).length, length: way?.length }; }, get data() { return P; } };
  return api;
}
return { create, parse, route };
})();
