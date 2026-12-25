// Read a real article drawn by gravity. Every line has its own clock, and where the line sits on the screen sets the
// time it is heading for: gathering at the bottom, held still in the middle, scattering at the top. Scroll back and
// time runs backwards. Or put the whole page on one clock, with Play and a scrubber.
{
const $ = id => document.getElementById(id), { smooth, calm } = Library, cv = $('page'), box = $('scroll'), ink = Ink(cv);
const REVEAL = 1.015, START = -0.62, GONE = 1.95, KEEP = 110, FREE = 90, DEEP = 14, WAIT = 2000;
const EXAMPLES = ['Gravity', 'Typeface', 'Three-body problem', 'Moon', 'Comet', 'Ada Lovelace'];
const OWN = { title: 'How this page is written', own: true, blocks: [
  ['h1', 'How this page is written'], ['p', 'Nothing here is typed. Every stroke is the trail of a small free body, a pen, falling among moving masses. Nothing pushes the pens but gravity, and nothing in the picture stands still.'],
  ['p', 'Scroll slowly. Lines gather at the bottom of the screen, hold while you read them, and scatter at the top. Scroll back and time runs backwards, because gravity works the same in both directions. Or choose the whole page at once, below, and play or scrub it like a film.'],
  ['h2', 'Seen from one side only'], ['p', 'Drag sideways and the page comes apart. The letters only line up from straight on. Color is distance: gold is close to you and coral is far away.'],
  ['h2', 'Who pulls on whom'], ['p', 'While a letter is being written it feels only its own masses, so its path comes out exactly. Before and after, all the bodies in a line, usually hundreds of them, pull on each other.'],
  ['p', 'Open any article from the box above, or bring your own font and read in that.']] };
let faces = null, emoji = null, doc = null, lines = [], S = 9, wideUnits = 70, total = 0, run = 0, asks = 0, crew = [], past = [], opened = 0, last = 0, ready = false, missed = 0, tick = 0, fresh = 0, pace = 0, wasTop = 0;
const view = { on: false, enter() { if (!doc) load('Gravity'); else if (stale) relayout(); } }; let stale = false;
const reel = Reel({ play: $('play-page'), time: $('time-page'), mark: $('mark-page') }); let paged = false, waiting = 0;
let crowd = [], joined = false;                      // workers flying the whole page in one gravity, and whether they are done
const tilt = Tilt(box, { sideways: true, onGrab(s) { if (paged) { s.yaw += reel.lean(); reel.face(); } }, onTap(e) { const h = hit(e); if (h) load(h, true); } });

// ---- the article ----
const SKIP = 'style,script,link,table,figure,sup.reference,.mw-editsection,.navbox,.reflist,.hatnote,.thumb,.toc,.sidebar,.infobox,.mw-references-wrap,.refbegin,.noprint,audio,video,.gallery,.metadata,.shortdescription,.mw-empty-elt,.quotebox,.side-box,.ext-phonos,.mw-file-element';
function where(q) {
  q = q.trim(); const m = q.match(/^(?:https?:\/\/)?([a-z-]+)\.(?:m\.)?wikipedia\.org\/wiki\/([^?#]+)/i); if (m) return { lang: m[1].toLowerCase(), title: decodeURIComponent(m[2]).replace(/_/g, ' ') };
  return { lang: 'en', title: q };
}
async function load(q, keep) {
  const { lang, title } = typeof q === 'string' ? where(q) : q; if (!title) return; const mine = ++asks; $('status').textContent = `Fetching ${title}`;
  let next;
  try {
    const r = await fetch(`https://${lang}.wikipedia.org/w/api.php?${new URLSearchParams({ action: 'parse', page: title, prop: 'text', redirects: 1, format: 'json', formatversion: 2, origin: '*' })}`), j = await r.json();
    if (mine !== asks) return; if (j.error) { $('status').textContent = `Wikipedia has no article called ${title}.`; return; }
    next = parse(j.parse, lang);
  } catch { if (mine !== asks) return; if (doc) { $('status').textContent = 'Wikipedia could not be reached from here.'; return; } next = OWN; }
  const lent = await Library.lend(next.blocks.flatMap(([, b]) => typeof b === 'string' ? b : b.map(p => p[0])).join('')); if (mine !== asks) return; emoji = lent;
  if (keep && doc && !doc.own) past.push({ lang: doc.lang, title: doc.title }); $('back').disabled = !past.length;
  doc = next; $('article').value = doc.own ? '' : doc.title; box.scrollTop = 0; relayout();
}
function parse({ title, text }, lang) {
  const root = new DOMParser().parseFromString(text, 'text/html').body, blocks = [['h1', title]];      // parsed, never put on the page: only its text is used
  root.querySelectorAll(SKIP).forEach(n => n.remove()); root.querySelectorAll('.mwe-math-element, math').forEach(n => n.replaceWith('[formula]'));
  for (const el of root.querySelectorAll('h2,h3,h4,p,li,dd,blockquote')) {
    if (el.tagName === 'BLOCKQUOTE' && el.querySelector('p')) continue; if (el.tagName === 'P' && el.closest('li')) continue;
    const parts = []; (function walk(n, link) { for (const k of n.childNodes) if (k.nodeType === 3) parts.push([k.data, link]); else if (k.nodeType === 1 && !/^(UL|OL|DL)$/.test(k.tagName)) { const h = k.tagName === 'A' && k.getAttribute('href')?.match(/^\/wiki\/([^:#?]+)(?:#.*)?$/); walk(k, h ? decodeURIComponent(h[1]).replace(/_/g, ' ') : link); } })(el, null);
    if (parts.some(p => p[0].trim())) blocks.push([el.tagName.toLowerCase(), parts]);
  }
  const clean = blocks.filter((b, i) => !/^h[2-4]$/.test(b[0]) || (blocks[i + 1] && (!/^h/.test(blocks[i + 1][0]) || blocks[i + 1][0] > b[0])));
  return { title, lang, url: `https://${lang}.wikipedia.org/wiki/${encodeURIComponent(title.replace(/ /g, '_'))}`, blocks: clean };
}

// ---- layout: real font widths, real line breaks ----
const SWAP = { '’': "'", '‘': "'", 'ʻ': "'", '′': "'", '“': '"', '”': '"', '″': '"', '‐': '-', '‑': '-', '−': '–', '⋅': '·', '•': '·', '…': '...', '→': '->', '\u00a0': ' ', '\u2009': ' ', '\u202f': ' ' };
// How fast each letter drifts in depth. The front view cannot tell, but it lifts the pens off the page: well before and
// after the reading moment they fill the space around it. Neighbours drift alike, so color still changes smoothly.
const swell = (x, y) => DEEP * (Math.sin(x * 0.31 + y * 0.83) + Math.sin(x * 0.17 - y * 0.57 + 2) + 0.8 * Math.sin(x * 0.53 + y * 1.9 + 4)) / 1.7;
function relayout() {
  stale = false; run++; const W = box.clientWidth, fonts = [Library.font, ASTERIZED[0], ...(emoji ? [emoji] : [])], cache = new Map(); missed = 0;
  S = W < 620 ? 8.2 : 9.2; wideUnits = Math.min(W - 36, 740) / S; lines.forEach(drop); lines = []; let y = 26, phase = 0;
  const find = c => { if (cache.has(c)) return cache.get(c); let r = null; const base = c.normalize('NFKD')[0]; for (const k of [c, base]) for (let f = 0; f < fonts.length; f++) r ??= fonts[f].glyphs[k]?.m.length ? { f, c: k, a: fonts[f].glyphs[k].advance } : null; cache.set(c, r); return r; };
  for (const [tag, body] of doc.blocks) {
    const s = { h1: W < 620 ? 1.9 : 2.5, h2: 1.65, h3: 1.25, h4: 1.1 }[tag] ?? 1, inset = { li: 2.6, dd: 2.6, blockquote: 2.6 }[tag] ?? 0, pitch = S * s * 3.05, space = Library.font.space * s, room = wideUnits - inset;
    y += { h1: 0, h2: S * 4, h3: S * 2.6, li: S * 0.3 }[tag] ?? S * 1.5;
    const words = []; let w = null;
    for (const [text, link] of typeof body === 'string' ? [[body, null]] : body) for (const raw of Library.plain(text)) for (const ch of SWAP[raw] ?? raw) {
      if (/\s/.test(ch)) { w = null; continue; } const g = find(ch); if (!g) { if (!/\p{M}/u.test(ch)) missed++; continue; }
      if (!w) words.push(w = { len: 0, cs: [] }); w.cs.push({ ...g, at: w.len, link }); w.len += g.a * s;
    }
    let line = null, x = 0; const fresh = () => { line = { y: y + pitch / 2, s, letters: [], links: [], field: { n: FREE, radius: wideUnits / 2, height: pitch / S, seed: lines.length } }; lines.push(line); y += pitch; x = 0; phase += 0.32 * s; };
    for (const wd of words) {
      if (!line || (x > 0 && x + wd.len > room)) { fresh(); if (tag === 'li' && lines.at(-2)?.item !== words) { line.letters.push({ f: 1, c: '·', x: -wideUnits / 2 + 0.7, y: -0.5, s: 1.5, phase }); } line.item = words; }
      for (const c of wd.cs) { const left = -wideUnits / 2 + inset + x + c.at; line.letters.push({ f: c.f, c: c.c, x: left, y: -0.5 * s, s, phase: phase + left * 0.11, deep: swell(left, line.y / S), link: c.link ? 1 : 0 }); if (c.link) { const l = line.links.at(-1); if (l?.to === c.link && left - l.b < 1.2 * s) l.b = left + c.a * s; else line.links.push({ to: c.link, a: left, b: left + c.a * s }); } }
      x += wd.len + space;
    }
  }
  total = y + 60; $('tall').style.height = `${total}px`;
  $('plain').replaceChildren(...doc.blocks.map(([tag, b]) => { const e = document.createElement(/^h/.test(tag) ? tag.replace('h1', 'h2') : 'p'); e.textContent = typeof b === 'string' ? b : b.map(p => p[0]).join(''); return e; }));
  faces = fonts; if (paged) rewind(); hire(fonts); if ($('whole').checked) gather(); opened = performance.now(); ready = false; fresh = 0;
}
const trim = fonts => fonts.map(f => ({ softening: f.softening, glyphs: Object.fromEntries(Object.entries(f.glyphs).map(([c, g]) => [c, { pens: g.pens, q: g.q, v: g.v, m: g.m }])) }));
// One gravity for the whole page: each worker flies a stretch of lines, and all of them talk to each other every step.
// Until they finish, lines keep the version where only their own bodies pull on each other.
function gather() {
  scatter(); const size = lines.map(l => l.letters.reduce((s, k) => s + faces[k.f].glyphs[k.c].m.length, l.field.n)), n = size.reduce((a, b) => a + b, 0), W = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 2, Math.ceil(n / 3000))), parts = new Array(W).fill(0), fonts = trim(faces), mine = run; let sum = 0;
  if (!n) return; const jobs = Array.from({ length: W }, () => []), ports = Array.from({ length: W }, () => []);
  lines.forEach((l, id) => { l.host = Math.min(W - 1, Math.floor(sum / n * W)); sum += size[id]; jobs[l.host].push({ id, up: -l.y / S, letters: l.letters, field: l.field }); });
  for (let i = 0; i < W; i++) for (let j = i + 1; j < W; j++) { const c = new MessageChannel(); ports[i].push(c.port1); ports[j].push(c.port2); }
  const say = () => { const p = Math.min(...parts); $('share').textContent = p < 1 ? `${Math.floor(100 * p)}%` : `(${n.toLocaleString('en')} bodies)`; }; say();
  crowd = jobs.map((job, i) => {
    const w = new Worker('crowd-worker.js'); w.jobs = 0; w.postMessage({ fonts, run: mine, lines: job }, ports[i]);
    w.onmessage = ({ data: d }) => {
      if (d.run !== run) return; if (d.id !== undefined) { w.jobs--; land(d); return; } parts[i] = d.ready ? 1 : Math.min(0.999, d.part); say();
      if (!joined && parts.every(p => p === 1)) { joined = true; for (const l of lines) l.full = l.asked = false; if (paged) rewind(); }
    };
    return w;
  });
}
function scatter() { crowd.forEach(w => w.terminate()); crowd = []; joined = false; $('share').textContent = ''; for (const l of lines) l.full = l.asked = false; }
function hire(fonts) {
  crew.forEach(w => w.terminate());                 // lines still being flown for the last page are no use now
  crew = Array.from({ length: Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1)) }, () => { const w = new Worker('lines-worker.js'); w.jobs = 0; w.onmessage = e => { w.jobs--; land(e.data); }; return w; });
  const slim = trim(fonts); crew.forEach(w => w.postMessage({ fonts: slim }));
}
function land(d) {
  const l = lines[d.id]; if (d.run !== run || !l || !d.crowd === joined) return; l.asked = false; show(l, d); l.full = true; l.bodies = d.bodies; l.used = performance.now();
}
function show(l, d) { drop(l); l.trail = ink.strip(d.trail, d.trail.byteLength / 20); l.at = Lines.offsets(d.pens); if (d.dust) { l.dust = ink.strip(d.dust, d.dust.byteLength / 20); l.dustAt = Lines.offsets(d.specks); } }
function drop(l) { if (l.trail) ink.free(l.trail); if (l.dust) ink.free(l.dust); l.trail = l.dust = null; l.full = false; }
const first = y => { let a = 0, b = lines.length; while (a < b) { const m = a + b >> 1; lines[m].y < y ? a = m + 1 : b = m; } return a; };

function mode(on) {                                  // false: scrolling moves time. true: one clock for every line
  paged = on; $('by-scroll').setAttribute('aria-pressed', !on); $('by-clock').setAttribute('aria-pressed', on); $('reel').hidden = !on; if (on) rewind();
}
function rewind() { reel.load(1 - Lines.BEFORE, 1 + Lines.AFTER); waiting = performance.now(); }
function order(top, H) {                             // full flights for the nearest lines first, looking ahead the way the page is moving
  const way = Math.max(-1, Math.min(1, pace)), a = first(top - H * (0.5 - way)), b = first(top + H * (2 + way)), near = []; for (let i = a; i < b; i++) near.push(i);
  const on = i => lines[i].y > top - 40 && lines[i].y < top + H + 40, moving = ready && Math.abs(pace) > 0.08, edge = moving ? (way > 0 ? top + H : top) : top + H * 0.5;
  const rank = i => (moving ? (lines[i].y - edge) * way > -20 ? 0 : on(i) ? 1 : 2 : on(i) ? 0 : 1) * 1e6 + Math.abs(lines[i].y - edge); near.sort((i, j) => rank(i) - rank(j));   // when moving, lines about to appear come first
  if (Math.abs(pace) < 1.2) for (const i of near) if (!lines[i].full && !lines[i].asked) {
    if (joined) { const w = crowd[lines[i].host]; if (w.jobs < 12) { w.jobs++; lines[i].asked = true; w.postMessage({ id: i }); } continue; }
    const w = crew.reduce((x, y) => y.jobs < x.jobs ? y : x); if (w.jobs >= 2) break; w.jobs++; lines[i].asked = true; w.postMessage({ id: i, run, letters: lines[i].letters, field: lines[i].field });
  }
  if (lines.filter(l => l.trail).length > KEEP) for (const l of lines.filter(l => l.trail && (l.y < top - H * 2 || l.y > top + H * 3)).sort((p, q) => p.used - q.used).slice(0, 20)) drop(l);
}
function aim(l, top, H) {                            // the time a line is heading for, from where it sits on the screen
  const u = (l.y - top) / H, down = smooth(0, 0.35 * H, top), up = smooth(0, 0.35 * H, total - H - top);
  const into = 1 - 0.2 * up, out = 0.15 * down;
  if (u > into) return REVEAL + (START - REVEAL) * Math.min(1, (u - into) / (1.02 - into)) ** 1.3;
  return u < out ? REVEAL + (GONE - REVEAL) * Math.min(1, (out - u) / (out + 0.02)) ** 1.5 : REVEAL;
}
function frame(now) {
  requestAnimationFrame(frame); const dt = Math.min(0.05, (now - last) / 1000 || 0); last = now; if (!view.on) return;
  const { W, H } = ink.begin(Library.SKY); tilt.step(dt); if (!lines.length) return;
  const top = box.scrollTop, a = first(top - 90), b = first(top + H + 90);
  pace += ((top - wasTop) / H / Math.max(dt, 0.008) - pace) * Math.min(1, dt * 8); wasTop = top; order(top, H);      // screens per second
  if (!ready) { const got = lines.slice(a, b).filter(l => l.full).length, need = Math.max(1, b - a); ready = got >= need || now - opened > WAIT; if (!ready) { $('status').textContent = `Gathering ${got} of ${need} lines`; return; } done(); }
  tick++; fresh++; let again = false;
  if (paged) {                                       // hold the start until the lines on screen have been flown, but not for long
    const short = lines.slice(a, b).some(l => !l.full) && now - waiting < 5000; if (!(waiting && short)) { waiting = 0; again = reel.step(dt, !!tilt.held); }
  }
  const yaw = tilt.yaw + (paged ? reel.lean() : 0), range = 3.6 * Math.abs(Math.cos(yaw)) + wideUnits / 2 * Math.abs(Math.sin(yaw)), cut = (t, x) => Math.max(0, Math.min(Lines.TOTAL, Math.floor((t + Lines.BEFORE) * Lines.PER / Lines.SLICE) + x));
  for (let i = a; i < b; i++) {
    const l = lines[i], goal = calm ? REVEAL : aim(l, top, H); l.used = now;
    if (paged) l.t = again || l.tick !== tick - 1 ? reel.t : l.t + (reel.t - l.t) * Math.min(1, dt * 14);
    else if (l.tick !== tick - 1) l.t = calm ? REVEAL : fresh > 1 && l.y - top < H * 0.35 ? GONE : START;   // just came into view: from the past below, from the future above
    l.tick = tick; if (!l.trail) show(l, Lines.stamp(l.letters.map(k => ({ ...k, g: faces[k.f].glyphs[k.c] })), faces[0]));   // no flight yet: write it without the gathering
    if (!paged) {
      if (!l.full) l.t = Math.max(l.t, 0);
      const gap = goal - l.t; l.t += Math.sign(gap) * Math.min(Math.abs(gap), dt * Math.max(0.03, Math.min(0.72 + 9 * Math.abs(pace), Math.abs(gap) * (5 + 12 * Math.abs(pace)))));   // scrolling faster runs time faster
    }
    const t = l.t, base = { t, x: W / 2, y: H / 2, dy: H / 2 - (l.y - top), scale: S, yaw, range: range + 26 * Math.max(0, -t, t - 1) }, look = Guise.at(t, Math.max(1.15, S * l.s * 0.155)), hidden = $('clear').checked ? 1 - smooth(0.01, 0.3, Math.abs(t - REVEAL)) : 0;
    const part = (strip, at, style) => { const p = cut(t - style.life - style.fade, 0), q = cut(t, 1); if (q > p) ink.draw(strip, { ...base, ...style, from: at[p], count: at[q] - at[p] }); };
    if (l.dust && hidden < 0.98) part(l.dust, l.dustAt, { ...look.mass, alpha: (look.mass.alpha + look.apart * (paged ? 0.3 : 0.2)) * (1 - hidden) });      // small text needs brighter masses, or they vanish beside it
    part(l.trail, l.at, look.pen);
  }
}
function done() {
  const s = $('status'); if (doc.own) { s.textContent = globalThis.claude ? 'An artifact cannot reach Wikipedia, so this is a page of our own. Articles open in the full site.' : 'Wikipedia could not be reached from here, so this is a page of our own.'; return; }
  const link = (t, h) => { const a = document.createElement('a'); a.textContent = t; a.href = h; a.target = '_blank'; a.rel = 'noopener'; return a; };
  s.replaceChildren(link(`${doc.title}, Wikipedia`, doc.url), ' (', link('CC BY-SA 4.0', 'https://creativecommons.org/licenses/by-sa/4.0/'), missed ? `). ${missed} characters left out: this font has no shape for them.` : ')');
}
function hit(e) {
  if (!doc || Math.abs(tilt.yaw) > 0.03) return null; const r = box.getBoundingClientRect(), y = e.clientY - r.top + box.scrollTop, x = (e.clientX - r.left - box.clientWidth / 2) / S;
  for (let i = Math.max(0, first(y - 40)); i < lines.length && lines[i].y < y + 40; i++) { const l = lines[i]; if (Math.abs(l.y - y) < S * l.s * 1.5) for (const k of l.links) if (x > k.a - 0.3 && x < k.b + 0.3) return { lang: doc.lang, title: k.to }; }
  return null;
}
box.addEventListener('pointermove', e => { if (!tilt.held) box.style.cursor = hit(e) ? 'pointer' : 'grab'; });
$('whole').onchange = e => { if (doc) e.target.checked ? gather() : scatter(); };
$('by-scroll').onclick = () => mode(false); $('by-clock').onclick = () => mode(true);
$('go').addEventListener('submit', e => { e.preventDefault(); load($('article').value, true); });
$('back').onclick = () => { const p = past.pop(); $('back').disabled = !past.length; if (p) load(p); };
$('chips').replaceChildren(...EXAMPLES.map(t => { const b = document.createElement('button'); b.textContent = t; b.onclick = () => load(t, true); return b; }));
Library.changed(() => { if (doc) view.on ? relayout() : stale = true; });
let was = 0; const ro = new ResizeObserver(() => { const w = box.clientWidth; if (doc && view.on && Math.abs(w - was) > 24) { clearTimeout(ro.wait); ro.wait = setTimeout(() => { const keep = box.scrollTop / total; relayout(); box.scrollTop = keep * total; }, 200); } was = w; }); ro.observe(box);
if (!ink) $('status').textContent = 'This browser cannot draw 3D graphics (WebGL 2), which these letters need.'; else { Library.view('read', view); requestAnimationFrame(frame); }
globalThis.reader = { load, get state() { const top = box.scrollTop, H = box.clientHeight, on = lines.slice(first(top), first(top + H)); return { title: doc?.title, own: !!doc?.own, lines: lines.length, letters: lines.reduce((s, l) => s + l.letters.length, 0), onScreen: on.length, full: on.filter(l => l.full).length, bodies: on.reduce((s, l) => s + (l.bodies ?? 0), 0), settled: on.filter(l => Math.abs(l.t - REVEAL) < 0.01).length, blank: on.filter(l => !l.trail || !(l.t > 0.6 && l.t < 1.4) && l.y > box.scrollTop + H * 0.2 && l.y < box.scrollTop + H * 0.75).length, ready, missed, total, paged, joined, share: $('share').textContent, clock: reel.t, yaw: tilt.yaw + (paged ? reel.lean() : 0), spread: on.length ? Math.max(...on.map(l => l.t)) - Math.min(...on.map(l => l.t)) : 0 }; }, seek: reel.seek };
}
