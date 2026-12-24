// Drop in a font and watch every letter get solved.
{
const $ = id => document.getElementById(id), cv = $('grid'), cx = cv.getContext('2d'), { smooth } = Library;
const SETS = { az: 'abcdefghijklmnopqrstuvwxyz', all: 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?\'-():;"/%&+=[]–—×°±*$·#<>~' };
const HUES = Array.from({ length: 12 }, (_, i) => { const f = i / 11, a = [255, 109, 94], b = [255, 211, 107]; return `rgb(${a.map((v, k) => Math.round(v + f * (b[k] - v)))})`; });   // coral far to gold near
let tiles = [], crew = [], run = 0, made = null, began = 0, name = '', space = 0.6, reader = null, last = 0, ended = 0;
const view = { on: false };

async function begin(source, title) {
  const mine = ++run; crew.forEach(w => w.terminate()); crew = []; tiles = []; made = null; $('after').hidden = true; $('progress').textContent = `Reading ${title}`;
  const family = `made-${mine}`;
  try { const face = new FontFace(family, source); await face.load(); document.fonts.add(face); } catch { $('progress').textContent = `${title} could not be read as a font. Try a .ttf, .otf or .woff2 file.`; return; }
  if (mine !== run) return;
  reader = Strokes.reader(family); name = title; space = reader.space; const chars = [...SETS[$('set').value]].filter(c => reader.has(c));
  if (!chars.length) { $('progress').textContent = `${title} has none of these characters.`; return; }
  tiles = chars.map(c => ({ c, state: 'waiting' })); began = performance.now(); ended = 0; label();
  crew = Array.from({ length: Math.max(1, Math.min(10, (navigator.hardwareConcurrency || 4) - 1), 1) }, () => { const w = new Worker('solve-worker.js'); w.onmessage = e => mine === run && hear(w, e.data); w.idle = true; return w; });
  tell();
}
function feed() {                                    // read one glyph per frame, so the page stays smooth
  const w = crew.find(w => w.idle), i = tiles.findIndex(t => t.state === 'waiting'); if (!w || i < 0) return;
  const t = tiles[i]; let g; try { g = reader.glyph(t.c); } catch { g = { advance: 0.6, strokes: [] }; }
  t.advance = g.advance; if (!g.strokes.length) { t.state = 'skipped'; tell(); return; }
  t.paths = g.strokes.map(p => Strokes.timed(p)); t.state = 'solving'; w.idle = false; w.postMessage({ id: i, paths: t.paths, budget: 90, slow: $('slow').checked ? 95 : 0 });
}
function hear(w, { id, look, done }) {
  const t = tiles[id]; if (look) t.look = look;
  if (done) { if (done.ok) t.paths = done.paths; w.idle = true; t.state = done.ok ? 'done' : 'skipped'; t.when = performance.now(); t.sol = done; tell(); }
}
function tell() {
  const done = tiles.filter(t => t.state === 'done').length, bad = tiles.filter(t => t.state === 'skipped'), left = tiles.length - done - bad.length, secs = Math.round((performance.now() - began) / 1000);
  $('progress').textContent = left ? `${name}: ${done} of ${tiles.length} letters solved, ${secs} s. Each shows what its masses would draw on their own right now. The bar is the springs letting go.` : `${name}: ${done} letters solved in ${secs} s.` + (bad.length ? ` No good flight found for ${bad.map(t => t.c).join(' ')}` : '');
  if (left || made) return;
  ended = performance.now(); crew.forEach(w => w.terminate()); crew = []; label(); if (!done) return;
  const num = a => Array.from({ length: a.length / 3 }, (_, i) => [0, 1, 2].map(d => +a[3 * i + d].toPrecision(11)));
  const aim = p => Array.from({ length: 41 }, (_, i) => { const k = 2 * Math.round(i * (p.length / 2 - 1) / 40); return [+p[k].toFixed(4), +p[k + 1].toFixed(4)]; });   // the centre line it aimed for
  made = { format: 'asterized-font/1', font: name, softening: 0.05, rules: ASTERIZED[0].rules, space, glyphs: Object.fromEntries(tiles.filter(t => t.state === 'done').map(t => [t.c, { advance: t.advance, target: t.paths.map(aim), pens: t.sol.pens, q: num(t.sol.q), v: num(t.sol.v), m: [...t.sol.m].map(m => +m.toPrecision(11)), fit: { rms: +t.sol.rms.toFixed(5), max: +t.sol.worst.toFixed(5), ok: t.sol.ok } }])) };
  if (!Library.add(made)) $('progress').textContent += ' It is too big to remember after you close this tab, so save the file to keep it.'; $('after').hidden = false;
}

function draw(now) {
  const r = cv.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1), W = r.width, H = r.height; if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  cx.setTransform(dpr, 0, 0, dpr, 0, 0); cx.clearRect(0, 0, W, H); if (!tiles.length) return;
  let cols = 1; while (W / cols * Math.ceil(tiles.length / cols) > H - 16 && cols < tiles.length) cols++;
  const size = Math.min(W / cols, (H - 16) / Math.ceil(tiles.length / cols)), x0 = (W - size * cols) / 2, u = size / 3.1, wide = Math.max(1.4, u * 0.1); cx.lineCap = cx.lineJoin = 'round';
  tiles.forEach((t, i) => {
    const X = x0 + (i % cols + 0.5) * size, Y = 8 + (Math.floor(i / cols) + 0.5) * size, half = (t.advance ?? 1) / 2, px = x => X + (x - half) * u, py = y => Y - (y - 0.55) * u;
    cx.save(); cx.beginPath(); cx.rect(X - size / 2 + 1, Y - size / 2 + 1, size - 2, size - 2); cx.clip();
    if (t.state === 'waiting' || t.state === 'skipped') { cx.fillStyle = t.state === 'skipped' ? '#ff6d5e55' : '#4a404e'; cx.font = `${u * 1.8}px "made-${run}"`; cx.textAlign = 'center'; cx.fillText(t.c, X, py(0)); cx.restore(); return; }
    const flash = t.state === 'done' ? 1 - Math.min(1, (now - t.when) / 700) : 0; if (flash > 0) { cx.globalAlpha = 0.25 * flash; cx.fillStyle = '#ffd36b'; cx.fillRect(X - size / 2, Y - size / 2, size, size); cx.globalAlpha = 1; }
    if (t.state === 'solving') { cx.strokeStyle = '#5b4f60'; cx.lineWidth = wide * 1.6; cx.beginPath(); for (const p of t.paths) for (let k = 0; k < p.length; k += 40) k ? cx.lineTo(px(p[k]), py(p[k + 1])) : cx.moveTo(px(p[0]), py(p[1])); cx.stroke(); }
    const L = t.look; if (L) {
      const F = L.frames, N = L.path.length / 3 / (F + 1), at = (b, f) => { const a = Math.min(F - 1, f | 0), k = f - a, o = 3 * (a * N + b); return [px(L.path[o] * (1 - k) + L.path[o + 3 * N] * k), py(L.path[o + 1] * (1 - k) + L.path[o + 3 * N + 1] * k)]; };
      const clock = Library.calm ? 1 : ((now / 3200 + i * 0.013) % 1.5), head = t.state === 'done' ? Math.min(1, clock) * F : F, beat = Math.min(1, clock) * F;
      cx.fillStyle = Library.MASS; cx.globalAlpha = t.state === 'done' ? 0.55 : 0.9; for (let b = L.pens; b < N; b++) { const [x, y] = at(b, beat); cx.beginPath(); cx.arc(x, y, Math.max(1, u * 0.045), 0, 7); cx.fill(); } cx.globalAlpha = 1;
      cx.lineWidth = wide; const step = F / HUES.length;
      HUES.forEach((hue, h) => { const a = h * step, b = Math.min(head, a + step); if (b <= a) return; cx.strokeStyle = hue; cx.beginPath(); for (let p = 0; p < L.pens; p++) { cx.moveTo(...at(p, a)); for (let f = Math.floor(a) + 1; f < b; f++) cx.lineTo(...at(p, f)); cx.lineTo(...at(p, b)); } cx.stroke(); });
      if (t.state === 'solving' && L.spring > 0) { const w = (size - 14) * Math.log(1 + L.spring) / Math.log(401); cx.fillStyle = '#ff6d5e'; cx.fillRect(X - w / 2, Y + size / 2 - 5, w, 2.5); }
    }
    cx.restore();
  });
}
function frame(now) { requestAnimationFrame(frame); if (tiles.length && crew.length) feed(); if (!view.on) return; draw(now); if (!ended && tiles.length && now - last > 500) { last = now; tell(); } }

const open = async f => begin(await f.arrayBuffer(), f.name.replace(/\.[^.]+$/, ''));
$('file').addEventListener('change', e => { if (e.target.files[0]) open(e.target.files[0]); e.target.value = ''; });
$('demo').onclick = async () => { try { const r = await fetch('fonts/DejaVuSans.ttf'); if (!r.ok) throw 0; begin(await r.arrayBuffer(), 'DejaVu Sans, made here'); } catch { $('progress').textContent = 'The example font could not be loaded here. Choose a font file instead.'; } };
$('use').onclick = () => { location.hash = '#write'; };
// Save the chosen font as a file: every letter's starting state plus the rules to replay it. A claude.ai artifact may not
// start downloads, so there the same text is copied instead.
function label() { const busy = tiles.length && !ended, verb = globalThis.claude ? 'Copy' : 'Download'; $('save').disabled = busy; $('save').textContent = busy ? `${verb} spec when solved` : `${verb} ${Library.font.font} spec`; }
label(); Library.changed(label);
$('save').onclick = async () => {
  const font = Library.font, text = Sim.spec({ ...font, rules: font.rules ?? ASTERIZED[0].rules });
  if (globalThis.claude) { try { await navigator.clipboard.writeText(text); $('save').textContent = 'Copied'; } catch { $('save').textContent = 'Copying was blocked'; } setTimeout(label, 1500); return; }
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' })); a.download = `${font.font}.asterized.json`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
const pad = $('make'); for (const e of ['dragover', 'dragenter']) pad.addEventListener(e, x => { x.preventDefault(); $('drop').classList.add('over'); }); for (const e of ['dragleave', 'drop']) pad.addEventListener(e, x => { x.preventDefault(); $('drop').classList.remove('over'); });
pad.addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f) open(f); });
Library.view('make', view); requestAnimationFrame(frame);
globalThis.maker = { begin, get state() { return { total: tiles.length, done: tiles.filter(t => t.state === 'done').length, bad: tiles.filter(t => t.state === 'skipped').map(t => t.c).join(''), secs: ((ended || performance.now()) - began) / 1000, tries: tiles.map(t => t.sol?.tries ?? 0) }; } };
}
