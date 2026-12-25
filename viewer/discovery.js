// The working figures on the discovery page.
{
const $ = id => document.getElementById(id), { clamp, mix, smooth, calm, SKY, REVEAL } = Scene, INK = '#271b2f', SOFT = '#6a5b72', LINE = '#d9cddf', BLUE = '#2a63c9', CORAL = '#d8432e', GOLD = '#e0a21b';
const fitted = cv => { const r = cv.getBoundingClientRect(), d = Math.min(2, devicePixelRatio || 1), w = Math.round(r.width * d), h = Math.round(r.height * d); if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; } const c = cv.getContext('2d'); c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, r.width, r.height); c.lineCap = c.lineJoin = 'round'; c.font = '400 13px Sora,system-ui,sans-serif'; return { c, w: r.width, h: r.height }; };
const trace = (c, pts, color, width) => { c.strokeStyle = color; c.lineWidth = width; c.beginPath(); pts.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y)); c.stroke(); };
const dot = (c, x, y, r, color, ring = '#f6f0f8') => { c.beginPath(); c.arc(x, y, r + 2, 0, 7); c.fillStyle = ring; c.fill(); c.beginPath(); c.arc(x, y, r, 0, 7); c.fillStyle = color; c.fill(); };
const svg = (tag, at, text) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in at) e.setAttribute(k, at[k]); if (text !== undefined) e.textContent = text; return e; };
const pairs = a => Array.from({ length: a.length / 2 }, (_, i) => [a[2 * i], a[2 * i + 1]]);

// ---- masses as control points: one letter, flown again whenever a crossing moves ----
function crossings(film) {
  const n = film.m.length, T = 600, moved = Array.from({ length: n }, () => [0, 0]), aim = pairs(film.aim), half = film.advance / 2; let flown, chosen = 0, held = null;
  function fly() {
    const q = Float64Array.from(film.q.flat()), v = Float64Array.from(film.v.flat()), m = Float64Array.from(film.m), pos = new Float64Array(3 * n * (T + 1)), pull = Array.from({ length: n }, () => new Float64Array(T + 1)), cross = Array(n).fill(null);
    moved.forEach(([x, y], k) => { q[3 * k] += x; q[3 * k + 1] += y; }); pos.set(q);
    for (const _ of Sim.march(q, v, m, [[0, n, 1]], 0.0025, 1, 1, T, (s, p) => pos.set(p, 3 * n * s), T));
    for (let s = 0; s <= T; s++) for (let k = 1; k < n; k++) {
      const o = 3 * n * s, a = o + 3 * k, d = [0, 1, 2].map(i => pos[a + i] - pos[o + i]), r2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + 0.0025; pull[k][s] = m[k] * Math.hypot(d[0], d[1]) / r2 ** 1.5;
      if (s && !cross[k] && pos[a + 2] * pos[a - 3 * n + 2] <= 0) cross[k] = { t: s / T, x: pos[a], y: pos[a + 1], px: pos[o], py: pos[o + 1] };
    }
    flown = { pos, pull, cross, order: cross.map((c, k) => [c, k]).filter(e => e[0]).sort((a, b) => a[0].t - b[0].t).map(e => e[1]) };
  }
  let to = null, back = null;
  function draw() {
    const { c, w, h } = fitted($('plane')), scale = Math.min(h * 0.62, w * 0.5), X = x => w / 2 + (x - half) * scale, Y = y => h * 0.52 - (y - 0.5) * scale, t = +$('when').value, S = Math.round(t * T), { pos, cross, pull, order } = flown; to = (x, y) => [X(x), Y(y)]; back = (x, y) => [x / scale, -y / scale];
    trace(c, aim.map(([x, y]) => [X(x), Y(y)]), '#e2d6e8', scale * 0.15);
    const seen = order.filter(k => k === chosen || Math.abs(cross[k].y - 0.5) * scale < h * 0.47 && Math.abs(cross[k].x - half) * scale < w * 0.47); for (const k of seen) { const p = cross[k]; trace(c, [[X(p.x), Y(p.y)], [X(p.px), Y(p.py)]], k === chosen ? BLUE : '#a9bfe8', k === chosen ? 2 : 1); }
    trace(c, Array.from({ length: S + 1 }, (_, s) => [X(pos[3 * n * s]), Y(pos[3 * n * s + 1])]), CORAL, Math.max(3, scale * 0.035));
    if (t < 1) for (let k = 1; k < n; k++) { const o = 3 * (n * S + k), near = Math.exp(-((pos[o + 2] / 0.8) ** 2)); c.globalAlpha = 0.25 + 0.75 * near; dot(c, X(pos[o]), Y(pos[o + 1]), 3 + 3 * near, INK); c.globalAlpha = 1; }
    for (const k of seen) dot(c, X(cross[k].x), Y(cross[k].y), k === chosen ? 9 : 6.5, BLUE);
    dot(c, X(pos[3 * n * S]), Y(pos[3 * n * S + 1]), 6, CORAL);
    const p = fitted($('pulses')), left = 2, right = p.w - 2, base = p.h - 24, high = Math.max(...order.map(k => Math.max(...pull[k]))), px = s => left + s / T * (right - left);
    p.c.strokeStyle = LINE; p.c.lineWidth = 1; p.c.beginPath(); p.c.moveTo(left, base + 0.5); p.c.lineTo(right, base + 0.5); p.c.stroke(); p.c.fillStyle = SOFT; p.c.textAlign = 'left'; p.c.fillText('Writing starts', left, p.h - 5); p.c.textAlign = 'right'; p.c.fillText('Writing ends', right, p.h - 5);
    for (const k of [...order.filter(k => k !== chosen), ...order.filter(k => k === chosen)]) { p.c.beginPath(); p.c.moveTo(px(0), base); for (let s = 0; s <= T; s += 3) p.c.lineTo(px(s), base - pull[k][s] / high * (base - 8)); p.c.lineTo(px(T), base); p.c.closePath(); p.c.fillStyle = k === chosen ? '#2a63c955' : '#2a63c914'; p.c.fill(); p.c.strokeStyle = k === chosen ? BLUE : '#8ea9de'; p.c.lineWidth = k === chosen ? 2 : 1; p.c.stroke(); }
    p.c.strokeStyle = CORAL; p.c.lineWidth = 1.5; p.c.beginPath(); p.c.moveTo(px(S), 2); p.c.lineTo(px(S), base); p.c.stroke();
  }
  const cv = $('plane'), nearest = e => { const r = cv.getBoundingClientRect(); let best = null, d = 26; for (const k of flown.order) { const [x, y] = to(flown.cross[k].x, flown.cross[k].y), g = Math.hypot(e.clientX - r.left - x, e.clientY - r.top - y); if (g < d) { d = g; best = k; } } return best; };
  cv.addEventListener('pointerdown', e => { const k = nearest(e); if (k === null) return; chosen = k; held = { x: e.clientX, y: e.clientY, from: [...moved[k]] }; cv.setPointerCapture(e.pointerId); draw(); });
  cv.addEventListener('touchstart', e => { if (nearest(e.touches[0]) !== null) e.preventDefault(); }, { passive: false });      // a finger on a point moves it; anywhere else it scrolls the page
  cv.addEventListener('pointermove', e => { if (!held) { cv.style.cursor = nearest(e) === null ? 'default' : 'grab'; return; } const [x, y] = back(e.clientX - held.x, e.clientY - held.y); moved[chosen] = [held.from[0] + x, held.from[1] + y]; fly(); draw(); });
  for (const e of ['pointerup', 'pointercancel']) cv.addEventListener(e, () => { held = null; });
  cv.addEventListener('keydown', e => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]; if (e.key === 'Enter') { const o = flown.order; chosen = o[(o.indexOf(chosen) + 1) % o.length]; } else if (d) { moved[chosen] = moved[chosen].map((x, i) => x + 0.02 * d[i]); fly(); } else return; e.preventDefault(); draw(); });
  $('when').oninput = draw; $('reset').onclick = () => { moved.forEach(p => { p[0] = p[1] = 0; }); $('when').value = 1; fly(); draw(); };
  fly(); chosen = flown.order[4]; draw(); return { draw, get flown() { return flown; }, move(k, x, y) { moved[k] = [x, y]; fly(); draw(); } };
}

// ---- the recorded solve ----
function recording(film) {
  const { looks } = film, last = looks.length - 1, slider = $('step'), aim = pairs(film.aim), half = film.advance / 2; slider.max = last; slider.value = calm ? last : 12; let playing = null;
  const says = l => l.stage === 0 ? 'First guess, no solving yet' : l.stage === 1 ? `Springs at 400, masses pull each other at ${Math.round(100 * l.coupling)}%` : l.stage === 2 ? `Springs loosened to ${l.spring}` : 'No springs: gravity alone';
  function draw() {
    const i = +slider.value, l = looks[i], { c, w, h } = fitted($('frame')), scale = Math.min(h * 0.56, w * 0.5), X = x => w / 2 + (x - half) * scale, Y = y => h * 0.52 - (y - 0.5) * scale, pen = pairs(l.pen).map(([x, y]) => [X(x), Y(y)]), goal = aim.map(([x, y]) => [X(x), Y(y)]);
    c.save(); c.beginPath(); c.rect(0, 0, w, h); c.clip(); trace(c, goal, '#e2d6e8', scale * 0.15); for (let k = 0; k < pen.length; k += 3) trace(c, [pen[k], goal[k]], CORAL, 1.25); for (const [x, y] of l.cross) dot(c, X(x), Y(y), 5, BLUE); trace(c, pen, GOLD, Math.max(3, scale * 0.045)); c.restore();
    $('stage').textContent = `${i} of ${last}. ${says(l)}`; mark(i);
  }
  // Average distance from the line, on a log scale because it shrinks two hundredfold.
  let mark = () => {};
  function graph() {
    const el = $('error'), W = el.clientWidth, H = el.clientHeight, L = 48, R = 8, T = 10, B = 26, x = i => L + i / last * (W - L - R), y = v => T + (Math.log10(1) - Math.log10(v)) / 3 * (H - T - B); el.replaceChildren(); el.setAttribute('viewBox', `0 0 ${W} ${H}`);
    for (const [v, t] of [[1, '100%'], [0.1, '10%'], [0.01, '1%'], [0.001, '0.1%']]) { el.append(svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: LINE }), svg('text', { x: L - 8, y: y(v) + 4, 'text-anchor': 'end' }, t)); }
    for (const [s, name] of [[1, 'Springs hold'], [2, 'Springs loosen'], [3, 'Gravity alone']]) { const a = looks.findIndex(l => l.stage === s), b = looks.findLastIndex(l => l.stage === s); if (a < 0) continue; if (s > 1) el.append(svg('line', { x1: x(a - 0.5), x2: x(a - 0.5), y1: T, y2: H - B, stroke: '#b9a8c2' })); if (x(b) - x(a) > 92) el.append(svg('text', { x: (x(a) + x(b)) / 2, y: H - 6, 'text-anchor': 'middle' }, name)); }
    el.append(svg('polyline', { points: looks.map((l, i) => `${x(i)},${y(clamp(l.off, 0.001, 1))}`).join(' '), fill: 'none', stroke: CORAL, 'stroke-width': 2, 'stroke-linejoin': 'round' })); const now = svg('circle', { r: 5, fill: CORAL, stroke: '#f6f0f8', 'stroke-width': 2 }); el.append(now);
    mark = i => { now.setAttribute('cx', x(i)); now.setAttribute('cy', y(clamp(looks[i].off, 0.001, 1))); };
  }
  const stop = () => { clearInterval(playing); playing = null; $('run').textContent = 'Play'; };
  slider.oninput = () => { stop(); draw(); };
  $('run').onclick = () => { if (playing) return stop(); if (+slider.value >= last) slider.value = 0; $('run').textContent = 'Pause'; playing = setInterval(() => { slider.value = +slider.value + 1; draw(); if (+slider.value >= last) stop(); }, 130); };
  graph(); draw(); return { draw() { graph(); draw(); } };
}

// ---- solving time against word length ----
// Processor seconds, DejaVu Sans, the start of "wordsmith". together: every run we made, from different first guesses.
// alone: solving each letter by itself (middle of three runs). join: making the solved letters hold in one gravity.
const TIMES = /*times*/{ word: 'wordsmith', together: [[5.1, 6.4, 7], [22.1, 58.7, 42], [54.9, 58.2, 252.4], [257, 174.7, 140.2], [276.6, 291, 286.7], [723.3]], alone: [5.1, 2.9, 1.6, 3.4, 5.1, 8.3, 1.2, 2.7, 2.1], join: [0, 0.5, 0.6, 0.9, 1.1, 1.6, 1.7, 1.9, 2.4] }/*times*/;
function growth() {
  const middle = a => { const s = [...a].sort((p, q) => p - q), k = s.length >> 1; return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2; }, rows = TIMES.join.map((join, i) => ({ n: i + 1, word: TIMES.word.slice(0, i + 1), runs: TIMES.together[i] ?? [], once: TIMES.alone.slice(0, i + 1).reduce((a, b) => a + b), join }));
  rows.forEach(r => { r.all = r.runs.length ? middle(r.runs) : null; r.one = r.once + r.join; }); const f = v => v === null ? 'Not run' : v < 10 ? v.toFixed(1) : Math.round(v).toLocaleString('en'), most = Math.max(...rows.flatMap(r => r.runs)), step = most > 900 ? 300 : most > 420 ? 200 : 100, top = Math.ceil(most / step) * step, done = rows.filter(r => r.all !== null), end = done.at(-1), far = rows.at(-1);
  function draw() {
    const el = $('chart'), W = el.clientWidth, H = el.clientHeight, L = 50, R = 18, T = 26, B = 44, x = n => L + (n - 1) / (rows.length - 1) * (W - L - R), y = v => T + (1 - v / top) * (H - T - B); el.replaceChildren(); el.setAttribute('viewBox', `0 0 ${W} ${H}`);
    for (let v = 0; v <= top; v += step) el.append(svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: LINE }), svg('text', { x: L - 9, y: y(v) + 4, 'text-anchor': 'end' }, v.toLocaleString('en')));
    el.append(svg('text', { x: 0, y: 11 }, 'Seconds of processor time')); for (const r of rows) el.append(svg('text', { x: x(r.n), y: H - 24, 'text-anchor': 'middle' }, r.n)); el.append(svg('text', { x: (L + W - R) / 2, y: H - 4, 'text-anchor': 'middle' }, 'Letters in the word'));
    const line = (list, get, color) => { el.append(svg('polyline', { points: list.map(r => `${x(r.n)},${y(get(r))}`).join(' '), fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round' })); for (const r of list) el.append(svg('circle', { cx: x(r.n), cy: y(get(r)), r: 4.5, fill: color, stroke: '#f6f0f8', 'stroke-width': 2 })); };
    for (const r of rows) for (const v of r.runs) el.append(svg('circle', { cx: x(r.n), cy: y(v), r: 3, fill: 'none', stroke: CORAL, opacity: 0.55 })); line(rows, r => r.one, BLUE); line(done, r => r.all, CORAL);
    el.append(svg('text', { class: 'name', x: x(end.n) + (end.n < rows.length - 1 ? 12 : -12), y: y(end.all) + 5, 'text-anchor': end.n < rows.length - 1 ? 'start' : 'end' }, `${f(end.all)} s for ${end.n} letters`), svg('text', { class: 'name', x: x(far.n) + 6, y: y(far.one) - 14, 'text-anchor': 'end' }, `${f(far.one)} s for ${far.n}`));
    const guide = svg('line', { y1: T, y2: H - B, stroke: '#a08fa8', visibility: 'hidden' }); el.append(guide); let at = null;
    const show = n => { at = clamp(n, 1, rows.length); const r = rows[at - 1], tip = $('tip'), row = (color, name, v) => { const d = document.createElement('div'), i = document.createElement('i'), b = document.createElement('b'); i.style.setProperty('--c', color); b.textContent = v; d.append(i, b, ` ${name}`); return d; }, head = document.createElement('div'); head.textContent = `${r.word}, ${r.n} letter${r.n > 1 ? 's' : ''}`; guide.setAttribute('x1', x(r.n)); guide.setAttribute('x2', x(r.n)); guide.setAttribute('visibility', 'visible'); tip.replaceChildren(head, row(CORAL, 'all at once', r.all === null ? 'Not run' : `${f(r.all)} s`), row(BLUE, 'one at a time', `${f(r.one)} s`)); tip.hidden = false; tip.style.transform = `translate(${clamp(x(r.n) + 14 + tip.offsetWidth > W ? x(r.n) - tip.offsetWidth - 14 : x(r.n) + 14, 0, W)}px,${T + 10}px)`; }, hide = () => { $('tip').hidden = true; guide.setAttribute('visibility', 'hidden'); at = null; };
    el.onpointermove = el.onpointerdown = e => show(Math.round((e.clientX - el.getBoundingClientRect().left - L) / (W - L - R) * (rows.length - 1)) + 1); el.onpointerleave = el.onblur = hide; el.onkeydown = e => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); show((at ?? (d > 0 ? 0 : rows.length + 1)) + d); } };
  }
  const table = $('times'), add = (tag, cells) => { const tr = document.createElement('tr'); for (const c of cells) { const e = document.createElement(tag); e.textContent = c; tr.append(e); } table.append(tr); }; add('th', ['Letters', 'All at once, every run (s)', 'Each letter alone (s)', 'Joining them (s)', 'One at a time, total (s)']); for (const r of rows) add('td', [r.n, r.runs.length ? r.runs.map(f).join(', ') : 'Not run', f(r.once), r.n > 1 ? f(r.join) : 'None', f(r.one)]);
  draw(); return { draw, rows };
}

// ---- a word in one gravity ----
function oneGravity(word) {
  const cv = $('word'), ink = Ink(cv); if (!ink) { $('one').hidden = true; return null; } const tilt = Tilt(cv, { sideways: true }), clock = Scene.Clock(false), it = Sim.flight([Scene.loner({ ...word, advance: word.width })], { softening: 0.05 }, { before: 0.9, after: 1.05 }); let S = null, seen = false, last = 0;
  const depth = Math.max(...word.q.map(q => Math.abs(q[2]))); new IntersectionObserver(e => { seen = e[0].isIntersecting; }).observe(cv);
  requestAnimationFrame(function frame(now) {
    requestAnimationFrame(frame); const dt = Math.min(0.05, (now - last) / 1000 || 0); last = now; if (!seen) return;
    if (!S) { const until = performance.now() + 14; while (performance.now() < until) { const r = it.next(); if (r.done) { S = Scene.show({ ...r.value, width: word.width, deep: depth }); break; } } }
    const { W, H } = ink.begin(SKY); tilt.step(dt); if (!S) return; clock.step(dt, !!tilt.held); const a = Math.abs(tilt.yaw), wide = word.width * Math.abs(Math.cos(a)) + 2 * depth * Math.sin(a);
    Scene.draw(S, ink, { x: W / 2, y: H / 2, scale: Math.min(W * 0.86 / wide, H * 0.34), yaw: tilt.yaw, t: clock.t });
  });
  return { get t() { return clock.t; }, get yaw() { return tilt.yaw; }, get ready() { return !!S; } };
}

(async () => {
  const chart = growth(), r = await fetch('demo.json'), { film, word } = await r.json(), figures = [chart, crossings(film), recording(film)], one = oneGravity(word);
  let wait; addEventListener('resize', () => { clearTimeout(wait); wait = setTimeout(() => figures.forEach(f => f.draw()), 120); }); document.fonts?.ready.then(() => figures.forEach(f => f.draw()));
  globalThis.discovery = { chart, cross: figures[1], one };
})();
}
