// Graphs to tune by hand, for the Parameters menu: points to drag, and an easing for each stretch between two of them, picked from a list or shaped with its two handles.
globalThis.Curve = (() => {
  const NS = 'http://www.w3.org/2000/svg', clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), html = (tag, to, text = '', o = {}) => { const e = Object.assign(document.createElement(tag), { textContent: text }, o); to.append(e); return e; };
  const node = (tag, to, o = {}) => { const e = document.createElementNS(NS, tag); set(e, o); to.append(e); return e; }, set = (e, o) => { for (const k in o) e.setAttribute(k, o[k]); };
  // Whatever is moved goes in steps of this: points in what the graph is in, handles in shares of the stretch they shape
  const STEP = 0.05, tidy = v => Math.round(1e4 * v) / 1e4, snap = v => tidy(Math.round(v / STEP) * STEP);
  // graphs: { name, note, toggle: [key, name, about], view(x) } each. K(): everything as it is set now. view gives what there is to show now, in x if given:
  //   x: [from, to]   every: between marks   say(x)   band: [from, to]   marks: [x, what]   now(): where the page is
  //   lanes: { name, color, note, off, up(v): 0 to 1, down(u): and back, marks: [v, text], axis: the same for when it is the only one shown, value(x),
  //            points: { id, name, say, value, x, y, label, move(x, y), added, remove() } where x or y is null if it has not changed, and no move if it stays where it is
  //            eases: { from, to, key, part, ease, first, put(ease), add(x) } between which points, and what to change for another easing there, or for a point at x }
  // change(some): what to change. tell(where, name, text), hush(): what the toggle does, while the pointer is on it.
  function create(box, { graphs, K, change, tell, hush }) {
    const tabs = html('div', box, '', { className: 'tabs' }), note = html('p', box), svg = node('svg', box, { role: 'group' }), back = node('g', svg), names = node('g', svg), line = node('line', svg, { class: 'now' }), ghost = node('circle', svg, { class: 'ghost', r: 4.5, opacity: 0 }), top = node('g', svg), foot = html('div', box, '', { className: 'eases' }), what = html('span', foot);
    const buttons = graphs.map((g, i) => { const b = html('button', tabs, g.name, { type: 'button' }); b.onclick = () => { on = i; alone(null); }; return b; });
    const every = html('button', tabs, 'Show all curves', { type: 'button', className: 'every' }), toggle = html('label', tabs), tick = html('input', toggle, '', { type: 'checkbox' }), says = html('span', toggle); every.onclick = () => alone(null); tick.onchange = () => { chosen[on] = null; change({ [graphs[on].toggle[0]]: tick.checked }); };
    const about = () => { const r = toggle.getBoundingClientRect(); tell({ x: r.left + r.width / 2, y: r.top + 8 }, graphs[on].toggle[1], graphs[on].toggle[2]); }; toggle.onpointerenter = tick.onfocus = about; toggle.onpointerleave = tick.onblur = hush;
    const picks = Object.keys(Ease.LIST).map(k => { const b = html('button', foot, k, { type: 'button' }); b.onclick = () => change(ease()[1].put(Ease.LIST[k])); return b; }), drop = html('button', foot, 'Remove point', { type: 'button', className: 'drop' }); drop.onclick = () => remove(find(marked));
    // chosen: which easing is being shaped, by its key and which part of it. marked: the added point last taken hold of. only: the one curve shown, if not all of them. pressed: what the pointer went down on.
    let on = 0, V = null, W = 0, H = 0, held = null, typed = null, marked = null, only = null, pressed = null, flipped = -1e9; const nodes = new Map(), labels = new Map(), chosen = graphs.map(() => null);
    const ease = () => { const c = chosen[on]; for (const [i, l] of V.lanes.entries()) for (const e of l.eases) if (c && e.key === c.key && e.part === c.part) return [i, e]; const e = V.lanes[0].eases.find(e => e.first) ?? V.lanes[0].eases[0]; chosen[on] = { key: e.key, part: e.part }; return [0, e]; };
    const L = 36, R = 16, T = 24, B = 20, GAP = 8, X = x => L + (x - V.x[0]) / (V.x[1] - V.x[0]) * (W - L - R), back2 = s => V.x[0] + (s - L) / (W - L - R) * (V.x[1] - V.x[0]), tall = () => (H - T - B - GAP * (V.lanes.length - 1)) / V.lanes.length, floor = i => T + (i + 1) * tall() + i * GAP, Y = (i, v) => floor(i) - tall() * V.lanes[i].up(v);
    // One curve by itself, or all of them
    function alone(name) { only = name; held = typed = marked = pressed = null; nodes.forEach(n => n.remove()); nodes.clear(); labels.forEach(n => n.remove()); labels.clear(); set(ghost, { opacity: 0 }); draw(); }
    const flip = name => { if (performance.now() - flipped < 350) return; flipped = performance.now(); alone(only ? null : name); };
    // Everything that can be taken hold of. A straight line has no handles: there is nothing to shape until another easing is picked.
    function grips() {
      const out = []; V.lanes.forEach((l, i) => l.points.forEach((p, k) => { const e = l.eases.find(e => e.from === k) ?? l.eases.find(e => e.to === k); if (!l.off) out.push({ ...p, id: `${l.name ?? ''}/${p.id}`, lane: i, pick: { key: e.key, part: e.part } }); }));
      const [i, e] = ease(), l = V.lanes[i], p = l.points[e.from], q = l.points[e.to]; if (!l.off && Array.isArray(e.ease) && Ease.name(e.ease) !== 'Linear' && Math.abs(q.y - p.y) > 1e-6) { const h = [0, 1].map(n => ({ x: p.x + (q.x - p.x) * e.ease[2 * n], y: p.y + (q.y - p.y) * e.ease[2 * n + 1] })); h.forEach((at, n) => out.push({ id: `h${n}`, lane: i, handle: n ? q : p, ...at, name: n ? 'Second handle' : 'First handle', say: `${Math.round(100 * e.ease[2 * n])}% along, ${Math.round(100 * e.ease[2 * n + 1])}% of the change`, value: `${Math.round(100 * e.ease[2 * n])}%, ${Math.round(100 * e.ease[2 * n + 1])}%`, step: [(q.x - p.x) * STEP, Math.abs(q.y - p.y) * STEP],
        move(x, y) { const to = [...e.ease]; if (x !== null && q.x > p.x) to[2 * n] = snap(clamp((x - p.x) / (q.x - p.x))); if (y !== null) to[2 * n + 1] = snap(clamp((y - p.y) / (q.y - p.y))); return e.put(to); } })); }
      return out;
    }
    let all = [];
    function draw() {
      if (box.hidden) return; V = graphs[on].view(held?.x); buttons.forEach((b, i) => b.setAttribute('aria-pressed', i === on)); if (V && only) V = { ...V, lanes: V.lanes.filter(l => l.name === only) }; every.hidden = !only; note.textContent = V && only ? V.lanes[0].note : graphs[on].note;
      const t = graphs[on].toggle; toggle.hidden = !t; if (t) { says.textContent = t[1]; tick.checked = K()[t[0]]; } if (!V) return;
      W = svg.clientWidth; H = svg.clientHeight; if (!W) return; set(svg, { viewBox: `0 0 ${W} ${H}` }); back.replaceChildren(); const [lane, e] = ease();
      if (V.band) { const [a, b] = V.band; node('rect', back, { class: 'band', x: X(a), y: T - 10, width: X(b) - X(a), height: H - T - B + 10 }); }
      for (const [i, [x, text]] of (V.marks ?? []).entries()) { node('line', back, { class: 'mark strong', x1: X(x), x2: X(x), y1: T - 10, y2: H - B }); const tight = !i && V.marks.length > 1 && X(V.marks[1][0]) - X(x) < 70; node('text', back, { x: X(x) + (tight ? 4 : 0), y: 10, 'text-anchor': tight ? 'end' : 'middle' }).textContent = text; }
      for (let x = Math.ceil(V.x[0] / V.every - 1e-9) * V.every; x <= V.x[1] + 1e-9; x += V.every) { node('line', back, { class: 'mark', x1: X(x), x2: X(x), y1: T, y2: H - B }); node('text', back, { x: X(x), y: H - 5, 'text-anchor': 'middle' }).textContent = V.say(x); }
      V.lanes.forEach((l, i) => {
        for (const [v, text] of only ? l.axis : l.marks) { node('line', back, { class: 'mark', x1: L, x2: W - R, y1: Y(i, v), y2: Y(i, v) }); node('text', back, { x: L - 6, y: Y(i, v) + 4, 'text-anchor': 'end' }).textContent = text; }
        if (l.name) {      // a curve's name shows it by itself, and all of them again
          let n = labels.get(l.name); if (!n) { labels.set(l.name, n = node('text', names, { class: 'lane', role: 'button', tabindex: 0 })); n.onclick = () => flip(l.name); n.onkeydown = e => { if (e.key !== 'Enter' && e.key !== ' ') return; e.preventDefault(); e.stopPropagation(); flip(l.name); labels.get(l.name)?.focus(); }; }
          set(n, { x: L + 6, y: Y(i, 1) + 12, fill: l.color, opacity: l.off ? 0.4 : 1, 'aria-pressed': !!only, 'aria-label': `Only ${l.name}` }); n.textContent = l.off ? `${l.name} (off)` : l.name;
        }
        const path = (a, b) => { let d = ''; const n = Math.max(1, Math.round((b - a) / 2)); for (let k = 0; k <= n; k++) { const s = a + (b - a) * k / n; d += `${k ? 'L' : 'M'}${s.toFixed(1)} ${Y(i, l.value(back2(s))).toFixed(1)}`; } return d; };
        node('path', back, { class: 'curve', d: path(L, W - R), stroke: l.color, opacity: l.off ? 0.25 : 0.55 });
        if (!l.off && i === lane) { const a = clamp(X(l.points[e.from].x), L, W - R), b = clamp(X(l.points[e.to].x), L, W - R); node('path', back, { class: 'curve pick', d: path(a, b), stroke: l.color }); }
      });
      all = grips(); if (!find(marked)) marked = null; const left = new Set(nodes.keys());
      for (const g of all) {
        left.delete(g.id); let n = nodes.get(g.id); if (!n) { nodes.set(g.id, n = node('g', top)); node('line', n); node('circle', n); node('text', n); n.onfocus = () => { if (!held) focus(g.id); }; n.onblur = () => { if (typed) { typed = null; draw(); } }; n.onkeydown = e => key(e, g.id); }
        const [stem, dot, text] = n.children, x = X(g.x), y = Y(g.lane, g.y), c = V.lanes[g.lane].color; set(n, { transform: `translate(${x.toFixed(1)} ${y.toFixed(1)})`, class: `${g.handle ? 'handle' : g.move ? 'point' : 'fixed'}${g.id === marked ? ' marked' : ''}`, style: `color:${c}`, 'aria-label': g.name, 'aria-valuetext': g.say, 'aria-valuenow': +g.x.toFixed(2), role: g.move ? 'slider' : 'img', ...(g.move ? { tabindex: 0 } : {}) });
        set(dot, { r: g.handle ? 5 : g.added ? 5.5 : g.move ? 6.5 : 3.5 }); if (g.handle) set(stem, { x2: X(g.handle.x) - x, y2: Y(g.lane, g.handle.y) - y }); // Its name, where there is room, and while it is moved its value too, out from under a finger
        const moved = g.id === (held?.id ?? typed); text.textContent = moved ? `${g.handle || g.added ? '' : g.name + ' '}${g.value}` : g.label && W > 560 ? g.name : ''; text.classList.toggle('moved', moved); const wide = 5.8 * text.textContent.length, up = moved && held?.touch, side = g.label === 'beside' && !up && x + 6 + wide < W, under = g.label === 'under' && !up;
        set(text, { y: up ? Math.max(-30, 10 - y) : under || y < T + 16 ? 22 : side ? -9 : -13, x: side ? 6 : under ? Math.max(8, L + wide + 6 - x) : clamp(0, Math.max(L + 40, wide / 2 + 2) - x, W - Math.max(R + 40, wide / 2 + 2) - x), 'text-anchor': side ? 'start' : under ? 'end' : 'middle' });
      }
      for (const id of left) { nodes.get(id).remove(); nodes.delete(id); }
      const l = V.lanes[lane], a = l.points[e.from], b = l.points[e.to], flat = Math.abs(a.y - b.y) < 1e-6, name = Ease.name(e.ease); what.textContent = `${a.name} → ${b.name}${flat ? ' (flat)' : name ? '' : ' (custom)'}`; picks.forEach((b, i) => { b.setAttribute('aria-pressed', !flat && Object.keys(Ease.LIST)[i] === name); b.disabled = !!l.off || flat; }); drop.hidden = !marked; step();
    }
    const step = () => { const x = V?.now?.(); if (!(x >= V?.x[0] && x <= V.x[1])) return set(line, { opacity: 0 }); set(line, { opacity: 1, x1: X(x), x2: X(x), y1: T - 8, y2: H - B }); };
    const find = id => all.find(g => g.id === id), choose = p => { chosen[on] = { key: p.key, part: p.part }; };
    const focus = id => { const g = find(id); if (!g) return; if (!g.handle) { choose(g.pick); marked = g.added ? id : null; draw(); } };
    function remove(g) { if (!g?.added) return; const r = g.remove(); choose(r); marked = typed = null; change(r.set); }
    function add({ lane, point }) { choose(point); const id = `${V.lanes[lane].name ?? ''}/${point.id}`; set(ghost, { opacity: 0 }); marked = null; change(point.set); nodes.get(id)?.focus({ preventScroll: true }); marked = typed = id; draw(); }
    function key(e, id) {
      const g = find(id); if (g?.added && (e.key === 'Delete' || e.key === 'Backspace')) { e.preventDefault(); e.stopPropagation(); return remove(g); }
      const k = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]; if (!g?.move || !k) return; e.preventDefault(); e.stopPropagation(); const far = e.shiftKey ? 5 : 1, [dx, dy] = g.step ?? [STEP, STEP]; typed = id;
      change(g.move(k[0] ? g.x + k[0] * far * dx : null, k[1] ? g.y + k[1] * far * dy : null));
    }
    box.addEventListener('keydown', e => { if (e.key === 'Escape' && only) { e.stopPropagation(); alone(null); } });
    const place = e => { const r = svg.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }, away = (g, x, y) => Math.hypot(X(g.x) - x, Y(g.lane, g.y) - y);
    const near = (x, y, reach) => { let best = null, d = reach; for (const g of all) if (g.move) { const f = away(g, x, y) + (g.handle ? 2 : 0); if (f < d) { d = f; best = g; } } return best; };
    // Where on a curve that is, if it is on one, and the point that would go there, if there is room for it
    function spot(x, y, reach) {
      let best = null, d = reach; V.lanes.forEach((l, i) => { if (l.off) return; let was = null; for (let s = Math.max(L, x - reach); s <= Math.min(W - R, x + reach); s++) { const v = Y(i, l.value(back2(s))), f = Math.hypot(s - x, was !== null && (y - v) * (y - was) <= 0 ? 0 : v - y); if (f < d) { d = f; best = { lane: i, x: back2(s) }; } was = v; } });
      if (!best) return null; const l = V.lanes[best.lane], point = l.eases.find(e => best.x >= l.points[e.from].x && best.x <= l.points[e.to].x)?.add(best.x); return point ? { ...best, point } : null;
    }
    svg.onpointerdown = e => {
      if (!V || e.button) return; const [x, y] = place(e), touch = e.pointerType === 'touch', g = near(x, y, touch ? 30 : 16), label = e.target.closest?.('.lane') ? [...labels].find(([, n]) => n === e.target)?.[0] : null; e.preventDefault(); if (typed) { typed = null; draw(); }
      pressed = { at: [x, y], label, taken: !!g && away(g, x, y) < (g.handle ? 7 : touch ? 18 : 10), spot: spot(x, y, touch ? 16 : 9) }; svg.setPointerCapture(e.pointerId);
      if (!g) { if (label) return; const i = clamp(Math.floor((y - T + GAP / 2) / (tall() + GAP)), 0, V.lanes.length - 1), l = V.lanes[i], s = l.eases.find(q => x >= X(l.points[q.from].x) && x <= X(l.points[q.to].x)); if (s) { choose(s); marked = null; draw(); } return; }
      held = { id: g.id, touch, x: V.x, at: [x, y], from: [X(g.x), Y(g.lane, g.y)], way: [false, false] }; nodes.get(g.id)?.focus({ preventScroll: true }); if (!g.handle) { choose(g.pick); marked = g.added ? g.id : null; } draw();
    };
    svg.onpointermove = e => {
      if (!V) return; const [x, y] = place(e); if (pressed && Math.hypot(x - pressed.at[0], y - pressed.at[1]) > 4) pressed = null;
      if (!held) { if (e.pointerType === 'touch') return; const g = near(x, y, 16), taken = g && away(g, x, y) < (g.handle ? 7 : 10), label = e.target.closest?.('.lane'), s = taken || label && !only ? null : spot(x, y, 9); svg.style.cursor = s ? 'copy' : g ? 'grab' : ''; set(ghost, s ? { opacity: 0.75, cx: X(s.point.x), cy: Y(s.lane, s.point.y), fill: V.lanes[s.lane].color } : { opacity: 0 }); return; }
      const g = find(held.id), d = [x - held.at[0], y - held.at[1]]; if (!g) return; held.way = held.way.map((w, k) => w || Math.abs(d[k]) > 3); if (!held.way.some(Boolean)) return; pressed = null; svg.style.cursor = 'grabbing'; set(ghost, { opacity: 0 });      // a point dragged one way does not stray the other
      const l = V.lanes[g.lane]; change(g.move(held.way[0] ? V.x[0] + (held.from[0] + d[0] - L) / (W - L - R) * (V.x[1] - V.x[0]) : null, held.way[1] ? l.down(clamp((floor(g.lane) - held.from[1] - d[1]) / tall())) : null));
    };
    svg.onpointerleave = () => { if (!held) set(ghost, { opacity: 0 }); };
    // A click, which is a press that went nowhere, adds a point to the curve it is on
    svg.onpointerup = () => { const p = pressed; pressed = null; if (held) { held = null; svg.style.cursor = ''; draw(); } if (!p || p.taken) return; if (p.label && !(only && p.spot)) flip(p.label); else if (p.spot) add(p.spot); };
    svg.onpointercancel = () => { pressed = null; if (held) { held = null; svg.style.cursor = ''; draw(); } };
    new ResizeObserver(draw).observe(svg); return { draw, step };
  }
  return { create, STEP, snap, tidy };
})();
