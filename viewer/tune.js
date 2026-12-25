// The Parameters menu of the home page, which typing "debug" brings up: graphs for what happens over time (curve.js), sliders for the rest. Everything acts at once.
// What each one means is in pace.js, guise.js and world.js.
globalThis.Tune = (() => {
  const times = v => `${v.toFixed(2)}×`, part = v => `${Math.round(100 * v)}%`, secs = v => `${v.toFixed(2)} s`, clamp = (x, a, b) => Math.min(b, Math.max(a, x)), fine = v => Math.round(200 * v) / 200;
  // name, what it is called, least, most, step, how to say it, and what shows on hover. A switch has no least, most or step, but says which others mean nothing while it is off
  const DIALS = [
    ['Every other line', '', [
      ['leave', 'Lets go this high up', 32, 70, 1, v => `${v}`, 'How far a line rises after it is written before it flies apart, in heights of a small letter. Higher: lines stay whole until nearer the top of the window. Does nothing while lines let go when readable.'],
    ]],
    ['Masses that pull the pens', 'They steer the writing and never write themselves', [
      ['massChange', 'Masses change', , , , v => v ? 'On' : 'Off', 'Whether these masses change color, brightness, size and tail while their letter is written. Off: they look like any other speck from start to finish, and their curve and the grayed-out setting do nothing.', ['massTail']],
      ['tail', 'Tail of a free mass', 0.01, 0.6, 0.01, secs, 'How long a trail every loose speck leaves, pens included before and after they write. Higher: longer streaks, so you see more of the motion.'],
      ['massTail', 'Tail near its letter', 0.005, 0.6, 0.005, v => `${v.toFixed(3)} s`, 'How long the trails of the masses around a letter are while it is written. Higher: longer streaks around the words.'],
    ]],
    ['Scroll and its arrow', 'In real seconds, because t stands still while they show up', [
      ['cueAfter', 'Show up after', 0, 10, 0.1, secs, 'How long the title has been there to read before the word scroll and its arrow show up. Until then their pens look like any other speck. Click Asterization at the top left to play it again.'],
      ['cueOver', 'Take this long', 0.1, 5, 0.1, secs, 'Over how long they turn from specks into writing: their color, their width and the ink behind them all grow at once. Higher: they come in more gently.'],
    ]],
    ['Page', '', [
      ['wave', 'Letters ride a wave', , , , v => v ? 'On' : 'Off', 'Whether letters sit at different depths, on a slow wave through the page, which shows when you drag to the side. Off: the page is flat. The colors stay as they are, though they come from that wave.', []],
      ['opening', 'Opening slows down over', 0.1, 4, 0.1, secs, 'How gradually t itself comes to a stop where the title can be read, as the opening plays. The graphs are drawn over t, so they stay as they are, and everything on the page slows down on top of them. Higher: it starts slowing earlier and takes longer. Click Asterization at the top left to play it again.'],
      ['stops', 'Eases into stops over', 0, 0.5, 0.01, part, 'How softly scrolling slows into each stop and picks up after it, as a share of the window\'s height. At 0% the page stops and starts at once.'],
      ['back', 'Camera returns in', 0.3, 12, 0.1, secs, 'Restitution: how long the view takes to get back to straight-on after you drag it and let go, from a quarter turn or more. Less from nearer. Higher: a slower return. Low: it comes back so fast that it swings a little past and settles.'],
    ]],
  ];
  // How far the points of the graphs go: as far as there is a recording to play and a graph to show it. Only the next point stops one short of that, a step before it gets there.
  const LIMITS = {
    titleStart: [0.05, 15.9], titleFirst: [0, 6.5], titleRead: [0.1, 16], titleSlow: [0, 6.5], titleOut: [-9, 25], titleGo: [0, 6.5],
    lineFirst: [0, 6.5], creep: [0, 100], lift: [0.05, 10], pace: [0, 4],
    ...Object.fromEntries(['pen', 'width', 'mass'].flatMap(k => ['From', 'To', 'Back', 'Gone'].map(p => [k + p, [-20, 20]]))), tailFrom: [-20, 0.88], inkBack: [0.9, 20], inkGone: [0.9, 20],
  }, { STEP, snap, tidy } = Curve;
  // Where a point is moved to, in steps, no less than lo and no more than hi. All of that is as on the graph, where what is kept starts from zero.
  const to = (k, v, lo = -Infinity, hi = Infinity, zero = 0) => { lo = Math.max(lo, LIMITS[k][0] + zero); hi = Math.min(hi, LIMITS[k][1] + zero); const a = Math.ceil(lo / STEP - 1e-6) * STEP, b = Math.floor(hi / STEP + 1e-6) * STEP; return { [k]: tidy((a > b ? clamp(v, lo, hi) : clamp(snap(v), a, b)) - zero) }; };
  // Speeds from standing still to six times that of writing, with room for the slow ones
  const TOP = Math.log1p(65), SPEED = { up: v => Math.log1p(10 * clamp(v, 0, 6.5)) / TOP, down: u => Math.expm1(u * TOP) / 10, marks: [[0, '0'], [0.1, '0.1×'], [1, '1×'], [5, '5×']] };
  // The same for how fast, where what is kept is that many times as much
  const fast = (k, y, many = 1) => y === null ? {} : { [k]: tidy(clamp(snap(y) * many, ...LIMITS[k])) };
  // The points someone added, among the ones that have a name. An easing with points of its own (ease.js) is as many here, one after the other. An easing's get and put go from the x that is kept to that of the
  // graph and back, zero is where steps are counted from, least how far back its first point can go, if that is further than where it starts now, level(y) is what to keep for how high a point is, and tells(x, y) what it says. add(x) is what adding a point there takes, if there is room for one.
  const same = v => v, exact = v => Math.round(1e6 * v) / 1e6;
  function grow({ points: named, eases, level, tells, ...lane }) {
    const points = [], stretches = []; let count = 0;
    named.forEach((p, i) => {
      points.push({ ...p, id: i }); const e = eases.find(e => e.from === i); if (!e) return; const { key, ease, get = same, put = same, zero = 0, least, first } = e, q = named[i + 1], start = points.length - 1, list = ease.points ?? [], each = ease.points ? ease.eases : [ease];
      const keep = (points, eases) => ({ [key]: points.length ? { points, eases } : eases[0] }), step = (x, lo, hi) => { const a = Math.ceil((lo - zero) / STEP + 1 - 1e-6) * STEP, b = Math.floor((hi - zero) / STEP - 1 + 1e-6) * STEP; return a > b + 1e-9 ? null : clamp(snap(x - zero), a, b) + zero; };
      list.forEach(([kept, y], n) => { const x = clamp(get(kept), p.x, q.x), k = start + 1 + n; points.push({ id: `${key}/${n}`, name: `Point ${++count}`, added: true, x, y, ...tells(x, y),
        move: (x, y) => { const to = x === null ? null : step(x, !n && least ? least - STEP : points[k - 1].x, points[k + 1].x); return keep(list.map((v, m) => m === n ? [to === null ? v[0] : exact(put(to)), y === null ? v[1] : level(y)] : v), each); },
        remove() { const a = points[k - 1], b = points[k + 1], one = Ease.join(each[n], each[n + 1], (x - a.x) / Math.max(1e-6, b.x - a.x), Math.abs(b.y - a.y) < 1e-6 ? undefined : (y - a.y) / (b.y - a.y)); return { set: keep(list.filter((_, m) => m !== n), [...each.slice(0, n), Ease.LIST[Ease.name(one)] ?? one, ...each.slice(n + 2)]), key, part: n }; } }); });
      each.forEach((ease, n) => stretches.push({ from: start + n, to: start + n + 1, key, part: n, ease, first: first && !n, put: e => keep(list, each.map((v, m) => m === n ? e : v)),
        add(x) { const a = points[start + n], b = points[start + n + 1], at = step(x, a.x, b.x); if (at === null) return null; const u = (at - a.x) / (b.x - a.x), y = exact(a.y + (b.y - a.y) * Ease.at(ease, u)); return { x: at, y, id: `${key}/${n}`, key, part: n + 1, set: keep([...list.slice(0, n), [exact(put(at)), y], ...list.slice(n)], [...each.slice(0, n), ...Ease.split(ease, u), ...each.slice(n + 1)]) }; } }));
    });
    // The ones with a name stop next to those as they do next to each other
    return { ...lane, eases: stretches, points: points.map((p, k) => { if (p.added || !p.move) return p; const lo = points[k - 1]?.added ? points[k - 1].x + STEP : -Infinity, hi = points[k + 1]?.added ? points[k + 1].x - STEP : Infinity; return { ...p, move: (x, y) => p.move(x === null ? null : lo > hi ? p.x : clamp(x, lo, hi), y) }; }) };
  }
  const speeds = { ...SPEED, level: y => clamp(snap(y), 0, 6.5), tells: (x, y) => ({ say: `${secs(x)} at ${times(y)}`, value: `${secs(x)}, ${times(y)}` }) };
  // K(): everything as it is set now. clocks(): see world.js
  const GRAPHS = (K, clocks) => [
    { name: 'Title', toggle: ['titleAtOnce', 'Lets go when readable', 'Makes "Readable" and "Lets go" the same point: the title is complete for just a moment, then drifts apart by its own gravity, picking up speed by itself. Off: it lingers until "Lets go".'], note: 'How fast the title moves, over the t at the bottom left. It always opens at 1×. Click the line to add a point.', view(x) {
      const now = clocks(), k = K(); if (!now) return null; const { title: c, late, turn } = now, at = t => t + late, start = c.from + late, read = c.read + late;
      return { x: x ?? [0, Math.max(14, 2 * Math.ceil((at(c.out) + 1) / 2))], every: 2, say: t => `${t}`, now: () => { const n = clocks(); return n.t + n.late; }, lanes: [grow({ color: '#ffd36b', ...speeds, value: t => Pace.shown(c, t - late), points: [
        { name: 'Opening', x: 0, y: 1, say: `at ${times(1)}`, value: times(1) },
        { name: 'Writing starts', label: 'under', x: start, y: c.g0, say: `t = ${secs(start)} at ${times(c.g0)}`, value: `${secs(start)}, ${times(c.g0)}`, move: (x, y) => ({ ...(x === null ? {} : to('titleStart', x, STEP, read - STEP)), ...fast('titleFirst', y) }) },
        { name: c.once ? 'Readable, lets go' : 'Readable', label: 'beside', x: read, y: c.slow, say: `t = ${secs(read)} at ${times(c.slow)}`, value: `${secs(read)}, ${times(c.slow)}`, move: (x, y) => ({ ...(x === null ? {} : to('titleRead', x, start + STEP, c.once ? 16 : at(c.out) - STEP)), ...fast('titleSlow', y) }) },
        ...(c.once ? [] : [{ name: 'Lets go', label: true, x: at(c.out), y: c.go, say: `t = ${secs(at(c.out))} at ${times(c.go)}`, value: `${secs(at(c.out))}, ${times(c.go)}`, move: (x, y) => ({ ...(x === null ? {} : to('titleOut', x, read + STEP, Infinity, turn)), ...fast('titleGo', y) }) }]),
      ], eases: [{ from: 0, key: 'titleLead', ease: k.titleLead }, { from: 1, key: 'titleIn', ease: k.titleIn, first: true }, ...(c.once ? [] : [{ from: 2, key: 'titleUp', ease: k.titleUp }])] })] };
    } },
    { name: 'Every other line', toggle: ['lineAtOnce', 'Lets go when readable', 'Makes "Readable" and "Lets go" the same point: each line is complete for just a moment, then flies apart. The last lines on the page always stay. Off: lines linger until "Lets go".'], note: 'The same for every other line, in seconds since its writing starts, shown for one heading. Long before that it moves with everybody, at 1×.', view(x) {
      const now = clocks(), k = K(); if (!now) return null; const { line: c, tau } = now, since = t => t - c.from, creep = y => fast('creep', y, c.calm / tau);
      return { x: x ?? [since(c.slows), Math.max(9, Math.ceil(since(c.out) + 1))], every: 1, say: t => `${t}`, now: () => clocks().t - c.from, lanes: [grow({ color: '#ffd36b', ...speeds, value: t => Pace.shown(c, c.from + t), points: [
        { name: 'Before', x: since(c.slows), y: 1, say: `at ${times(1)}, as everybody`, value: times(1) },
        { name: 'Writing starts', label: 'under', x: 0, y: c.g0, say: `at ${times(c.g0)}`, value: times(c.g0), move: (x, y) => fast('lineFirst', y) },
        { name: c.once ? 'Readable, lets go' : 'Readable', label: 'beside', x: since(c.read), y: c.slow, say: `at ${times(c.slow)}, ${part(k.creep)} of a letter while you read`, value: times(c.slow), move: (x, y) => creep(y) },
        ...(c.once ? [] : [{ name: 'Picks up', label: true, x: since(c.out - c.rise), y: c.slow, say: `${secs(c.rise)} before it lets go`, value: `${secs(c.rise)} before, ${times(c.slow)}`, move: (x, y) => ({ ...(x === null ? {} : to('lift', since(c.out) - x, STEP, 0.98 * c.gap)), ...creep(y) }) },
        { name: 'Lets go', label: true, x: since(c.out), y: c.go, say: `at ${times(c.go)}`, value: times(c.go), move: (x, y) => fast('pace', y, 7 / 6 / tau) }]),
      ], eases: [{ from: 0, key: 'lineLead', ease: k.lineLead, least: -20 }, { from: 1, key: 'lineIn', ease: k.lineIn, first: true, get: v => v * since(c.read), put: x => x / since(c.read) }, ...(c.once ? [] : [
        { from: 2, key: 'lineStay', ease: k.lineStay, get: v => since(c.read) + v * c.gap, put: x => (x - since(c.read)) / c.gap }, { from: 3, key: 'lineUp', ease: k.lineUp, zero: since(c.out), get: v => since(c.out) + v * c.rise / k.lift, put: x => (x - since(c.out)) * k.lift / c.rise }])] })] };
    } },
    { name: 'Pens and masses', note: 'What they look like: in seconds before a letter\'s writing starts, then by how much of it is written. The dashed line is where the title is now.', view(x) {
      const k = K(), rows = { up: v => v, down: u => u, marks: [], axis: [0, 0.25, 0.5, 0.75, 1].map(v => [v, part(v)]), level: y => clamp(snap(y), 0, 1), tells: (x, y) => ({ say: `${x < 0 ? `${secs(-x)} before writing starts` : `at ${part(x)} written`}, ${part(y)}`, value: `${x < 0 ? `${x.toFixed(2)} s` : `${part(x)} written`}, ${part(y)}` }) }, tell = v => v < 0 ? `${v.toFixed(2)} s` : `${Math.round(100 * v)}%`, say = v => ({ say: v < 0 ? `${secs(-v)} before writing starts` : `at ${part(v)} written`, value: tell(v) });
      const lane = (name, color, [a, b, c, d], own, note, names, full) => grow({ name, color, note: `${note} Across: seconds before writing starts, then how much is written.`, ...rows, value: t => { const B = full ?? k[b]; return Ease.run(k[own + 'In'], t, k[a], 0, B, 1) * Ease.run(k[own + 'Stay'], t, B, 1, k[c], 1) * Ease.run(k[own + 'Out'], t, k[c], 1, k[d], 0); }, points: [
        { name: names[0], x: k[a], y: 0, ...say(k[a]), move: x => x === null ? {} : to(a, x, -9, (full ?? k[b]) - STEP) }, { name: names[1], x: full ?? k[b], y: 1, ...say(full ?? k[b]), ...(full ? {} : { move: x => x === null ? {} : to(b, x, k[a] + STEP, k[c]) }) },
        { name: names[2], x: k[c], y: 1, ...say(k[c]), move: x => x === null ? {} : to(c, x, full ?? k[b], k[d] - STEP) }, { name: names[3], x: k[d], y: 0, ...say(k[d]), move: x => x === null ? {} : to(d, x, k[c] + STEP) },
      ], eases: ['In', 'Stay', 'Out'].map((e, from) => ({ from, key: own + e, ease: k[own + e] })) });
      const ends = ['penFrom', 'widthFrom', 'massFrom', 'tailFrom'].map(n => k[n]), last = ['penGone', 'widthGone', 'massGone', 'inkGone'].map(n => k[n]);
      return { x: x ?? [Math.min(-5, ...ends) - 0.1, Math.max(1.6, ...last) + 0.1], every: 1, say: t => t < -0.01 ? `${Math.round(t)} s` : `${Math.round(100 * t)}%`, band: [0.99, 1.05], marks: [[0, 'writing starts'], [1, 'readable']], now: () => { const n = clocks(); return n ? Pace.stage(n.title, n.t) : NaN; }, lanes: [
        lane('Pen color', '#ffd36b', ['penFrom', 'penTo', 'penBack', 'penGone'], 'pen', '0% looks like any loose speck, 100% is a pen\'s full color and brightness.', ['Color starts', 'Color is full', 'Color starts to fade', 'Color is gone']),
        lane('Pen width', '#ffa566', ['widthFrom', 'widthTo', 'widthBack', 'widthGone'], 'width', '0% is as thin as any loose speck, 100% is the full width of the stroke.', ['Width starts to grow', 'Width is full', 'Width starts to shrink', 'Is thin again']),
        lane('Pen tail', '#ff6d5e', ['tailFrom', null, 'inkBack', 'inkGone'], 'tail', '0% is the tail of a free mass, 100% reaches back to where the stroke starts.', ['Tail starts to grow', 'Tail is the whole stroke', 'Tail starts to shorten', 'Tail is short again'], Guise.FULL),
        { ...lane('Mass color', '#c5b1cd', ['massFrom', 'massTo', 'massBack', 'massGone'], 'mass', '0% looks like any loose speck, 100% is how a mass looks near its letter.', ['Color starts to change', 'Color has changed', 'Starts to change back', 'Has changed back']), off: !k.massChange },
      ] };
    } },
  ];
  const KEY = 'asterize-page', OLD = ['asterize-settings', 'asterize-parameters'], alike = (a, b, by = 1e-9) => typeof a === 'number' ? Math.abs(a - b) < by : Array.isArray(a) && Array.isArray(b) ? a.length === b.length && a.every((v, i) => alike(v, b[i], 1e-3)) : a?.points && b?.points ? alike(a.points, b.points) && alike(a.eases, b.eases) : a === b;
  // The title used to be readable 3.75 s sooner, and everything after it with that. When it lets go is counted from there
  const later = s => 'titleOut' in s ? { ...s, titleOut: fine(s.titleOut - 3.75) } : s;
  // What was saved in this tab before there were graphs, in their terms
  const older = ({ titleEnd: e, titleEase, titlePace: p, titleLift: l, ease, ...s }) => { if ([e, titleEase, p, l, ease].every(v => v === undefined)) return s; if (e !== undefined) Object.assign(s, { titleStart: fine(Math.max(0, e - 5)), titleRead: fine(e + 0.7) }); if (p !== undefined) s.titleGo = Math.max(0.25, 5 * p); if (l !== undefined) s.titleUp = [0.55, 0, 0.85, clamp(0.6 * (l - 0.5), 0, 1)]; if ('lift' in s) s.lift = Math.min(3, 4 * s.lift); return s; };
  // Color and width used to be one
  const both = s => ({ ...s, ...Object.fromEntries(Object.entries(s).filter(([k]) => /^pen[A-Z]/.test(k)).map(([k, v]) => [k.replace('pen', 'width'), v])) });
  // These curves had a point where they started to slow down, and were at 1 until then. Now that is one like any that people add, unless all of it is at 1 anyway, or nobody had touched it.
  function opening({ titleSlows, titleTop, lineSlows, lineTop, ...s }, SET) {
    const { titleStart, titleFirst, titleLead, lineFirst, lineLead } = { ...SET, ...s }, on = (key, lead, first, x, top = 1) => { if (top !== 1 || first !== 1 || lead.points) s[key] = { points: [[x, top], ...lead.points ?? []], eases: [top === 1 ? Ease.LIST.Linear : 'hold', ...lead.points ? lead.eases : [lead]] }; };
    if ((titleSlows ?? titleTop) !== undefined && !(titleSlows < STEP || titleSlows > titleStart - STEP)) on('titleLead', titleLead, titleFirst, titleSlows ?? 0.4, titleTop);
    if ([lineSlows, lineTop, s.lineFirst, s.lineLead].some(v => v !== undefined)) on('lineLead', lineLead, lineFirst, -(lineSlows ?? 1), lineTop); return s;
  }
  // use(changes) puts them to work. SET: what they all are to begin with. graphs: where those go.
  function create(panel, button, { SET, use, graphs, clocks }) {
    const kept = key => JSON.parse(sessionStorage.getItem(key)); let set = {}; try { set = Object.fromEntries(Object.entries(kept(KEY) ?? later(kept('asterize-curves') ?? opening(kept(OLD[0]) ?? both(older(kept(OLD[1]) ?? {})), SET))).filter(([k, v]) => k in SET && !alike(v, SET[k]))); } catch { }      // as long as this tab is open
    const rows = [], el = (tag, to, text = '', o = {}) => { const e = Object.assign(document.createElement(tag), { textContent: text }, o); to.append(e); return e; };
    const show = by => { rows.forEach(({ name, input, out, say, row }) => { const v = set[name] ?? SET[name]; if (input.type === 'checkbox') input.checked = v; else if (by !== input) input.value = v; out.textContent = say(v); if (input.type === 'range') input.setAttribute('aria-valuetext', out.textContent); row.classList.toggle('changed', name in set); const idle = rows.some(r => r.rules?.includes(name) && !(set[r.name] ?? SET[r.name])) || name === 'leave' && !!set.lineAtOnce; input.disabled = idle; row.classList.toggle('idle', idle); }); graph.draw(); };
    const change = (some, by) => { for (const k in some) if (alike(some[k], SET[k])) delete set[k]; else set[k] = some[k]; try { sessionStorage.setItem(KEY, JSON.stringify(set)); } catch { } use(set); show(by); };
    // What a parameter does: beside its slider or, where there is no room, above the menu, and above a point of a graph. It stays while the slider is in use, and goes with it when the menu scrolls.
    const tip = el('div', panel.parentNode, '', { id: 'tip', role: 'tooltip', hidden: true }), hush = () => { tip.hidden = true; }; let row = null;
    const place = () => {
      const p = panel.getBoundingClientRect(), r = row.getBoundingClientRect(), h = tip.offsetHeight, beside = p.left > tip.offsetWidth + 16;
      tip.style.left = `${beside ? p.left - tip.offsetWidth - 10 : Math.max(8, p.right - tip.offsetWidth)}px`; tip.style.top = `${Math.max(8, beside ? Math.min(r.top, innerHeight - h - 8) : p.top - h - 8)}px`;
    }, tell = (of, about) => { row = of; tip.textContent = about; tip.hidden = false; place(); }, used = () => row?.matches(':hover,:focus-within');
    const point = ({ x, y }, title, about) => { row = null; tip.replaceChildren(); el('strong', tip, title); el('span', tip, about); tip.hidden = false; tip.style.left = `${clamp(x - tip.offsetWidth / 2, 8, document.documentElement.clientWidth - tip.offsetWidth - 8)}px`; tip.style.top = `${y > tip.offsetHeight + 26 ? y - tip.offsetHeight - 18 : y + 22}px`; };
    const all = () => ({ ...SET, ...set }), graph = Curve.create(graphs, { graphs: GRAPHS(all, clocks), K: all, change, tell: point, hush });
    panel.addEventListener('scroll', () => { if (tip.hidden || !row) return; const p = panel.getBoundingClientRect(), r = row.getBoundingClientRect(); if (used() && r.bottom > p.top + 50 && r.top < p.bottom) place(); else hush(); }); addEventListener('pointerup', () => { if (row && !used()) hush(); });
    const head = el('div', panel, '', { className: 'head' }); el('strong', head, 'Parameters'); const copy = el('button', head, 'Copy', { type: 'button', title: 'Copy the ones you changed' }), reset = el('button', head, 'Reset', { type: 'button', title: 'Back to how it was' });
    for (const [name, note, dials] of DIALS) {
      const group = el('fieldset', panel); el('legend', group, name); if (note) el('p', group, note);
      for (const [name, label, min, max, step, say, about, rules] of dials) { const row = el('label', group); el('span', row, label); const out = el('output', row), input = el('input', row, '', rules ? { type: 'checkbox' } : { type: 'range', min, max, step }); if (rules) row.className = 'switch'; input.oninput = () => { const v = rules ? input.checked : +input.value; change({ [name]: !rules && Math.abs(v - SET[name]) < step / 2 ? SET[name] : v }, input); }; input.setAttribute('aria-describedby', 'tip'); row.onpointerenter = input.onfocus = () => tell(row, about); row.onpointerleave = e => { if (!e.buttons && document.activeElement !== input) hush(); }; input.onblur = hush; rows.push({ name, input, out, say, row, rules }); }
    }
    copy.onclick = async () => { const text = JSON.stringify(set, null, 1); try { await navigator.clipboard.writeText(text); copy.textContent = 'Copied'; } catch { prompt('Copy these', text); } setTimeout(() => { copy.textContent = 'Copy'; }, 1500); };
    reset.onclick = () => { document.activeElement?.blur(); set = {}; change({}); };
    const open = yes => { panel.hidden = graphs.hidden = !yes; hush(); button.setAttribute('aria-expanded', yes); if (yes) show(); }; button.onclick = () => open(panel.hidden); if (Object.keys(set).length) use(set);
    return { open, show, step: () => { if (!graphs.hidden) graph.step(); }, get changed() { return Object.keys(set).length; } };
  }
  return { DIALS, LIMITS, GRAPHS, opening, later, alike, create };
})();
