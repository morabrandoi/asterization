// node --test tests/*.mjs    Checks the home and discovery pages' words and recorded data, and the whole-word solver.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { curve, read, solveWord } from '../tools/word.mjs';
const root = new URL('../viewer/', import.meta.url), text = f => readFileSync(new URL(f, root), 'utf8'), demo = JSON.parse(text('demo.json')); (0, eval)(text('sim.js'));

// How far each pen strays from its line, flying every body in one gravity.
function strays({ q, v, m }, lines, dy = 0) {
  const n = m.length, T = 600, at = []; const Q = Float64Array.from(q.flat()), V = Float64Array.from(v.flat()), keep = p => at.push(Array.from({ length: lines.length }, (_, i) => [p[3 * i], p[3 * i + 1] - dy])); keep(Q);
  for (const _ of Sim.march(Q, V, Float64Array.from(m), [[0, n, 1]], 0.0025, 1, 2, T, (s, p) => keep(p), T)); let worst = 0;
  lines.forEach((line, i) => { for (let s = 0; s <= T; s += 5) { const [x, y] = at[s][i]; let best = 9; for (let k = 2; k < line.length; k += 2) { const ax = line[k - 2], ay = line[k - 1], bx = line[k] - ax, by = line[k + 1] - ay, u = Math.max(0, Math.min(1, ((x - ax) * bx + (y - ay) * by) / (bx * bx + by * by || 1))); best = Math.min(best, Math.hypot(ax + u * bx - x, ay + u * by - y)); } worst = Math.max(worst, best); } });
  return worst;
}
test('every file and section the pages link to exists', () => {
  for (const f of ['index.html', 'discovery.html', 'app.html']) for (const [, to] of text(f).matchAll(/(?:href|src)="(?!https?:|data:)([^"]*)"/g)) {
    const [file, id] = to.split('#'), target = !file ? f : file === './' ? 'index.html' : file; assert.ok(existsSync(new URL(target, root)), `${f} links to ${to}`); if (id) assert.ok(text(target).includes(`id="${id}"`), `${f} links to ${to}`);
  }
});
test('the recorded letter ends on its line, by gravity alone', () => {
  const { film } = demo, last = film.looks.at(-1); assert.ok(strays(film, [film.aim]) < 0.02); assert.ok(last.off < 0.01 && film.looks[0].off > 0.1); assert.equal(last.spring, 0); assert.equal(last.coupling, 1);
  assert.equal(film.m.length - film.pens, 13, 'the home page says thirteen masses'); assert.equal(6 * film.pens + 7 * (film.m.length - film.pens), 97, 'the discovery page says 97 unknowns');
});
test('the recorded word holds in one gravity', () => {
  const { word } = demo, font = read('EBGaramond'), lines = []; let x = 0; for (const c of word.text) { for (const t of font.glyphs[c].target) lines.push([...curve(t.map(([a, b]) => [a + x, b]))]); x += font.glyphs[c].advance; }
  assert.equal(word.m.length, 173, 'the discovery page says 173 bodies'); assert.equal(lines.length, word.pens); assert.ok(strays(word, lines) < 0.02);
});
test('solved letters can be joined into a word that shares one gravity', () => {
  const r = solveWord('so', read('EBGaramond'), 12, 40); assert.ok(r.ok, `worst ${r.worst}`); assert.equal(r.bodies, read('EBGaramond').glyphs.s.m.length + read('EBGaramond').glyphs.o.m.length);
});
test('every parameter in the menu is a real one, starts within its range, and says what it does', () => {
  globalThis.matchMedia = () => ({ matches: false }); for (const f of ['ease.js', 'guise.js', 'pace.js', 'scene.js', 'world.js', 'curve.js', 'tune.js']) (0, eval)(text(f)); const dials = Tune.DIALS.flatMap(g => g[2]), eases = Object.keys(World.SET).filter(k => Array.isArray(World.SET[k]) || World.SET[k].points); const toggles = Tune.GRAPHS(() => World.SET, () => null).flatMap(g => g.toggle ? [g.toggle] : []); for (const [k, name, about] of toggles) assert.ok(World.SET[k] === false && name && about.length > 60); assert.deepEqual([...dials.map(d => d[0]), ...Object.keys(Tune.LIMITS), ...eases, ...toggles.map(t => t[0])].sort(), Object.keys(World.SET).sort());
  for (const k in Tune.LIMITS) assert.ok(World.SET[k] >= Tune.LIMITS[k][0] && World.SET[k] <= Tune.LIMITS[k][1], k);
  for (const [name, label, min, max, step, say, about, rules] of dials) { const v = World.SET[name]; if (rules) { assert.equal(typeof v, 'boolean'); assert.ok(rules.every(r => r in World.SET)); assert.ok(label && about.length > 60 && say(true) !== say(false)); continue; } assert.ok(v >= min && v <= max && step > 0, name); assert.ok(label && about.length > 60 && /\d/.test(say(v, 9)), name); }
});
// The title without any points of its own, to try the graphs on
const PLAIN = () => ({ ...World.SET, titleStart: 5.15, titleFirst: 0.8, titleSlow: 0.04, titleOut: 2.94, titleGo: 1.5, titleUp: [0.9, 0, 0.9, 0] });
test('what a tab kept from before is put in terms of now, and what is the default by now is dropped', () => {
  const was = { titleStart: 6, titleRead: 10.05, titleSlow: 0, titleOut: 3.79, titleGo: 0.15, titleFirst: 1, titleUp: { points: [[12.15, 0]], eases: [[0.4525035, 0, 0.7711774, 0], [1 / 3, 1 / 3, 2 / 3, 2 / 3]] }, penFrom: -4, penIn: [0.1, 1, 0, 1], widthFrom: -4, widthIn: [1, 0, 1, 0], tailFrom: -4, tailIn: [1, 0, 0.85, 0.3], massChange: false };
  const now = Tune.later(was); for (const k in now) assert.ok(Tune.alike(now[k], World.SET[k]), `${k} is not the default`); assert.deepEqual(Tune.later({ tail: 0.1 }), { tail: 0.1 });
  const up = World.SET.titleUp; assert.ok(!Tune.alike({ ...up, points: [[12, 0]] }, up) && !Tune.alike(up.eases[0], up) && !Tune.alike({ ...up, points: [...up.points, [12.5, 0]] }, up));
});
test('with their switch off, masses look the same from start to finish while pens still change', () => {
  const K = { ...World.SET, massChange: false }, rest = Guise.at(-3, 9, K); for (let t = -3; t < 4; t += 0.01) { const l = Guise.at(t, 9, K); assert.deepEqual(l.mass, rest.mass); assert.equal(l.dot(2), rest.dot(2)); } assert.notDeepEqual(Guise.at(1, 9, K).pen, rest.pen); assert.deepEqual(rest.mass, Guise.at(-3, 9).mass);
});
test('a pen held back looks like any other speck, and turns bit by bit into what it is at that moment', () => {
  const K = World.SET; for (const t of [-3, -0.5, 0.4, 0.99, 1, 1.2, 2]) {
    const at = show => Guise.at(t, 9, K, 0.03, t, 1, show), speck = Guise.at(-99, 9, K, 0.03), pen = Guise.at(t, 9, K, 0.03, t, 1); assert.deepEqual(at(0).pen, speck.pen, `at ${t} it stands out`); assert.equal(at(0).dot(), speck.dot()); assert.deepEqual(at(1).pen, pen.pen); assert.deepEqual(at(0.5).mass, pen.mass, 'and nobody else changes');
    for (let s = 0; s < 1; s += 0.05) for (const k of ['width', 'alpha', 'life']) { const a = at(s).pen[k], b = at(s + 0.05).pen[k]; assert.ok((b - a) * (pen.pen[k] - speck.pen[k]) >= -1e-12 && Math.abs(b - a) <= 0.0501 * Math.abs(pen.pen[k] - speck.pen[k]) + 1e-9, `${k} jumps at ${t}`); }
  }
});
test('a title that was set to slow down from some moment still does, with a point of its own there', () => {
  const SET = PLAIN(), on = s => Tune.opening(s, SET); assert.deepEqual(on({ titleRead: 9 }), { titleRead: 9 }); assert.deepEqual(on({ titleSlows: 2.75, titleTop: 1, titleStart: 6, titleFirst: 1 }), { titleStart: 6, titleFirst: 1 }, 'nothing to keep if it stays at 1');
  assert.deepEqual(on({ titleSlows: 2, titleStart: 3 }), { titleStart: 3, titleLead: { points: [[2, 1]], eases: [Ease.LIST.Linear, SET.titleLead] } }); const own = { points: [[2.5, 0.4]], eases: ['hold', Ease.LIST.Linear] };
  assert.deepEqual(on({ titleSlows: 2, titleTop: 0.5, titleStart: 3, titleLead: own }).titleLead, { points: [[2, 0.5], [2.5, 0.4]], eases: ['hold', 'hold', Ease.LIST.Linear] }); assert.ok(!Object.keys(SET).some(k => /Slows|Top/.test(k)));
  assert.deepEqual(on({ lineFirst: 0.3 }), { lineFirst: 0.3, lineLead: { points: [[-1, 1]], eases: [Ease.LIST.Linear, SET.lineLead] } }, 'it was a second before the writing, if nobody had moved it'); assert.deepEqual(on({ lineSlows: 8, lineFirst: 1 }), { lineFirst: 1 }); assert.deepEqual(on({ tail: 0.1 }), { tail: 0.1 }); assert.deepEqual(on({ lineSlows: 8, lineTop: 0.5 }).lineLead.points, [[-8, 0.5]]);
});
test('a point can be added anywhere on a curve, which changes nothing until it is moved, and taken away again', () => {
  const l = { id: 0, y: 0, z: 9, tau: 5, text: 'title' }, line = { id: 1, y: 22, z: 2, tau: 2, end: 12.35 }, P = { W: 120, T: 52, before: 10, first: 9.55, rate: 0.05, end: 461, hero: 0, letter: 7, holds: [{ y: 14, time: 1.9 }, { y: 31.2, time: 4, turn: true }] }, SET = PLAIN(); for (const k of [l, line]) Object.assign(k, Pace.tape(k, P));
  const view = (K, n) => Tune.GRAPHS(() => K, () => ({ title: Pace.line(l, P, K), line: Pace.line(line, P, K), tau: 2, late: Pace.late(P, K), turn: 12.81, t: 10.05 }))[n].view(), where = v => v.lanes.map(l => l.points.map(p => [p.id, p.x, p.y])), same = (a, b, says, by = 2e-3) => a.forEach((lane, i) => lane.forEach(([id, x, y]) => { const o = b[i].find(o => o[0] === id); assert.ok(o && Math.abs(o[1] - x) < by && Math.abs(o[2] - y) < by, `${says}: ${id} was at ${x}, ${y} and is at ${o?.slice(1)}`); }));
  const START = { ...SET, titleStart: 5.65, titleRead: 10.05, titleIn: [0.75, 0.2, 0.3, 1], lineLead: 'hold', penBack: 1.5, penGone: 3, widthBack: 1.6, widthGone: 2.5, massBack: 1.7, massGone: 2.2, inkBack: 1.8, inkGone: 2.6, penFrom: -4, tailFrom: -1 }; let added = 0;
  for (const n of [0, 1, 2]) view(START, n).lanes.forEach((lane, i) => lane.eases.forEach((e, k) => { const a = lane.points[e.from], b = lane.points[e.to], says = `${lane.name ?? ''} ${a.name} to ${b.name}`; for (const f of [0.02, 0.35, 0.5, 0.9]) {
    const it = e.add(a.x + f * (b.x - a.x)); if (!it) { assert.ok(b.x - a.x < 0.1501, `${says} has room`); continue; } added++; const K = { ...START, ...it.set }, V = view(K, n), now = V.lanes[i], p = now.points[e.from + 1]; assert.deepEqual([p.id, p.added, p.name], [it.id, true, 'Point 1']); assert.ok(p.x > a.x && p.x < b.x && /\d/.test(p.value)); same(where(view(START, n)), where(V), `adding to ${says}`); assert.equal(now.points.length, lane.points.length + 1); assert.equal(now.eases.length, lane.eases.length + 1);
    for (let s = 0; s <= 40; s++) { const x = a.x + (b.x - a.x) * s / 40 + (s === 40 ? -1e-4 : 1e-4), u = lane.up(lane.value(x)), v = lane.up(now.value(x)); assert.ok(Math.abs(u - v) < 4e-3, `${says}: at ${x.toFixed(2)} the curve goes from ${u} to ${v}`); }
    // moved, it goes in steps, up and down as far as the graph goes and sideways up to the next, and moves no other; nor does its easing
    const at = some => { const W = view({ ...K, ...some }, n); same(where(V).map(l => l.filter(o => o[0] !== p.id)), where(W), `moving a point of ${says}`); return W.lanes[i].points[e.from + 1]; }, high = n < 2 ? 6.5 : 1; assert.ok(Math.abs(at(p.move(null, 99)).y - high) < 1e-6 && at(p.move(null, -9)).y === 0); assert.ok(Math.abs(at(p.move(null, 0.52)).y - 0.5) < 1e-6);
    assert.ok((e.key === 'lineLead' ? Math.abs(p.move(-99, null).lineLead.points[0][0] + 20) < 1e-6 : Math.abs(at(p.move(-99, null)).x - a.x - 0.05) < 0.051) && Math.abs(b.x - at(p.move(99, null)).x - 0.05) < 0.051, `${says}: up to the next`); for (const name in Ease.LIST) at(now.eases[k].put(Ease.LIST[name]));
    // the ones with a name stop short of it
    for (const [q, x] of [[now.points[e.from], 99], [now.points[e.from + 2], -99]]) if (q.move) { const W = view({ ...K, ...q.move(x, null) }, n).lanes[i].points; for (let j = 1; j < W.length; j++) assert.ok(W[j].x >= W[j - 1].x - 1e-9, `${q.name} passes a point`); }
    const more = now.eases[k + 1].add((p.x + b.x) / 2); if (more) { const W = view({ ...K, ...more.set }, n).lanes[i].points; assert.deepEqual(W.filter(p => p.added).map(p => p.name), ['Point 1', 'Point 2']); assert.ok(W[e.from + 1].x < W[e.from + 2].x); }
    const gone = p.remove(), back = view({ ...K, ...gone.set }, n).lanes[i]; assert.equal(back.points.length, lane.points.length); assert.ok(!gone.set[e.key].points); for (let s = 1; s < 40; s++) { const x = a.x + (b.x - a.x) * s / 40, u = lane.up(lane.value(x)), v = lane.up(back.value(x)); assert.ok(Math.abs(u - v) < 0.012, `${says}: without it again, at ${x.toFixed(2)} the curve goes from ${u} to ${v}`); }
  } })); assert.ok(added > 60, `${added} added`);
});
test('a pen\'s color and its width come and go on their own', () => {
  const near = l => [l.pen.near, l.pen.far, l.pen.alpha], thick = l => [l.pen.width, l.dot()], at = (t, some) => Guise.at(t, 9, { ...World.SET, ...some }), color = { penFrom: -5, penTo: -4, penBack: 1.5, penGone: 2, penIn: 'hold' }, width = { widthFrom: -5, widthTo: -4, widthBack: 1.5, widthGone: 2, widthOut: 'hold' }; let a = 0, b = 0;
  for (let t = -6; t < 3; t += 0.05) { assert.deepEqual(thick(at(t, color)), thick(at(t))); assert.deepEqual(near(at(t, width)), near(at(t))); a += near(at(t, color))[0] !== near(at(t))[0]; b += thick(at(t, width))[0] !== thick(at(t))[0]; } assert.ok(a > 60 && b > 60, 'and each does change'); for (const p of ['From', 'To', 'Back', 'Gone', 'Out']) assert.deepEqual(World.SET['width' + p], World.SET['pen' + p], 'together, to begin with');
});
test('a pen\'s tail is as long as its stroke while the letter is read, whenever it starts to grow', () => {
  const [min, max] = Tune.LIMITS.tailFrom, starts = [min, -5, -3]; for (let from = -2; from <= max + 1e-9; from += 0.05) starts.push(from); for (const tailIn of Object.values(Ease.LIST)) for (const tail of [0.01, World.SET.tail, 0.6]) for (const from of starts) { const K = { ...World.SET, tailFrom: from, tail, tailIn }, life = t => Guise.at(t, 9, K).pen.life;
    for (let t = 0.9; t <= K.inkBack; t += 0.01) assert.ok(Math.abs(life(t) - t) < 1e-9, `started at ${from.toFixed(2)}, it is ${life(t).toFixed(3)} long at ${t.toFixed(2)}`);
    assert.ok(Math.abs(life(from - 0.01) - tail) < 0.02 || from > 0 || from < 0, 'a speck\'s before that'); for (let t = -2, was = life(t); t < K.inkBack; t += 0.01) { const now = life(t); assert.ok(now > 0 && (tailIn === 'hold' || from > 0.5 || Math.abs(now - was) < 0.09), `it jumps at ${t.toFixed(2)}`); assert.ok(now <= Math.max(t, 0) + Math.max(-from, 0) + tail + 1e-9); was = now; } assert.ok(Math.abs(life(K.inkGone) - tail) < 1e-9); }
});
test('easing goes from 0 to 1, never back, and its area is what is under it', () => {
  for (const e of [...Object.values(Ease.LIST), [0.9, 0, 0.6, 0], [0.25, 0.95, 0.25, 0.95], [1, 0, 0, 1], [0, 1, 0, 1], [1, 1, 0, 0]]) { let sum = 0, was = 0; const n = 2000; for (let i = 0; i < n; i++) { const v = Ease.at(e, (i + 0.5) / n); assert.ok(v >= was - 1e-9 && v <= 1 + 1e-9, String(e)); was = v; sum += v / n; if (i % 400 === 399) assert.ok(Math.abs(sum - Ease.area(e, (i + 1) / n)) < 1e-3, `${e} up to ${(i + 1) / n}`); } assert.equal(Ease.at(e, 0), 0); assert.equal(Ease.at(e, 1), 1); }
  for (const [k, e] of Object.entries(Ease.LIST)) assert.equal(Ease.name(e), k); assert.equal(Ease.name([0.9, 0, 0.6, 0]), undefined);
});
test('every point of the graphs says what it is, and moving it changes something real, within its limits', () => {
  const l = { id: 0, y: 0, z: 9, tau: 5, text: 'title' }, line = { id: 1, y: 22, z: 2, tau: 2, end: 12.35 }, P = { W: 120, T: 52, before: 10, first: 9.55, rate: 0.05, end: 461, hero: 0, letter: 7, holds: [{ y: 14, time: 1.9 }, { y: 31.2, time: 4, turn: true }] }, SET = PLAIN(); for (const k of [l, line]) Object.assign(k, Pace.tape(k, P));      // as recorded
  const clocks = K => () => ({ title: Pace.line(l, P, K), line: Pace.line(line, P, K), tau: 2, late: Pace.late(P, K), turn: 12.81, t: 10.05 }); assert.equal(Tune.GRAPHS(() => SET, clocks(SET)).length, 3); let moved = new Set();
  for (const START of [SET, World.SET, { ...SET, titleStart: 8.75, titleFirst: 0.3, titleSlow: 3, lineFirst: 2 }]) Tune.GRAPHS(() => START, clocks(START)).forEach((g, n) => { const V = g.view(); assert.ok(g.name && g.note); V.lanes.forEach((lane, i) => {
    for (const e of lane.eases) { assert.ok(e.key in SET && lane.points[e.from].x <= lane.points[e.to].x, e.key); moved.add(e.key); }
    lane.points.forEach((p, k) => {
      assert.ok(p.name && p.say && /\d/.test(p.value) && p.x >= V.x[0] && p.x <= V.x[1], p.name); assert.ok(Math.abs(lane.up(lane.value(p.x)) - lane.up(p.y)) < 0.02, `${p.name} is on its curve`); if (!p.move) return;
      for (const [dx, dy] of [[0.1, null], [-0.1, null], [null, 1.2], [null, 0.5], [99, null], [-99, null], [null, 99], [null, 0]]) { const some = p.move(dx === null ? null : p.x + dx, dy === null ? null : p.y * dy); for (const key in some) { moved.add(key); const [least, most] = Tune.LIMITS[key] ?? []; assert.ok(key in SET && (p.added || some[key] >= least - 1e-9 && some[key] <= most + 1e-9), `${p.name} puts ${key} at ${some[key]}`); const K = { ...START, ...some }, q = Tune.GRAPHS(() => K, clocks(K))[n].view().lanes[i]; for (let j = 1; j < q.points.length; j++) assert.ok(q.points[j].x >= q.points[j - 1].x - 1e-9, `${p.name} passes its neighbor`); if (n < 2) for (const t of [-1, 0, 0.5, 1]) assert.ok(q.points[0].x + 1e-9 < t || Math.abs(q.value(Math.min(t, q.points[0].x - 1e-6)) - 1) < 1e-9, `${p.name}: it is not at 1× before it slows down`); if (Math.abs(dx) === 0.1) assert.ok(Math.abs(q.points[k].x - p.x - dx) < 0.026 || Tune.LIMITS[key]?.includes(some[key]) || Math.abs(q.points[k].x - p.x) <= 0.1, `${p.name} follows`); } }
    });
  }); });
  // Points stay where they were put: moving one, or changing how it eases between them, moves no other. Only a line's crawl is as slow where it picks up as where it can be read.
  const spots = K => Tune.GRAPHS(() => K, clocks(K)).map(g => g.view().lanes.map(l => l.points.map(p => ({ name: p.name, x: p.x, y: l.up(p.y), move: p.move })))), crawl = ['Readable', 'Picks up'];
  for (const base of [{}, Pace.SET, { titleStart: 6.75, titleRead: 9.55, titleIn: [0.54, 0, 0.67, 1] }, { titleRead: 12.75, titleOut: 6, lineIn: Ease.LIST.Linear, lift: 2, creep: 0.1 }, { titleAtOnce: true, lineAtOnce: true }, { lineSlows: 0.2 }, { titleFirst: 0.2, titleSlow: 4, lineFirst: 3 }, { titleStart: 8.75, titleRead: 12.75, titleAtOnce: true }]) {
    const K = { ...SET, ...base }, was = spots(K), still = (some, moving) => spots({ ...K, ...some }).forEach((g, n) => g.forEach((lane, i) => lane.forEach(p => { const o = was[n][i].find(o => o.name === p.name); if (!o || o === moving) return; const says = `${moving?.name ?? ''} ${JSON.stringify(some)} moves ${p.name} from`; assert.ok(Math.abs(p.x - o.x) < 1e-6, `${says} ${o.x} to ${p.x}`); if (!(n === 1 && crawl.includes(p.name) && crawl.includes(moving?.name))) assert.ok(Math.abs(p.y - o.y) < 1e-6, `${says} ${o.y} up to ${p.y}`); })));
    for (const p of was.flat(2)) if (p.move) for (const some of [p.move(p.x + 0.7, null), p.move(p.x - 0.7, null), p.move(99, null), p.move(-99, null), p.move(null, 0), p.move(null, 0.12), p.move(null, 5)]) still(some, p);
    for (const key in SET) if (Array.isArray(SET[key])) for (const name in Ease.LIST) still({ [key]: Ease.LIST[name] });
  }
  const once = { ...SET, titleAtOnce: true, lineAtOnce: true }; for (const g of Tune.GRAPHS(() => once, clocks(once)).slice(0, 2)) { const [lane] = g.view().lanes, last = lane.points.at(-1); assert.deepEqual([lane.points.length, lane.eases.length, last.name], [3, 2, 'Readable, lets go']); assert.ok(lane.value(last.x) < 0.1 && lane.value(last.x + 2) > lane.value(last.x + 1) && lane.value(last.x + 1) > lane.value(last.x), 'slowest there, and faster from then on'); }
  { const V = Tune.GRAPHS(() => SET, clocks(SET))[2].view(); assert.ok(V.x[0] <= -5 && V.x[0] > -5.5); assert.deepEqual(V.lanes.map(l => l.name), ['Pen color', 'Pen width', 'Pen tail', 'Mass color']); }
  // Wherever a point is dragged to, it ends up on a step: sideways if it is not up against one that is not on a step itself, and always up and down
  const even = v => Math.abs(v / 0.05 - Math.round(v / 0.05)) < 0.01; for (const [n, g] of Tune.GRAPHS(() => SET, clocks(SET)).entries()) g.view().lanes.forEach((lane, i) => lane.points.forEach((p, k) => { if (!p.move) return; const spot = some => { const K = { ...SET, ...some }; return Tune.GRAPHS(() => K, clocks(K))[n].view().lanes[i].points[k]; };
    for (const d of [-0.31, -0.123, 0.017, 0.08, 0.222]) { const x = spot(p.move(p.x + d, null)).x, from = p.name === 'Picks up' ? lane.points[k + 1].x : 0; assert.ok(even(x - from) || !Object.keys(p.move(p.x + d, null)).length, `${p.name} ends up at ${x}`); if (n < 2) { const y = spot(p.move(null, Math.max(0, p.y + d))).y; assert.ok(even(y), `${p.name} ends up at ${y}×`); } } }));
  // And each of the title's goes up and down as far as the graph does, and sideways up to the next
  { const [lane] = Tune.GRAPHS(() => SET, clocks(SET))[0].view().lanes, ps = lane.points; assert.deepEqual(ps.map(p => p.name), ['Opening', 'Writing starts', 'Readable', 'Lets go']); assert.ok(!ps[0].move && ps[0].x === 0 && ps[0].y === 1); ps.forEach((p, k) => { if (!k) return; const spot = some => { const K = { ...SET, ...some }; return Tune.GRAPHS(() => K, clocks(K))[0].view().lanes[0].points[k]; }; for (const y of [0, 0.5, 2, 6.5]) assert.ok(Math.abs(spot(p.move(null, y)).y - y) < 0.01, `${p.name} does not go to ${y}×`); if (k) assert.ok(Math.abs(spot(p.move(-99, null)).x - ps[k - 1].x - 0.05) < 0.011, `${p.name} stops short of ${ps[k - 1].name}`); if (k < 3) assert.ok(Math.abs(spot(p.move(99, null)).x - ps[k + 1].x + 0.05) < 0.011, `${p.name} stops short of ${ps[k + 1].name}`); }); }
  assert.deepEqual([...moved].sort(), [...Object.keys(Tune.LIMITS), ...Object.keys(SET).filter(k => Array.isArray(SET[k]))].sort(), 'and everything can be reached');
});
test('the page can be dragged round and round, and goes back the short way', () => {
  (0, eval)(readFileSync(new URL('../viewer/ink.js', import.meta.url), 'utf8')); const on = {}, el = { clientWidth: 1280, addEventListener: (k, f) => { on[k] = f; }, setPointerCapture() {}, classList: { add() {}, remove() {} } }, at = (clientX, clientY) => ({ clientX, clientY, pointerId: 1, button: 0 }), T = Math.PI * 2, near = (a, b) => Math.abs(a - b - T * Math.round((a - b) / T)) < 1e-9;
  for (const back of [0, 4]) for (const [way, per] of [['yaw', 2.6 / 700], ['pitch', 1 / 420]]) {
    const s = Tilt(el, { back }); on.pointerdown(at(0, 0)); for (let d = 10; d <= 6000; d += 10) { on.pointermove(way === 'yaw' ? at(d, 0) : at(0, d)); assert.ok(near(s[way], d * per), `${d} pixels should turn it ${(d * per).toFixed(2)}, and it is at ${s[way].toFixed(2)}`); assert.ok(Math.abs(s[way]) <= Math.PI + 1e-9); }
    const far = Math.abs(s[way]); on.pointerup(at(0, 0)); let most = 0; for (let i = 0; i < 420; i++) { s.step(1 / 60); most = Math.max(most, Math.abs(s[way])); } assert.ok(most <= far + 1e-9, 'it never turns further on its way back'); assert.equal(s[way], 0, 'and ends up straight on');
  }
  // The faster it comes back, the further it swings past
  const past = [0, 0.3, 0.5, 1, 2, 4].map(back => { const s = Tilt(el, { back }); on.pointerdown(at(0, 0)); on.pointermove(at(300, 0)); const far = s.yaw; on.pointerup(at(0, 0)); let least = 0, t = 0, last = 0; for (let i = 1; i <= 420; i++) { s.step(1 / 60); least = Math.min(least, s.yaw); if (Math.abs(s.yaw) > 0.05 * far) last = i / 60; } assert.equal(s.yaw, 0); if (back > 1) assert.ok(last < back, `${back}: it takes ${last}`); return -least / far; });
  past.forEach((x, i) => assert.ok(!i || x < past[i - 1])); assert.ok(past[1] > 0.08 && past[2] > 0.04 && past[5] < 0.01, past.join(' '));
});
