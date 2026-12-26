// node --test tests/world.test.mjs    Checks the recordings of the home page as one simulation (tools/world.mjs): both shapes.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { fonts, layout } from '../tools/layout.mjs';
import { curve } from '../tools/word.mjs';
const file = f => readFileSync(new URL(`../viewer/${f}`, import.meta.url)); globalThis.matchMedia = () => ({ matches: false }); for (const f of ['ease.js', 'guise.js', 'pace.js', 'scene.js', 'world.js', 'curve.js', 'tune.js']) (0, eval)(file(f).toString());
// Timing within reason, every way of getting from one point to the next, and arrangements people came up with. The graphs let every point go further than this, where specks can come and go in sight.
const LOOKS = { titleStart: [0.6, 8.25], titleFirst: [0.3, 2], titleRead: [7, 14], titleSlow: [0, 0.3], titleOut: [0, 6], titleGo: [0.15, 4], lineFirst: [0.3, 2], creep: [0, 0.15], lift: [0.05, 3], pace: [0.1, 1], leave: [32, 70] };
const TRIES = [{}, ...Object.entries(LOOKS).flatMap(([k, ends]) => ends.map(v => ({ [k]: v }))), ...Object.keys(Pace.SET).filter(k => Array.isArray(Pace.SET[k]) || Pace.SET[k].points).flatMap(k => ['Linear', 'Ease in-out', 'Ease out', 'Hold'].map(e => ({ [k]: Ease.LIST[e] }))), { titleStart: 5.15, titleFirst: 0.8, titleSlow: 0.04, titleOut: 2.94, titleGo: 1.5, titleUp: [0.9, 0, 0.9, 0] }, { titleStart: 6.75, titleRead: 9.55, titleIn: [0.54, 0, 0.67, 1], titleAtOnce: true }, { titleStart: 6.75, titleRead: 9.55, titleIn: [0.54, 0, 0.67, 1], titleFirst: 0.5 }, { titleStart: 8.25, titleRead: 12.45, titleSlow: 0.2, titleOut: 4.4, titleGo: 0.5 }, { titleStart: 6.5, titleFirst: 0.2, titleRead: 9.55, titleAtOnce: true }, { titleStart: 6.75, titleFirst: 0.3, titleRead: 9.55, lineFirst: 0.3 }, { titleStart: 9.75, titleFirst: 0.05, titleRead: 12.45, titleSlow: 0, titleIn: [0.2, 0, 0, 1], titleOut: 8 }, { titleStart: 11.75, titleRead: 13.25 }, { titleStart: 6.5, titleFirst: 0.2, titleRead: 9.55, titleLead: { points: [[5.85, 1]], eases: [Ease.LIST.Linear, Ease.LIST['Ease in-out']] } }, { titleLead: { points: [[0.8, 0.5]], eases: ['hold', Ease.LIST.Linear] }, titleIn: { points: [[7.5, 0.6], [8.9, 0.3]], eases: [Ease.LIST.Linear, Ease.LIST['Ease out'], Ease.LIST.Linear] }, titleUp: { points: [[12.5, 0.02]], eases: [Ease.LIST.Linear, Ease.LIST['Ease in']] } }, { lineFirst: 0.3, lineLead: { points: [[-7, 1], [-1, 1]], eases: [Ease.LIST.Linear, Ease.LIST.Linear, Ease.LIST['Ease in-out']] } }, { lineIn: { points: [[0.5, 0.3]], eases: [Ease.LIST.Linear, Ease.LIST.Linear] }, lineStay: { points: [[0.3, 0.03]], eases: [Ease.LIST.Linear, Ease.LIST.Linear] }, lineUp: { points: [[-0.5, 0.2]], eases: [Ease.LIST.Linear, Ease.LIST.Linear] } }, { titleAtOnce: true }, { titleAtOnce: true, titleStart: 5.75, titleRead: 11.75, titleSlow: 0 }, { lineAtOnce: true }];
// And as far as the graphs go
const FAR = [...Object.keys(LOOKS).filter(k => k in Tune.LIMITS && !['titleStart', 'titleRead'].includes(k)).flatMap(k => Tune.LIMITS[k].map(v => ({ [k]: v }))), ...[0, 6.5].flatMap(v => [0, 6.5].flatMap(w => [0, 6.5].map(x => ({ titleFirst: w, titleSlow: x, lineFirst: w })))), { titleStart: 15.85, titleRead: 15.9 }, { titleStart: 0.05, titleRead: 0.1 }, { titleStart: 0.05, titleRead: 16, titleIn: [0, 1, 0, 1] }, { titleStart: 5.5, titleRead: 6, titleIn: [0, 1, 0, 1], titleOut: 20 }, { titleFirst: 0, titleIn: Ease.LIST.Hold, titleSlow: 5 }];
// The title has a point at 12.15, which nothing that comes before it can be put after
const settings = set => ({ ...Pace.SET, ...(set.titleRead > 12.1 && { titleUp: Ease.LIST['Ease in'] }), ...set });
const page = file('index.html').toString().replace(/<[^>]*>/g, '').replace(/&amp;/g, '&').replace(/\s+/g, ' ');

for (const shape of ['wide', 'tall']) {
  const written = (l, b) => { const p = b.find(p => p.w.includes(0)), i = p.w.indexOf(0), n = p.w.findIndex(w => w > l.tau + 1e-6); return { x: p.x.slice(i, n), y: p.y.slice(i, n), z: p.z.slice(i, n) }; };      // where a pen is, from the start of its writing to the end
  const P = World.parse(new Uint8Array(gunzipSync(file(`world-${shape}.bin`)))), plan = layout(shape);
  test(`${shape}: run forward from its start, every letter lands on its shape`, () => {
    assert.equal(P.lines.length, plan.lines.length); assert.equal(P.proof.letters, plan.lines.reduce((s, l) => s + l.letters.length, 0)); assert.equal(P.proof.lost, 0); assert.ok(P.proof.bodies > 10000); let worst = 0;
    for (const l of P.lines) {
      const strokes = plan.lines[l.id].letters.flatMap(k => fonts[l.face].glyphs[k.c].target.map(t => { const c = curve(t, 120); return c.map((v, i) => i % 2 ? -l.y + (v - 0.5) * l.z : k.x + v * l.z); }));
      for (const b of l.pen) { const p = written(l, b); assert.ok(p.x.length > 30); for (let i = 0; i < p.x.length; i += 2) { let near = Infinity; for (const s of strokes) for (let j = 0; j < s.length; j += 2) near = Math.min(near, Math.hypot(s[j] - p.x[i], s[j + 1] - p.y[i])); worst = Math.max(worst, near / l.z); } }
    }
    assert.ok(worst < 0.07, `a pen strays ${worst.toFixed(3)} of a letter's height`);
  });
  test(`${shape}: a letter leaves by its own gravity, and nobody else's`, () => {
    const off = [], straight = []; let i = 0; for (const l of P.lines) { if (l.out > P.T - 3) continue; let pen = 0; for (const { c, x: X } of plan.lines[l.id].letters) {
      const g = fonts[l.face].glyphs[c], first = pen; pen += g.pens; if (i++ % 5) continue; const n = g.m.length, q = g.q.flat(), v = g.v.flat(), a = new Float64Array(3 * n), h = 1 / 600, end = l.turns / 30; let was = null;      // the letter alone, from the font, in writing times
      const own = () => { a.fill(0); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const d = [0, 1, 2].map(k => q[3 * j + k] - q[3 * i + k]), f = g.m[j] / (d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + 0.0025) ** 1.5; for (let k = 0; k < 3; k++) a[3 * i + k] += f * d[k]; } }; own();
      for (let s = 1; s <= Math.round((end + 1) / h); s++) { for (let d = 0; d < 3 * n; d++) { v[d] += h / 2 * a[d]; q[d] += h * v[d]; } own(); for (let d = 0; d < 3 * n; d++) v[d] += h / 2 * a[d]; if (s === Math.round(end / h)) was = [[...q], [...v]]; }
      for (let p = 0; p < g.pens; p++) { const at = World.where(l.pen[first + p], (end + 1) * l.tau); if (!at) continue; const far = (x, y) => Math.hypot(at[0] - X - x * l.z, at[1] + l.y - (y - 0.5) * l.z) / l.z; off.push(far(q[3 * p], q[3 * p + 1])); straight.push(far(...[0, 1].map(d => was[0][3 * p + d] + was[1][3 * p + d]))); }
    } } const at = (a, f) => a.sort((x, y) => x - y)[Math.floor(f * (a.length - 1))]; assert.ok(off.length > 200); assert.ok(at(off, 0.98) < 0.05, `one writing time after it lets go a pen is ${at(off, 0.98).toFixed(3)} of a letter's height off`); assert.ok(at(straight, 0.9) > 0.5, 'and those that stay close to a mass do not just fly straight on');
  });
  test(`${shape}: the page is a sheet, not a tunnel`, () => {
    for (const l of P.lines) for (const b of l.pen) for (const z of written(l, b).z) assert.ok(Math.abs(z) < P.W, `a stroke of "${l.text}" is ${z.toFixed(0)} deep, on a page ${P.W} wide`);
  });
  test(`${shape}: says the same as the page does without it`, () => {
    const blocks = []; for (const l of P.lines) { const last = blocks.at(-1); if (last && l.block !== undefined && last.block === l.block) last.text += ' ' + l.text; else blocks.push({ block: l.block, text: l.text }); } for (const { text } of blocks) assert.ok(page.includes(text.replace(' Scroll to move time.', '')) || ['scroll', '⇓', 'hello'].includes(text), text);
    for (const l of P.lines) for (const k of l.links) assert.ok(file('index.html').toString().includes(`href="${k.href}"`), k.href);
  });
  test(`${shape}: scrolling down only ever moves time forward, and reaches the end`, () => {
    for (const [w, h] of shape === 'wide' ? [[1280, 800], [1920, 1080], [1000, 950], [1180, 620]] : [[390, 844], [360, 640], [700, 900], [820, 1180]]) {
      const unit = World.scale(P, w, h), way = World.route(P, h / unit, unit); let t = -1, y = -1; for (let s = 0; s <= way.length; s += 7) { const n = way.at(s); assert.ok(n.t >= t && n.y >= y - 1e-9, `${w}x${h} at ${s}`); t = n.t; y = n.y; } const end = way.at(way.length); assert.ok(end.t >= Math.max(...P.lines.map(l => l.end)) && end.t <= P.T, `ends at ${end.t} of ${P.T}`);
      assert.equal(way.at(0).t, 0); for (const late of [-2, 2.4, 9]) { const other = World.route(P, h / unit, unit, World.SET.stops, late), a = way.at(way.find(Pace.rest(P)) + 500), b = other.at(other.find(Pace.rest(P)) + 500); assert.equal(other.at(0).t, -late); assert.ok(Math.abs(a.t - b.t) < 0.02 && Math.abs(a.y - b.y) < 0.02, 'opening earlier or later changes nothing after the title'); } 
      const pace = s => { const a = way.at(s), b = way.at(s + 1); return [(b.y - a.y) * unit, b.t - a.t]; }; for (let s = 1; s < way.length - 12; s++) { const a = pace(s), b = pace(s + 10); assert.ok(Math.abs(b[0] - a[0]) < 0.12 && Math.abs(b[1] - a[1]) < 0.001, `${w}x${h}: a jolt at ${s}`); }
      for (const t of [3, 6.3, 11, 25, 40]) assert.ok(Math.abs(way.at(way.find(t)).t - t) < 1e-3);
    }
  });
  test(`${shape}: every line's own clock slows to a crawl and picks up again, and only the title's ever stops`, () => {
    for (const l of P.lines) {
      const c = Pace.line(l, P), speed = t => (Pace.at(c, t + 0.01) - Pace.at(c, t - 0.01)) / 0.02, kept = Pace.tape(l, P); assert.ok(Math.abs(c.from - l.from) < 1e-3); for (const k of ['from', 'out', 'turns', 'rate']) assert.ok(Math.abs(kept[k] - l[k]) < 1e-3, `${l.text}: the recording has another ${k}`);
      for (let t = 0.02; t < P.T; t += 0.02) assert.ok(speed(t) > (l.id === P.hero ? -1e-9 : 0.001), `"${l.text}" stands still at ${t.toFixed(2)}`); assert.ok(Math.abs(Pace.at(c, l.from)) < 1e-3 && Math.abs(Pace.at(c, c.out - 1e-6) - Pace.at(c, c.out)) < 0.01, 'the clock jumps');
    }
    for (const l of P.lines) { const c = Pace.line(l, P), own = Pace.at(c, c.read) / l.tau; assert.ok(Math.abs(own - 1) < 1e-6, `"${l.text}" is complete when it can be read, not ${own.toFixed(3)}`); for (let t = c.from; t < c.out; t += 0.02) assert.ok(Pace.shown(c, t) >= c.slow - 1e-9, `"${l.text}" is slowest then, not at ${t.toFixed(2)}`); assert.ok(c.slow < 0.25 && c.real(c.g0) > 0.9 && c.real(c.g0) < (l.id === P.hero ? 2 : 1.6)); }
  });
  test(`${shape}: nothing appears or vanishes in sight`, () => {
    for (const [w, h] of shape === 'wide' ? [[1280, 800], [2560, 1440], [1000, 950]] : [[390, 844], [360, 800], [1024, 1366]]) {
      const unit = World.scale(P, w, h), H = h / unit, way = World.route(P, H, unit), half = w / unit / 2, fronts = Array.from({ length: P.T * 20 + 1 }, (_, i) => way.at(way.find(i / 20)).y); let ends = 0;
      const check = (p, time, who) => { for (const i of [0, p.w.length - 1]) { if (!i && p.open) continue; const t = time(p.w[i]); if (t < 0.11 - P.before || t > P.T - 0.6) continue; ends++; const top = fronts[Math.max(0, Math.round(t * 20))] - 0.74 * H, y = -p.y[i]; assert.ok(y < top + 1 || y > top + H - 1 || Math.abs(p.x[i]) > half - 1, `${w}x${h}: ${who} at ${t.toFixed(2)}, ${p.x[i].toFixed(0)} across and ${(y - top).toFixed(0)} down`); } };
      for (const l of P.lines) for (const b of [...l.pen, ...l.mass]) for (const p of b) check(p, w => w < 1e-6 ? l.from + w / l.quick : l.out + (w - l.turns / 30 * l.tau) / l.rate, `a body of "${l.text}"`); for (const p of P.loose.flat()) check(p, w => w, 'a free mass'); assert.ok(ends > 1000);
    }
  });
  test(`${shape}: and nothing does with other timing, within reason`, () => {
    const [w, h] = shape === 'wide' ? [1280, 800] : [390, 844], unit = World.scale(P, w, h), H = h / unit, way = World.route(P, H, unit), half = w / unit / 2, fronts = Array.from({ length: P.T * 20 + 1 }, (_, i) => way.at(way.find(i / 20)).y), STEP = 0.025;
    for (const set of TRIES) {
      let seen = 0, last = 0; const K = Object.keys(set).length ? settings(set) : Pace.SET, open = -Pace.late(P, K), says = JSON.stringify(set); for (const l of P.lines) {
        const c = Pace.line(l, P, K), clock = Array.from({ length: Math.ceil((P.T - open) / STEP) }, (_, i) => Pace.at(c, open + i * STEP)); for (let i = 1; i < clock.length; i++) assert.ok(clock[i] >= clock[i - 1] - 1e-9 && clock[i] - clock[i - 1] < 0.3, `${says}: the clock of "${l.text}" jumps at ${(open + i * STEP).toFixed(2)}`);
        for (const b of [...l.pen, ...l.mass]) for (const p of b) for (const i of [0, p.w.length - 1]) { const e = p.w[i]; if (!i && p.open || e <= clock[0] || e >= clock.at(-1)) continue; let a = 0, z = clock.length - 1; while (z - a > 1) { const m = (a + z) >> 1; if (clock[m] < e) a = m; else z = m; } const t = open + a * STEP; if (t > P.T - 0.6) continue; const y = -p.y[i] - (fronts[Math.max(0, Math.round(t * 20))] - 0.74 * H); if (y > 0.05 * H && y < 0.95 * H && Math.abs(p.x[i]) < half - 1) { seen++; last = t; } }
      } assert.ok(seen <= 5, `${says}: ${seen} in sight, one at ${last.toFixed(1)}`);
    }
  });
  test(`${shape}: before the recording everyone comes from where they were going, without a jerk`, () => {
    let n = 0; const bends = []; for (const l of P.lines) for (const body of [...l.pen, ...l.mass]) for (const p of body) { if (!p.open || p.w.length < 25) continue; n++; assert.equal(p, body[0]); assert.ok(Math.abs(p.w[0] / l.quick + l.from + P.before) < 1e-3); const a = World.early(p), far = ['x', 'y', 'z'].map((d, k) => (p[d][0] - a[k]) / Pace.LEAD), j = p.w.findIndex(w => w >= p.w[0] + 0.3), i = j < 0 ? p.w.length - 1 : j, now = ['x', 'y', 'z'].map(d => (p[d][i] - p[d][0]) / (p.w[i] - p.w[0]));
      const off = Math.hypot(...far.map((v, k) => v - now[k])), fast = Math.hypot(...now); bends.push(off / fast); assert.ok(off < (l.id === P.hero ? 0.3 : 1) + 0.2 * fast, `a body of "${l.text}" comes in at ${far.map(v => v.toFixed(2))} and goes on at ${now.map(v => v.toFixed(2))}`); }
    assert.ok(n > 40, `${n} in sight as the recording starts`); const mid = bends.sort((a, b) => a - b)[n >> 1]; assert.ok(mid < 0.1, `half of them turn by ${(100 * mid).toFixed(0)}% or more`);
  });
  test(`${shape}: everybody in the opening is in the recording, shown when it happened, and on a bent path, and nobody seems to pick up speed`, () => {
    const title = P.lines[P.hero], clocks = P.lines.map(l => Pace.line(l, P)); assert.ok(title.quick > 1.5 && P.lines.every(l => l === title || l.quick === 1)); for (let t = 0; t < title.from; t += 0.1) assert.ok(Math.abs(Pace.at(clocks[P.hero], t) / title.quick + title.from - t) < 0.01, `at ${t.toFixed(1)} the title is shown as it was at ${(Pace.at(clocks[P.hero], t) / title.quick + title.from).toFixed(2)}`);
    const all = [...P.lines.flatMap((l, i) => [...l.pen, ...l.mass].map(b => t => World.where(b, Pace.at(clocks[i], t)))), ...P.loose.filter(b => b.length).map(b => t => World.where(b, t))], [w, h] = shape === 'wide' ? [1280, 800] : [390, 844], unit = World.scale(P, w, h), H = h / unit, way = World.route(P, H, unit), speeds = [];
    for (const t of [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]) {
      const top = way.at(way.find(t)).y - 0.74 * H, v = [], bends = []; for (const f of all) { const b = f(t); if (!b || Math.abs(b[0]) > w / unit / 2 || -b[1] < top || -b[1] > top + H) continue; const a = f(t - 0.4), c = f(t + 0.4); if (!a || !c) continue; const u = [b[0] - a[0], b[1] - a[1]], x = [c[0] - b[0], c[1] - b[1]]; v.push(Math.hypot(...u) / 0.4); bends.push(Math.abs(Math.atan2(u[0] * x[1] - u[1] * x[0], u[0] * x[0] + u[1] * x[1])) * 180 / Math.PI / 0.4); }
      const mid = a => a.sort((x, y) => x - y)[a.length >> 1]; if (process.env.SAY) console.log(shape, t, v.length, 'in sight', mid(v).toFixed(1), 'fast', mid(bends).toFixed(0), 'degrees a second'); assert.ok(v.length > 200 && v.length < 3000, `${v.length} in sight at ${t}`); assert.ok(mid(bends) > 12, `they turn by ${mid(bends).toFixed(1)} degrees a second at ${t}`); speeds.push(mid(v));
    }
    assert.ok(Math.max(...speeds) < 1.35 * speeds[0], `they go at ${speeds.map(v => v.toFixed(1))}`);
  });
  test(`${shape}: small whirls turn both ways in the opening, so the crowd turns no way at all, and they are off the title once it can be read`, () => {
    const title = P.lines[P.hero], r = title.width / 2, wide = shape === 'wide', all = P.loose.filter(b => b.length).map(b => t => World.where(b, t)), size = wide ? 8 : 4;
    for (const t of [2, 3, 4, 5, 6, 7, 8, 9]) {
      const crowd = []; for (const f of all) { const a = f(t - 0.1), b = f(t + 0.1); if (a && b) crowd.push([...a.map((x, d) => (x + b[d]) / 2), ...a.map((x, d) => (b[d] - x) / 0.2)]); }
      const near = crowd.filter(([x, y]) => Math.hypot(x / r, y / (0.6 * r)) < 1), same = near.filter(([x, y, , u, v]) => x * v - y * u > 0).length / near.length; assert.ok(near.length > 150, `${near.length} round the title at ${t}`); assert.ok(same > 0.25 && same < 0.78, `${(100 * same).toFixed(0)}% of them turn the same way round it at ${t}`);
      // Take whoever is in the same small box, and see whether they go round each other, once the way they all go is taken off
      const box = new Map(), turns = [0, 0]; for (const p of crowd) for (const i of [0, 0.5]) for (const j of [0, 0.5]) { const k = [Math.floor(p[0] / size + i), Math.floor(p[1] / size + j), Math.floor(p[2] / 20), i, j].join(); box.get(k)?.push(p) ?? box.set(k, [p]); }
      for (const c of box.values()) { if (c.length < 10) continue; const m = [0, 1, 3, 4].map(k => c.reduce((s, p) => s + p[k], 0) / c.length); let round = 0, most = 0; for (const p of c) { const x = p[0] - m[0], y = p[1] - m[1], u = p[3] - m[2], v = p[4] - m[3]; round += x * v - y * u; most += Math.hypot(x, y) * Math.hypot(u, v); } if (Math.abs(round) > 0.5 * most) turns[round > 0 ? 0 : 1]++; }
      if (process.env.SAY) console.log(shape, t, near.length, 'round the title', same.toFixed(2), 'the same way,', turns.join(' and '), 'small whirls each way'); assert.ok(Math.min(...turns) >= 5, `${turns} small whirls each way at ${t}`);
    }
    let over = 0; for (const f of all) { const q = f(title.end); if (q && Math.abs(q[0]) < r && q[1] < 1.2 * title.z && q[1] > -0.8 * title.z) over++; } if (process.env.SAY) console.log(shape, over, 'on top of the title'); assert.ok(over < 300, `${over} on top of the title as it can be read`);
  });
  test(`${shape}: a pen's color starts as many seconds before the writing as the menu says, on every line and with any timing`, () => {
    for (const set of [{}, { titleStart: 6, titleFirst: 0.05, titleRead: 8.7, titleSlow: 0 }, { titleStart: 2.75, titleFirst: 0.2, titleRead: 5.8, lineFirst: 0.3 }]) for (const early of [0.3, 2, 4]) { const K = { ...World.SET, ...set, penFrom: -early }; for (const l of P.lines) {
      const c = Pace.line(l, P, Object.keys(set).length ? K : Pace.SET), look = t => Guise.at(Pace.at(c, t) / l.tau, 9, K, 1, Pace.stage(c, t)).pen.near, plain = look(c.from - 30); assert.equal(look(c.from - early - 0.01), plain, `"${l.text}" has color ${early} s before its writing already`); assert.notEqual(look(c.from - early * 0.5), plain, `"${l.text}" has none yet`); assert.ok(Math.abs(Pace.stage(c, c.read) - 1) < 1e-6 && Math.abs(Pace.stage(c, c.from + 1e-6) - Pace.stage(c, c.from - 1e-6)) < 1e-4);
    } }
  });
  test(`${shape}: the opening stops when the title can be read, whatever the menu says, and the rest of the page is where it was`, () => {
    const title = P.lines[P.hero], cues = P.lines.filter(l => l.cue), cue = cues[0], stop = Pace.rest(P); assert.equal(stop, 10.05); assert.deepEqual(cues.map(l => l.text), ['scroll', '⇓']); assert.ok(cues[1].y - cue.y > 2 && cues[1].y - cue.y < 4 && Math.abs(cues[1].x + cues[1].width / 2) < 0.01, 'the arrow is right below the word');
    for (const set of [...TRIES, ...FAR]) {
      const K = settings(set), says = JSON.stringify(set), late = Pace.late(P, K), t = Pace.rest(P, K), c = Pace.line(title, P, K); assert.ok(Math.abs(t - stop) < 1e-9, says);
      for (const l of P.lines) { const c = Pace.line(l, P, K), clock = s => Pace.at(c, s); assert.ok(Math.abs(clock(c.read) / l.tau - 1) < 1e-6, `${says}: ${(clock(c.read) / l.tau).toFixed(3)} of "${l.text}" is written`); assert.ok(clock(-late) > -((l.from + P.before) * l.quick + Pace.LEAD), `${says}: "${l.text}" is from before anybody's lead-up`); for (let s = -late; s < P.T; s += 0.25) assert.ok(clock(s + 0.25) >= clock(s) - 0.02, `${says}: "${l.text}" goes back at ${s.toFixed(2)}`); }
      for (const [x, y] of [[c.slows, 1], [c.slows - 3, 1], [c.from, K.titleFirst], [c.read, K.titleSlow]]) assert.ok(Math.abs(Pace.shown(c, x) - y) < 1e-6, `${says}: it runs at ${Pace.shown(c, x).toFixed(3)}× at ${x.toFixed(2)}, not ${y}×`); assert.ok(Math.abs(Pace.at(c, c.from)) < 1e-6 && Math.abs(c.from + late - K.titleStart) < 0.06, `${says}: it starts when it says`);
      if (K.titleFirst <= 1 && !c.k && !K.titleLead.points) for (let s = -late; s < c.from - 0.02; s += 0.02) assert.ok(Pace.speed(c, s + 0.02) <= Pace.speed(c, s) + 1e-6, `${says}: the title really speeds up at ${s.toFixed(2)}, before its writing starts`);
      if (K.lineFirst <= 1 && !K.lineLead.points) for (const l of P.lines) { const c = Pace.line(l, P, K); if (l !== title) for (let s = c.begin; s < c.from - 0.02; s += 0.02) assert.ok(Pace.speed(c, s + 0.02) <= Pace.speed(c, s) + 1e-6, `${says}: "${l.text}" speeds up as it should slow down`); }
      if (!Object.keys(set).some(k => /^(line|creep|lift)/.test(k))) assert.ok(Math.abs(Pace.at(Pace.line(cue, P, K), t) / cue.tau - 1) < 0.1, 'and so is the word scroll');
    }
  });
}
