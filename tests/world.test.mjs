// node --test tests/world.test.mjs    Checks the two recordings of the home page as one simulation (tools/world.mjs).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { fonts, layout } from '../tools/layout.mjs';
import { curve } from '../tools/word.mjs';
const file = f => readFileSync(new URL(`../viewer/${f}`, import.meta.url)); globalThis.matchMedia = () => ({ matches: false }); for (const f of ['scene.js', 'world.js']) (0, eval)(file(f).toString());
const page = file('index.html').toString().replace(/<[^>]*>/g, '').replace(/&amp;/g, '&').replace(/\s+/g, ' ');

for (const shape of ['wide', 'tall']) {
  const P = World.parse(new Uint8Array(gunzipSync(file(`world-${shape}.bin`)))), plan = layout(shape);
  test(`${shape}: run forward from its start, every letter lands on its shape`, () => {
    assert.equal(P.lines.length, plan.lines.length); assert.equal(P.proof.letters, plan.lines.reduce((s, l) => s + l.letters.length, 0)); assert.equal(P.proof.lost, 0); assert.ok(P.proof.bodies > 10000); let worst = 0;
    for (const l of P.lines) {
      const strokes = plan.lines[l.id].letters.flatMap(k => fonts[l.face].glyphs[k.c].target.map(t => { const c = curve(t, 120); return c.map((v, i) => i % 2 ? -l.y + (v - 0.5) * l.z : k.x + v * l.z); }));
      for (const p of l.ink) for (let i = 0; i < p.x.length; i += 2) { let near = Infinity; for (const s of strokes) for (let j = 0; j < s.length; j += 2) near = Math.min(near, Math.hypot(s[j] - p.x[i], s[j + 1] - p.y[i])); worst = Math.max(worst, near / l.z); }
    }
    assert.ok(worst < 0.07, `a pen strays ${worst.toFixed(3)} of a letter's height`);
  });
  test(`${shape}: the page is a sheet, not a tunnel`, () => {
    for (const l of P.lines) for (const p of l.ink) for (const z of p.z) assert.ok(Math.abs(z) < P.W, `a stroke of "${l.text}" is ${z.toFixed(0)} deep, on a page ${P.W} wide`);
  });
  test(`${shape}: says the same as the page does without it`, () => {
    const blocks = []; for (const l of P.lines) { const last = blocks.at(-1); if (last && l.block !== undefined && last.block === l.block) last.text += ' ' + l.text; else blocks.push({ block: l.block, text: l.text }); } for (const { text } of blocks) assert.ok(page.includes(text.replace(' Scroll to move time.', '')) || ['scroll', 'hello'].includes(text), text);
    for (const l of P.lines) for (const k of l.links) assert.ok(file('index.html').toString().includes(`href="${k.href}"`), k.href);
  });
  test(`${shape}: scrolling down only ever moves time forward, and reaches the end`, () => {
    for (const [w, h] of shape === 'wide' ? [[1280, 800], [1920, 1080], [820, 1180], [1180, 620]] : [[390, 844], [360, 640], [700, 900]]) {
      const unit = Math.min(w / P.W, shape === 'wide' ? 15 : 17), way = World.route(P, h / unit, unit); let t = -1, y = -1; for (let s = 0; s <= way.length; s += 7) { const n = way.at(s); assert.ok(n.t >= t && n.y >= y - 1e-9, `${w}x${h} at ${s}`); t = n.t; y = n.y; } const end = way.at(way.length); assert.ok(end.t >= Math.max(...P.lines.map(l => l.end)) && end.t <= P.T, `ends at ${end.t} of ${P.T}`);
      assert.equal(way.at(0).t, 0); assert.ok(way.at(way.open).t >= P.lines[P.hero].end, 'the title is up where the opening stops');
      const pace = s => { const a = way.at(s), b = way.at(s + 1); return [(b.y - a.y) * unit, b.t - a.t]; }; for (let s = 1; s < way.length - 12; s++) { const a = pace(s), b = pace(s + 10); assert.ok(Math.abs(b[0] - a[0]) < 0.12 && Math.abs(b[1] - a[1]) < 0.001, `${w}x${h}: a jolt at ${s}`); }
      for (const t of [3, 6.3, 11, 25, 40]) assert.ok(Math.abs(way.at(way.find(t)).t - t) < 1e-3);
    }
  });
}
