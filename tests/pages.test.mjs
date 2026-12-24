// node --test tests/*.mjs    Checks the home and discovery pages' words and recorded data, and the whole-word solver.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { curve, read, solveWord } from '../tools/word.mjs';
const root = new URL('../viewer/', import.meta.url), text = f => readFileSync(new URL(f, root), 'utf8'), demo = JSON.parse(text('demo.json')); (0, eval)(text('sim.js'));
const plain = html => html.replace(/<[^>]*>/g, ' ').replace(/&amp;/g, '&');

// How far each pen strays from its line, flying every body in one gravity.
function strays({ q, v, m }, lines, dy = 0) {
  const n = m.length, T = 600, at = []; const Q = Float64Array.from(q.flat()), V = Float64Array.from(v.flat()), keep = p => at.push(Array.from({ length: lines.length }, (_, i) => [p[3 * i], p[3 * i + 1] - dy])); keep(Q);
  for (const _ of Sim.march(Q, V, Float64Array.from(m), [[0, n, 1]], 0.0025, 1, 2, T, (s, p) => keep(p), T)); let worst = 0;
  lines.forEach((line, i) => { for (let s = 0; s <= T; s += 5) { const [x, y] = at[s][i]; let best = 9; for (let k = 2; k < line.length; k += 2) { const ax = line[k - 2], ay = line[k - 1], bx = line[k] - ax, by = line[k + 1] - ay, u = Math.max(0, Math.min(1, ((x - ax) * bx + (y - ay) * by) / (bx * bx + by * by || 1))); best = Math.min(best, Math.hypot(ax + u * bx - x, ay + u * by - y)); } worst = Math.max(worst, best); } });
  return worst;
}
test('every word on the home page can be drawn in its typeface', () => {
  const fonts = [read('EBGaramond'), ...demo.fonts], page = text('index.html'), blocks = [...page.matchAll(/<(\w+)([^>]*\bdata-a\b[^>]*)>([\s\S]*?)<\/\1>/g)]; assert.ok(blocks.length > 12);
  for (const [, , attributes, inside] of blocks) { const face = +(attributes.match(/data-face="(\d)"/)?.[1] ?? 0); for (const c of plain(inside).replace(/\s/g, '')) assert.ok(fonts[face].glyphs[c]?.m.length, `${fonts[face].font} has no ${c}`); }
});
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
