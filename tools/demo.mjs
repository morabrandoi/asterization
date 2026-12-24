// node tools/demo.mjs   ->   viewer/demo.json, the recorded data behind the pictures on the home and discovery pages.
//
//   film   every step the solver took to find one letter: what its masses would draw on their own at that moment
//   word   a whole word solved in one gravity (see word.mjs)
//   fonts  just enough letters of each other font to write its own name, and a few emoji
import { readFileSync, writeFileSync } from 'node:fs';
import { curve, read, solveWord } from './word.mjs';
const LETTER = 's', SEED = 2, WORD = 'asterization', FACES = '😀😻♡♫☕⚓', home = 'EBGaramond', round = (x, d) => +x.toFixed(d), triples = a => Array.from({ length: a.length / 3 }, (_, i) => [0, 1, 2].map(d => +a[3 * i + d].toPrecision(9)));

const font = read(home), g = font.glyphs[LETTER], path = curve(g.target[0]), stages = Object.values(Solver.STAGE), looks = [];
const it = Solver.solve([path], { budget: 60, seed: SEED }); let r;
while (!(r = it.next()).done) {
  const { path: at, frames, spring, coupling, stage, pens } = r.value, n = at.length / 3 / (frames + 1), aim = Solver.thin(path, frames), pen = [], cross = []; let sum = 0;
  for (let f = 0; f <= frames; f++) { const o = 3 * n * f; pen.push(round(at[o], 3), round(at[o + 1], 3)); sum += (at[o] - aim[2 * f]) ** 2 + (at[o + 1] - aim[2 * f + 1]) ** 2; }
  for (let b = pens; b < n; b++) for (let f = 1; f <= frames; f++) { const p = 3 * (n * (f - 1) + b), q = p + 3 * n; if (at[p + 2] * at[q + 2] <= 0) { const k = at[p + 2] / (at[p + 2] - at[q + 2] || 1); cross.push([0, 1].map(d => round(at[p + d] * (1 - k) + at[q + d] * k, 3)).concat(round((f - 1 + k) / frames, 3))); break; } }
  looks.push({ stage: stages.indexOf(stage), spring, coupling: round(coupling, 3), off: round(Math.sqrt(sum / (frames + 1)), 5), pen, cross });
}
const s = r.value; if (!s.ok || s.tries > 1) throw Error('the recorded solve should work first time');
const film = { letter: LETTER, advance: g.advance, aim: [...Solver.thin(path, 60)].map(x => round(x, 3)), stages, looks, pens: s.pens, q: triples(s.q), v: triples(s.v), m: [...s.m].map(m => +m.toPrecision(9)), rms: round(s.rms, 5), worst: round(s.worst, 5) };

const w = solveWord(WORD, font, 12); if (!w.ok) throw Error('the word should hold');
const front = new Set(w.pens), order = [...w.pens, ...w.m.keys()].filter((b, i) => i < w.pens.length || !front.has(b)), pick = a => order.map(b => [0, 1, 2].map(d => +a[3 * b + d].toPrecision(9)));
const word = { text: WORD, width: round(w.width, 4), pens: w.pens.length, q: pick(w.q), v: pick(w.v), m: order.map(b => +w.m[b].toPrecision(9)), rms: round(w.rms, 5), worst: round(w.worst, 5) };

const some = (name, chars) => { const f = read(name); return { font: f.font, space: f.space, softening: f.softening, glyphs: Object.fromEntries([...new Set(chars ?? f.font.replace(/ /g, ''))].map(c => { const { advance, pens, q, v, m } = f.glyphs[c]; return [c, { advance, pens, q, v, m }]; })) }; };
const fonts = ['Caveat', 'DejaVuSans', 'GrenzeGotisch', 'Oxanium', 'Pacifico', 'SpaceMono'].map(n => some(n)); fonts.push(some('Emoji', FACES));
writeFileSync(new URL('../viewer/demo.json', import.meta.url), JSON.stringify({ film, word, fonts }));
console.log(`film: ${looks.length} steps, worst ${film.worst}; word: ${word.m.length} bodies, worst ${word.worst}; ${fonts.length} fonts`);
