// Where every letter of the home page goes, when the page is one simulation, and when it is written. The page is a flat drawing in space:
// x across, y down, in units of the body text's x-height. The browser scales the whole thing to fit the window.
import { read } from './word.mjs';
import '../viewer/ease.js';
import '../viewer/pace.js';
export const FACES = [['EBGaramond', 0.409], ['Caveat', 0.3543], ['DejaVuSans', 0.5473], ['GrenzeGotisch', 0.4661], ['Oxanium', 0.5201], ['Pacifico', 0.4752], ['SpaceMono', 0.4955], ['Emoji', 0.5473]];   // font, x-height at 1px
export const fonts = FACES.map(f => read(f[0]));
const NAMES = ['EB Garamond', 'Caveat', 'DejaVu Sans', 'Grenze Gotisch', 'Oxanium', 'Pacifico', 'Space Mono', '😃😻♡♫☕⚓'];
const SAY = {
  how: ['It only reads from here.', 'Each stroke is the trail of a speck falling through space. The strokes sit at different depths, so they line up from one direction only: yours. Drag to look from the side.'],
  gravity: ['Nothing steers the pen but gravity.', 'This s is one pen and thirteen moving masses. Each mass sweeps past, tugs the pen round its part of the curve, and leaves. Scroll to move time.'],
  solve: ['Every letter is found, not drawn.', 'It starts as a bad guess. Springs hold the pen on the letter while a solver works out where each mass should start. Then the springs let go, and what is left holds on gravity alone.'],
  fonts: ['Bring your own font.', 'Seven come ready. Drop in another and your browser solves it, letter by letter, while you watch. [Add a font](app.html#make)'],
  page: ['Then read a whole page in it.', 'Open any Wikipedia article and scroll. Lines gather as they arrive, hold while you read, and scatter as they leave. [Read an article](app.html#read)'],
};
// Two shapes of page: wide, and tall for phones. RATE: how much time passes per unit scrolled.
const SHAPES = {
  wide: { W: 120, edge: 8, gap: 5, split: 5 / 11, head: 2.26, name: 4.1, big: 10, s: 22, word: 100, rate: 0.05, swell: 110 },
  tall: { W: 44, edge: 2.8, gap: 0, split: 0, head: 1.7, name: 2.1, big: 4.4, s: 15, word: 40, rate: 0.045, swell: 80 },
};
export function layout(shape) {
  const O = SHAPES[shape], L = -O.W / 2 + O.edge, R = -L, lines = [], holds = []; let y = 0;
  const adv = (f, c) => f.glyphs[c]?.advance ?? 0, wide = (f, w) => [...w].reduce((s, c) => s + adv(f, c), 0);
  // One line of type. y: the middle of its small letters. tau: how long writing it takes.
  function line(text, { x = L, y, z, tau = 1, face = 0, tag = 'p', align = 'left', links = [], block, late = 0, cue }) {
    const f = fonts[face], width = (wide(f, text.replace(/ /g, '')) + f.space * (text.split(' ').length - 1)) * z; if (align === 'center') x -= width / 2; if (align === 'right') x -= width;
    const l = { text, x, y, z, tau, face, tag, width, links, letters: [], block, late, cue }; let at = x, i = 0; for (const c of text) { if (c === ' ') at += f.space * z; else { if (!f.glyphs[c]) throw Error(`no ${c}`); l.letters.push({ c, x: at, link: links.some(k => i >= k.from && i < k.to) }); at += adv(f, c) * z; } i += c.length; } lines.push(l); return l;
  }
  let blocks = 0;
  function flow(text, o) {                             // wrap to a width; [words](address) are links
    const words = [], block = blocks++; text.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, t, to) => t.split(' ').map(w => `${w}\u0001${to}`).join(' ')).split(' ').forEach(w => { const [t, to] = w.split('\u0001'); words.push({ t, to }); });
    const f = fonts[0]; let row = [], w = 0, y = o.y; const out = () => { let s = ''; const links = []; for (const k of row) { if (s) s += ' '; const from = s.length; s += k.t; if (k.to) { const last = links.at(-1); if (last && last.to === from - 1 && last.href === k.to) last.to = s.length; else links.push({ from, to: s.length, href: k.to }); } } line(s, { ...o, y, links, block }); y += o.pitch; row = []; w = 0; };
    for (const k of words) { const n = wide(f, k.t) * o.z; if (row.length && w + f.space * o.z + n > o.width) out(); w += (row.length ? f.space * o.z : 0) + n; row.push(k); } out(); return y - o.pitch;
  }
  function say(id) {                                     // a heading, and its paragraph beside it or below
    const [h, p] = SAY[id], full = R - L, col = O.split ? full * O.split - O.gap / 2 : full, H = { y, z: O.head, tau: 2, pitch: 2.65 * O.head, width: col, tag: 'h2' }, end = flow(h, H);
    const down = O.split ? y : end + 5.2, last = flow(p, { x: O.split ? L + full * O.split + O.gap / 2 : L, y: down, z: 1, pitch: 3.6, width: O.split ? full * (1 - O.split) - O.gap / 2 : full }); y = Math.max(end, last);
  }
  const hero = line('asterization', { x: 0, y: 0, z: 1, tau: 5, align: 'center', tag: 'h1' }), k = O.word / hero.width; hero.z = k; hero.x = -O.word / 2; hero.width = O.word; hero.letters.forEach(l => { l.x = hero.x + (l.x + O.word / k / 2) * k; });
  y = O.split ? 13 : 15; line('scroll', { x: 0, y, z: 1, align: 'center', late: 0.5, cue: true }); line('⇓', { x: 0, y: y + 2.9, z: 1.3, face: 7, align: 'center', late: 0.5, cue: true });      // cue: the page shows these only once it has waited a while (world.js)
  holds.push({ y: O.split ? 14 : 16, time: 1.9, screens: 0.45 });
  y += O.split ? 9 : 12; say('how'); holds.push({ y: y + 2, time: 4, screens: 1.4, turn: true });
  y += O.split ? 26 : 22; const box = O.s; y += box / 2 + 6; const s = line('s', { x: 0, y, z: O.s, tau: 10, align: 'center', tag: 'i' }); y += box * 0.5 + 7; say('gravity'); holds.push({ y: y + 2, time: 11, screens: 2.6, of: lines.indexOf(s) });
  y += O.split ? 26 : 22; y += box / 2 + 6; const film = { y, z: O.s }; y += box * 0.5 + 7; say('solve'); holds.push({ y: y + 2, time: 2, screens: 1 });
  y += 34; say('fonts'); y += O.split ? 12 : 9; NAMES.forEach((n, i) => { const f = [2, 4, 6].includes(i) ? 0.84 : 1, z = O.name * f * FACES[i][1] / FACES[0][1]; line(n, { x: i % 2 ? R : L, y, z, tau: 5, late: 8, face: i, align: i % 2 ? 'right' : 'left', tag: 'li' }); y += O.name * 2.75; });
  y += 24; say('page'); y += O.big * 1.7 + 4; line('386,587', { y, z: O.big, tau: 5 }); y += O.big * 0.6 + 6; flow('moving bodies in the article on gravity.', { y, z: 1.2, pitch: 4.2, width: R - L }); y = Math.max(...lines.map(l => l.y));
  y += O.split ? 44 : 36; const mine = line('hello', { x: 0, y, z: O.split ? 10 : 8, tau: 5, align: 'center', tag: 'i' }); y += O.split ? 24 : 20; line('Now write something.', { y, z: O.head, tau: 2, tag: 'h2' }); y += 7; const input = { x: L, y }; y += 7.5;
  if (O.split) { const a = line('Open the full tool', { y, z: 1, links: [{ from: 0, to: 18, href: 'app.html#write' }] }); line('See how we found it', { x: L + a.width + 5, y, z: 1, links: [{ from: 0, to: 19, href: 'discovery.html' }] }); }
  else { line('Open the full tool', { y, z: 1, links: [{ from: 0, to: 18, href: 'app.html#write' }] }); y += 4.4; line('See how we found it', { y, z: 1, links: [{ from: 0, to: 19, href: 'discovery.html' }] }); }

  // Time: when each line is finished, and the clock it keeps to itself from when its writing starts until it lets go (viewer/pace.js).
  // before: how long everything has been moving when the page opens, so that a title written later than planned still comes from somewhere.
  const end = y + 3, P = { W: O.W, before: 10, first: Pace.SET.titleRead - 0.5, rate: O.rate, holds, end, hero: 0, letter: lines.indexOf(s) }, when = Y => Pace.when(P, Y); P.T = Math.ceil(when(end) + 0.5);
  lines.forEach((l, i) => {
    l.id = i; const hold = holds.find(h => h.of === i); l.end = Pace.snap(l === hero ? Pace.SET.titleRead : l.tag === 'li' ? when(l.y + l.late) : l.late ? P.first + l.late : hold ? when(hold.y) + hold.time - 0.8 : when(l.y));
  });
  lines.forEach(l => Object.assign(l, Pace.tape(l, P)));
  // Depth, which the front cannot see. The page is one sheet with a slow swell in it, deeper under big letters. That is what
  // color shows, so every line fades from gold to coral and back; from the side, the page is a wave.
  lines.forEach(l => { const deep = 4 + 1.5 * l.z; l.wave = deep + 1.5 * l.z; l.letters.forEach(k => { k.deep = deep * Math.sin(2 * Math.PI * (k.x / O.swell + l.y / 130)); }); });
  return { ...P, shape, lines, film, mine: mine.id, input, k };
}
if (process.argv[1]?.endsWith('layout.mjs')) for (const s of ['wide', 'tall']) {
  const P = layout(s); let n = 0, b = 0; for (const l of P.lines) for (const k of l.letters) { n++; b += fonts[l.face].glyphs[k.c].m.length; }
  console.log(s, { lines: P.lines.length, letters: n, bodies: b, end: +P.end.toFixed(1), T: P.T, holds: P.holds.map(h => +h.y.toFixed(1)) }); for (const l of P.lines) console.log(' ', l.y.toFixed(1).padStart(6), `${l.from.toFixed(2)}-${l.end.toFixed(2)}-${l.out.toFixed(2)}`, 'slow', l.slow.toFixed(3), 'rate', l.rate.toFixed(2), l.turns, 'z', l.z.toFixed(2), 'x', l.x.toFixed(1), l.text);
}
