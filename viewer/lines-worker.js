importScripts('sim.js', 'ink.js', 'lines.js');
let fonts = [];
onmessage = ({ data }) => {
  if (data.fonts) { fonts = data.fonts; return; }
  const { id, run } = data, r = Lines.build(data.letters.map(l => ({ ...l, g: fonts[l.f].glyphs[l.c] })), fonts[0], data.field);
  postMessage({ id, run, ...r }, [r.trail, r.dust]);
};
