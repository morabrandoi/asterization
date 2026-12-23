// How bodies look over time. Far from the reading moment pens and masses are the same anonymous specks, so nothing gives
// the words away. As the moment nears, pens take on color, weight and a long trail of ink while masses sink into the
// background. Afterwards they turn back into specks.
globalThis.Guise = (() => {
  const SPECK = { near: '#eadfe2', far: '#8f7d98', life: 0.05, fade: 0.06, width: 1.7, alpha: 0.75, dot: 0.72 };
  const PEN = { near: '#ffd36b', far: '#ff6d5e', near2: '#a9e4ff', far2: '#7fa8ff', fade: 0.07, alpha: 1, dot: 1.35 };       // 2: links
  const MASS = { near: '#a08fa8', far: '#85758e', life: 0.02, fade: 0.05, width: 1.4, alpha: 0.45 };
  const smooth = (a, b, x) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); }, mix = (a, b, f) => a + (b - a) * f;
  const parts = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), blend = (a, b, f) => '#' + parts(a).map((v, i) => Math.round(mix(v, parts(b)[i], f)).toString(16).padStart(2, '0')).join('');
  // Writing runs from t = 0 to 1. The color and weight that make pens stand out ease in from a little before it starts,
  // and ease out just as slowly. apart, 0: indistinguishable, 1: pens are pens.
  const apart = t => smooth(-0.3, 1, t) * (1 - smooth(1.12, 1.98, t));
  // Ink stays from the first stroke on, holds a while after the last, then is taken up again in the order it was laid.
  const ink = t => Math.max(SPECK.life, t - smooth(1.2, 1.98, t) * (t - SPECK.life));
  const turn = (to, f, width) => ({
    near: blend(SPECK.near, to.near, f), far: blend(SPECK.far, to.far, f), near2: blend(SPECK.near, to.near2 ?? to.near, f), far2: blend(SPECK.far, to.far2 ?? to.far, f),
    life: mix(SPECK.life, to.life ?? 1, f), fade: mix(SPECK.fade, to.fade, f), width: mix(SPECK.width, width ?? to.width, f), alpha: mix(SPECK.alpha, to.alpha, f),
  });
  // width: the pen's full stroke width. dot(own) is the size of a body's dot, given the size it has when fully itself.
  function at(t, width) { const f = apart(t); return { apart: f, pen: { ...turn(PEN, f, width), life: ink(t) }, mass: turn(MASS, f), dot: own => mix(SPECK.dot, own ?? PEN.dot, f) }; }
  return { at };
})();
