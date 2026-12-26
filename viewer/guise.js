// How bodies look over time. Far from the reading moment pens and masses are the same anonymous specks, each like some star in the sky (star, vary: see ink.js), so nothing gives
// the words away. As the moment nears, pens take on color, weight and a long trail of ink while masses sink into the
// background. Afterwards they turn back into specks.
globalThis.Guise = (() => {
  const SPECK = { near: '#eadfe2', far: '#8f7d98', life: 0.05, fade: 0.06, width: 1.7, alpha: 0.75 };
  const PEN = { near: '#ffd36b', far: '#ff6d5e', near2: '#a9e4ff', far2: '#7fa8ff', fade: 0.07, alpha: 1, dot: 1 };       // 2: links. dot: as wide as its stroke, which ends clean
  const MASS = { near: '#a08fa8', far: '#85758e', life: 0.02, fade: 0.05, width: 1.4, alpha: 0.45, star: 0.8 };      // star: how much of a star each still is, in color and brightness, next to a letter
  // How big a body's dot is, for its mass, next to a pen's stroke: like balls of the same stuff, so eight times the mass is twice as wide. Pens weigh nothing, and look like the lightest masses.
  const girth = m => 0.4 * Math.cbrt(Math.max(m, 0.12));
  // When it happens: 0 is when writing starts and 1 when all of it is there. Before that it is in seconds, where whoever draws it says how many there are to go (`when`), or else in writing times. Pens take on their color, and their width, and masses their looks, from one moment to another, and
  // turn back from one to another. The tail starts growing at tailFrom, and from inkBack to inkGone it is taken up again. In between it is as long as what the pen has written, wherever it started. massChange: whether masses take on a look of their own at all. tail, massTail: how long the tails of specks and of masses near their letter are.
  const SOFT = Ease.LIST['Ease in-out'], SET = { penFrom: -0.3, penTo: 1, penBack: 1.12, penGone: 1.98, widthFrom: -0.3, widthTo: 1, widthBack: 1.12, widthGone: 1.98, massChange: true, massFrom: -0.3, massTo: 1, massBack: 1.12, massGone: 1.98, tailFrom: 0, inkBack: 1.2, inkGone: 1.98, tail: SPECK.life, massTail: MASS.life,
    penIn: SOFT, penOut: SOFT, widthIn: SOFT, widthOut: SOFT, massIn: SOFT, massOut: SOFT, tailIn: Ease.LIST.Linear, tailOut: SOFT, penStay: Ease.LIST.Linear, widthStay: Ease.LIST.Linear, massStay: Ease.LIST.Linear, tailStay: Ease.LIST.Linear };      // how each of those gets from one to the other (ease.js)
  const mix = (a, b, f) => a + (b - a) * f;
  const parts = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)), blend = (a, b, f) => '#' + parts(a).map((v, i) => Math.round(mix(v, parts(b)[i], f)).toString(16).padStart(2, '0')).join('');
  // The color and weight that make pens stand out ease in from a little before writing starts, and ease out just as slowly.
  // 0: indistinguishable, 1: pens are pens. Ink stays from the first stroke on, holds a while after the last, then is taken up again in the order it was laid.
  const apart = (t, K, k) => Ease.run(K[k + 'In'], t, K[k + 'From'], 0, K[k + 'To'], 1) * Ease.run(K[k + 'Stay'], t, K[k + 'To'], 1, K[k + 'Back'], 1) * Ease.run(K[k + 'Out'], t, K[k + 'Back'], 1, K[k + 'Gone'], 0);
  // How long a pen's tail is. From FULL on, before the letter can be read, it reaches back to where its stroke starts, no further and no less: when it starts to grow only decides how it gets there.
  const FULL = 0.9, tailed = (t, K, tail, when, pace) => { const f = Ease.run(K.tailIn, when, K.tailFrom, 0, FULL, 1); return mix(tail, t < FULL ? Math.max(Math.min(FULL * f, t - Math.min(0, K.tailFrom) * pace), tail * (1 - f)) : t, Ease.run(K.tailStay, when, FULL, 1, K.inkBack, 1) * Ease.run(K.tailOut, when, K.inkBack, 1, K.inkGone, 0)); };
  const turn = (to, f, width, thick = f) => ({
    near: blend(SPECK.near, to.near, f), far: blend(SPECK.far, to.far, f), near2: blend(SPECK.near, to.near2 ?? to.near, f), far2: blend(SPECK.far, to.far2 ?? to.far, f),
    width: mix(SPECK.width, width ?? to.width, thick), alpha: mix(SPECK.alpha, to.alpha, f),
  });
  // width: the pen's full stroke width. dot(m) is the size of the dot of a mass that weighs m, and dot() of a pen's. unit: a speck's unit of time, in writing times. pace: how much is written in a second as the writing starts. show: how far a pen may stand out at all, from 0, a speck like any other, to 1, all that its moment asks for.
  function at(t, width, K = SET, unit = 1, when = t, pace = 1, show = 1) {
    const f = show * apart(when, K, 'pen'), thick = show * apart(when, K, 'width'), g = K.massChange ? apart(when, K, 'mass') : 0, tail = K.tail * unit, rest = SPECK.fade * unit;
    return { apart: f, set: g, pen: { ...turn(PEN, f, width, thick), life: mix(tail, tailed(t, K, tail, when, pace), show), fade: mix(rest, PEN.fade, f), star: 1 - f, vary: 1 - thick }, mass: { ...turn(MASS, g), life: mix(tail, K.massTail * unit, g), fade: mix(rest, MASS.fade * unit, g), star: mix(1, MASS.star, g), vary: 1 - g }, dot: m => m === undefined ? mix(girth(0), PEN.dot, thick) : girth(m) };
  }
  return { SET, SPECK, MASS, FULL, at, blend };
})();
