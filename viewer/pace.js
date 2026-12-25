// How time passes on the home page: when the reading line gets to each part of it, and the clock each line of type keeps to itself.
// Used by the page (world.js) and by what records it (tools/layout.mjs). SET is how the page runs unless told otherwise (tune.js).
globalThis.Pace = (() => {
  // A line's own clock is a graph of how fast it runs, in points with an easing between each two, which can have points of its own (ease.js). 1 is as fast as everybody's.
  const SET = {
    // The title, in time as the page shows it: when its writing starts, and when it can be read, which is also when it is slowest, and how fast it is at each: titleFirst and titleSlow. The page opens at 1, and
    // titleLead is how it gets from there to its writing. Until it can be read these are only next to each other: how fast 1 is next to everybody's speed follows, so that it is always all there in time.
    titleLead: [1 / 3, 0, 2 / 3, 1], titleStart: 6, titleFirst: 1, titleIn: [0.75, 0, 0.85, 1], titleRead: 10.05, titleSlow: 0,
    // It lets go this long after the page stops at "It only reads from here." as recorded, so that it stays where it is on the t of the page when the others move, and this fast.
    titleOut: 0.04, titleGo: 0.15, titleUp: { points: [[12.15, 0]], eases: [[0.4525035, 0, 0.7711774, 0], [1 / 3, 1 / 3, 2 / 3, 2 / 3]] },
    // Or it lets go the moment it can be read, and gets back up to everybody's speed from there.
    titleAtOnce: false,
    // Every other line can be read when the page gets to it, and its writing starts a fixed time before. It is slowest then, and stays that slow. creep: how much of a letter goes by all that time.
    // lineLead: how it gets there from everybody's speed, which is 1, over the last BEFORE seconds, or from as far back as its first point
    lineLead: [1 / 3, 0, 2 / 3, 1], lineFirst: 0.8, lineIn: [0.8, 0, 0.6, 0], creep: 0.04, lineStay: Ease.LIST.Linear,
    // How far above the reading line it lets go, in x-heights of the body text, over how long it picks up before that, and how much of a letter goes by per unit of time once it has.
    leave: 40, lift: 1, lineUp: [0.55, 0, 0.85, 0], pace: 0.7,
    lineAtOnce: false,
  };
  // How the recording is kept. From when its writing starts a line is on its own, so how fast its clock runs from then on changes nothing in it (tools/flight.m). It is kept as closely as its strokes need until here, and
  // then at a steady speed, the one it ends up at on the page too. Only the title is meant to linger longer than that.
  const TAPE = { ...SET, titleFirst: 0.8, titleSlow: 0.04, titleOut: 2.94, titleGo: 1.5, titleUp: [0.9, 0, 0.9, 0] };
  // A line is finished when the reading line of the window reaches it; a hold lets time pass with the page standing still.
  const when = (P, Y) => P.first + 0.3 + P.rate * Math.max(0, Y - 10) + P.holds.reduce((s, h) => s + (h.y < Y ? h.time : 0), 0), snap = t => Math.round(t * 60) / 60, { area } = Ease;
  // The opening comes to rest when the title can be read. If that is sooner or later than in the recording, then all of the page is: it opens `late` that much earlier in the simulation, so that whatever the
  // title waits for, everything after it waits too. rest: when the opening stops, in the recording's time. What the page shows as t is that time and `late`.
  const late = (P, K = SET) => Math.min(P.before, K.titleRead - SET.titleRead), rest = (P, K = SET) => K.titleRead - late(P, K);
  // A line is at its best at one moment: when all of it is there and nothing has run on past the end of its stroke. That is when it can be read, and when its clock is slowest.
  // SOON: how long after the reading line gets to it a line is there, for each unit of time it slows down over, up to 3. CRAWL: the fastest it creeps while it is read, however short that is.
  // RAMP: over how long a line gets from everybody's speed to the one it slows down from, if that is higher. SETTLE: over how long it gets from the speed it is written at to that at which it is read.
  // LEAD: how far back before the recording a line can go. That far out nobody pulls much on anybody, so everyone comes from there as they were going when it starts (world.js). SLOWS: how many times as fast as when
  // its writing starts the title is before it slows down, at least, unless the graph says less.
  const BEFORE = 5, LEAD = 1000, SLOWS = 1.5, SOON = 0.14, CRAWL = 0.2, RAMP = 1.5, SETTLE = 0.5, STILL = 0.002, SMOOTH = Ease.LIST['Ease in-out'];
  function line(l, P, K = SET) {
    const title = l.id === P.hero, s = l.id === P.letter, { tau } = l, stop = when(P, P.holds.find(h => h.turn).y), past = l.y + K.leave + (P.W < 60 ? 3 : 0) + (l.z > 3 ? 0.2 * l.z : 0), stay = !title && past - K.leave + SET.leave > P.end, tidy = K === TAPE ? snap : t => t;
    const short = Math.min(3, tau), read = title ? rest(P, K) : l.end + SOON * short; let from = title ? Math.min(K.titleStart - late(P, K), read - 0.05) : read - tau - 0.25 * short; if (!title || K === TAPE) from = Math.floor(from * 60 + 1e-6) / 60;
    const once = !stay && (title ? K.titleAtOnce : K.lineAtOnce), later = stay ? P.T : Math.max(read + 0.05, title ? tidy(stop + K.titleOut - late(P, K)) : Math.max(read + 0.3, snap(when(P, past)))), gap = later - read, out = once ? read : later;
    const lift = L => title ? gap : stay ? 0 : Math.min(L * (s ? 1.4 : 1), Math.min(0.98, 0.6 * Math.max(1, L / SET.lift)) * gap), rise = lift(K.lift), still = gap - rise, calm = gap - lift(SET.lift), slows = title ? -late(P, K) : from - Math.max(BEFORE, 0.05 - (K.lineLead.points?.[0][0] ?? 0));
    // How fast it is at each of the points: when it leaves everybody's, which the title does as the page opens, when its writing starts, when it can be read, and when it lets go
    const g1 = 1, g0 = title ? K.titleFirst : K.lineFirst, slow = title ? K.titleSlow : Math.min(CRAWL * Math.max(1, K.creep / SET.creep), K.creep * tau / calm, stay ? ((l.turns ?? Math.round(30 + 30 * SET.creep)) / 30 - 1) * tau / still : 9);
    const [lead, come, up] = title ? [K.titleLead, K.titleIn, K.titleUp] : [K.lineLead, K.lineIn, K.lineUp]; let go = title ? K.titleGo : K.pace * tau * (s ? 0.5 : tau > 1 ? 6 / 7 : 1);
    if (K === TAPE && !stay) go = slow + (((Math.round(30 * (tau + still * slow + rise * (slow + (go - slow) * area(up, 1))) / tau) / 30 - 1) * tau - still * slow) / rise - slow) / area(up, 1); if (stay) go = slow;      // a recording has to end on a whole thirtieth of a writing time
    // From each of those to the next, by way of any points in between. The title's are at a t of the page. For the rest they are so long before the writing starts, at a share of it, at a share of the time until the line lets go, or so long before it does.
    const flat = title ? 0 : tau - short, there = title ? x => x - late(P, K) : null, run = (e, t, a, to, b, where) => Ease.pieces(e, t, a, to, b, there ?? where);
    const lean = run(lead, slows, g1, from, g0, x => from + x), write = run(come, from + flat, g0, read, slow, x => from + flat + x * (read - from - flat)), stays = run(stay ? Ease.LIST.Linear : K.lineStay, read, slow, read + still, slow, x => read + x * gap), rises = run(up, read + still, slow, read + gap, go, x => read + gap + x * rise / K.lift);
    let turns = 30 * (tau + Ease.sum(stays) + Ease.sum(rises)) / tau; if (K === TAPE) turns = Math.round(turns); if (once) turns = 30;      // how far it has got when it lets go, in thirtieths of a writing time
    // Until it can be read these are only next to each other. It has to be all written by then, so it is written `times` as fast as that. STILL: so that it gets there even if it is given no speed at all.
    // flat: only the biggest letters are written at one speed first, and slow down over the rest of the time.
    const whole = read - from, times = tau / (STILL * whole + g0 * flat + Ease.sum(write)), last = write.at(-1), least0 = Math.min(slow, ...[...stays, ...rises].slice(1).map(p => p.a)), real = g => times * (g + STILL), over = stay ? 0 : real(last.e === 'hold' ? last.a : slow) - slow;
    const c = { l, from, read, out, tau, title, once, stay, slows, g1, g0, slow, go, lean, write, stays, rises, times, flat, rise, still, calm, turns, rate: once ? slow : go, real, k: 0, over, settle: Math.min(SETTLE, gap / 2, Math.min(0.1 * tau, once ? 9 : least0 * gap / 2) / Math.max(1e-9, Math.abs(over))), gap };
    // Before its writing starts it really slows down to the speed that starts at, `first`, from `full`. For the title that is as many times as fast as on the graph, or if that is
    // more than was recorded before that, as fast as that allows, but SLOWS times `first` at least. It goes at that speed from when the page opens. The rest come from everybody's speed, and get to be faster than that only if they are written faster.
    const open = -late(P, K), have = l.out === undefined ? Infinity : (l.from + P.before - 0.2) * (l.quick ?? 1), first = real(g0), ahead0 = Math.max(0, slows - open);
    // Of a speed on the way there: how much of it is `full`, and what there is besides. It is as far between that and `first` as it is on the graph, or less than `first` if it is meant to get faster from there.
    const share = g => g >= g0 && g0 < 1 ? (g - g0) / (1 - g0) : 0, besides = g => g >= g0 && g0 < 1 ? first * (1 - share(g)) : real(g), most1 = (have - Ease.sum(Ease.map(lean, besides))) / (ahead0 + Ease.sum(Ease.map(lean, share)) || 1e-9);
    const full = title ? Math.min(real(1), Math.max(most1, SLOWS * first)) : Math.max(1, first);
    // begin: from when. A line that is written faster than everybody goes, and has nothing to slow down from, only gets that fast right before
    const begin = !title && !lead.points && g0 <= 1 && first > 1 ? from - 1 : slows, leans = Ease.map(begin === slows ? lean : run(lead, begin, g1, from, g0, x => from + x), g => besides(g) + share(g) * full); Object.assign(c, { first, full, begin, leans, pre: Ease.sum(leans), base: title ? full : 1 });
    if (l.out === undefined) return c;
    // And if even that is further back than LEAD, then it gets there from ever slower
    const most = ahead(c, open), all = have + LEAD; if (most > all) { let a = 0, b = 50; for (let i = 0; i < 50; i++) { const m = (a + b) / 2; -Math.expm1(-m * most) / m > all ? a = m : b = m; } c.k = b; }
    if (stay) return c;
    // A line may let go at another moment or speed than the recording is kept by. It is then `off` by some time, and drifts back into step, so that
    // everything it was made of still comes and goes out of sight.
    const { rate } = c, off = l.out + (turns - l.turns) / 30 * tau / l.rate - out, back = Math.max(2, Math.abs(off)); return Object.assign(c, { was: l, off, back, bend: rate / l.rate - 1 + off / back });
  }
  // What the recording needs to know about a line: when its writing starts, and how it is kept from there. quick: how many times as fast as the font has it the title is written as it starts. Its masses are that much squared as
  // heavy, so that is how fast it really goes, and nobody is shown sooner or later than anybody else on their way there.
  const tape = (l, P) => { const { out, turns, rate, slow } = line(l, P, TAPE), { from, first } = line(l, P); return { from: snap(from), out, turns, rate, slow, quick: l.id === P.hero ? first : 1 }; };
  // How far it still has to go at t, before its writing starts
  function ahead(c, t) {
    if (t >= c.begin) return c.pre - Ease.sum(c.leans, t);
    const u = Math.max(0, (t - c.begin) / RAMP + 1); return c.pre + c.base * (c.begin - t) + (c.full - c.base) * RAMP * (0.5 - u ** 3 + u ** 4 / 2);
  }
  // As fast as it was given: 1 until it starts to slow down, and next to everybody's speed once it can be read. This is what the graphs show.
  function shown(c, t) {
    if (t < c.slows) return 1; if (t < c.from) return Ease.value(c.lean, t);
    if (t < c.read - 1e-9) return t < c.from + c.flat ? c.g0 : Ease.value(c.write, t);
    if (t < c.out) return Ease.value(t < c.read + c.still ? c.stays : c.rises, t);
    const { was, off, back, bend } = c, s = t - c.out; return was ? was.rate * (1 + (bend - (off + bend * s) / back) * Math.exp(-s / back)) : c.go;
  }
  // It is written faster or slower than that, by `over` when it can be read, which goes away right after, along with how far that got it.
  function extra(c, t) {
    const s = t - c.read, m = c.settle; if (s < 0 || !c.over) return [0, 0]; if (s < m) return [c.over * (s - m * area(SMOOTH, s / m)), c.over * (1 - Ease.at(SMOOTH, s / m))];
    if (c.once || c.gap < 2 * SETTLE) return [c.over * m / 2, 0]; const long = c.gap - m, u = Math.min(1, (s - m) / long); return [c.over * m / 2 * (1 - Ease.at(SMOOTH, u)), u < 1 ? -c.over * m / 2 * 6 * u * (1 - u) / long : 0];
  }
  // What the clock says at t, in writing-speed time since the writing started, and how fast it runs then.
  function at(c, t) {
    if (t < c.from) { const x = ahead(c, t); return c.k ? Math.expm1(-c.k * x) / c.k : -x; }
    if (t < c.read) return c.times * (STILL * (t - c.from) + c.g0 * Math.min(t - c.from, c.flat) + Ease.sum(c.write, t));
    const [more] = extra(c, t); if (t < c.out) return c.tau + more + Ease.sum(c.stays, t) + Ease.sum(c.rises, t);
    const { was, off, back, bend } = c, s = t - c.out; return more + (was ? was.turns / 30 * c.tau + was.rate * (t + (off + bend * s) * Math.exp(-s / back) - was.out) : c.turns / 30 * c.tau + c.go * s);
  }
  function speed(c, t) {
    if (t < c.from) { const x = c.k ? Math.exp(-c.k * ahead(c, t)) : 1; if (t >= c.begin) return x * Ease.value(c.leans, t); return x * (c.base + (c.full - c.base) * Ease.at(SMOOTH, (t - c.begin) / RAMP + 1)); }
    return t < c.read ? c.real(shown(c, t)) : shown(c, t) + extra(c, t)[1];
  }
  // Where a line is, for how it looks: seconds before its writing starts, and from then on how much of it is written, 1 being all of it
  const stage = (c, t) => t < c.from ? t - c.from : at(c, t) / c.tau;
  return { SET, LEAD, when, snap, late, rest, line, tape, at, speed, shown, stage };
})();
