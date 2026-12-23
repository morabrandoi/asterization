importScripts('solver.js');
// slow: show every improvement for at least this long, because the solving is worth watching
onmessage = async ({ data: { id, paths, budget, slow } }) => {
  const it = Solver.solve(paths, { budget }); let shown = 0, looks = 0, look = null, r;
  while (!(r = it.next()).done) {
    look = r.value; const hold = slow * (looks < 14 ? 2.5 : 0.8), wait = hold - (performance.now() - shown);   // linger on the scribbles
    if (slow && wait > 0) await new Promise(f => setTimeout(f, wait));
    if (performance.now() - shown >= Math.max(40, hold - 2)) { looks++; shown = performance.now(); postMessage({ id, look }); }
  }
  postMessage({ id, look, done: r.value });
};
