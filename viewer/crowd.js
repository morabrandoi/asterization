// Gravity for a crowd: hundreds of thousands of bodies, every one pulling on every other.
//
// Adding up every pair is hopeless at that size (Barnes and Hut, 1986, is the way out). Bodies are sorted into a tree
// of cells. Something close by pulls body by body; a clump that looks small from here pulls as one body at its centre
// of mass. The pull depends only on where the bodies are, so leapfrog still runs exactly backwards.
globalThis.Crowd = (() => {
  const LEAF = 24, THETA = 0.65, BITS = 10;
  const spread = x => { x = (x | x << 16) & 0x030000FF; x = (x | x << 8) & 0x0300F00F; x = (x | x << 4) & 0x030C30C3; return (x | x << 2) & 0x09249249; };

  // One reusable tree. load(q, m, n) sorts n bodies and sums the cells.
  function tree(room) {
    let key, tmpK, ord, tmpO, X, Y, Z, M; const count = new Uint32Array(1024);
    let nodes = 0, lo, hi, kids, cx, cy, cz, cm, rad, x0, y0, z0, x1, y1, z1;
    const grow = n => {
      room = Math.ceil(n * 1.2) + 64; key = new Uint32Array(room); tmpK = new Uint32Array(room); ord = new Uint32Array(room); tmpO = new Uint32Array(room); [X, Y, Z, M] = [0, 0, 0, 0].map(() => new Float64Array(room));
      const c = room + 64; lo = new Int32Array(c); hi = new Int32Array(c); kids = new Int32Array(c); [cx, cy, cz, cm, rad, x0, y0, z0, x1, y1, z1] = Array.from({ length: 11 }, () => new Float64Array(c));
    };
    grow(room);
    const next = []; let queue = new Int32Array(1024), shift = new Int32Array(1024);
    function load(q, m, n) {
      if (n > room) grow(n); let ax = Infinity, ay = Infinity, az = Infinity, bx = -Infinity, by = -Infinity, bz = -Infinity;
      for (let i = 0; i < n; i++) { const x = q[3 * i], y = q[3 * i + 1], z = q[3 * i + 2]; if (x < ax) ax = x; if (x > bx) bx = x; if (y < ay) ay = y; if (y > by) by = y; if (z < az) az = z; if (z > bz) bz = z; }
      const s = ((1 << BITS) - 1e-3) / Math.max(bx - ax, by - ay, bz - az, 1e-9);
      for (let i = 0; i < n; i++) { key[i] = spread((q[3 * i] - ax) * s | 0) | spread((q[3 * i + 1] - ay) * s | 0) << 1 | spread((q[3 * i + 2] - az) * s | 0) << 2; ord[i] = i; }
      for (let pass = 0; pass < 30; pass += 10) {                                // radix sort along a space-filling curve
        count.fill(0); for (let i = 0; i < n; i++) count[key[i] >>> pass & 1023]++;
        for (let i = 0, t = 0; i < 1024; i++) { const c = count[i]; count[i] = t; t += c; }
        for (let i = 0; i < n; i++) { const d = count[key[i] >>> pass & 1023]++; tmpK[d] = key[i]; tmpO[d] = ord[i]; }
        [key, tmpK] = [tmpK, key]; [ord, tmpO] = [tmpO, ord];
      }
      for (let i = 0; i < n; i++) { const o = ord[i]; X[i] = q[3 * o]; Y[i] = q[3 * o + 1]; Z[i] = q[3 * o + 2]; M[i] = m[o]; }
      // Cells, parents before children; kids[i] is the first child and children are consecutive, ending where hi matches.
      nodes = 1; lo[0] = 0; hi[0] = n; const level = [3 * (BITS - 1)]; let deep = shift; if (deep.length < lo.length) deep = shift = new Int32Array(lo.length); deep[0] = level[0];
      for (let i = 0; i < nodes; i++) {
        kids[i] = 0; const a = lo[i], b = hi[i], sh = deep[i]; if (b - a <= LEAF || sh < 0) continue;
        kids[i] = nodes; let p = a; while (p < b) { const o = key[p] >>> sh & 7; let l = p + 1, h = b; while (l < h) { const mid = l + h >> 1; (key[mid] >>> sh & 7) === o ? l = mid + 1 : h = mid; } lo[nodes] = p; hi[nodes] = l; deep[nodes++] = sh - 3; p = l; }
      }
      for (let i = nodes - 1; i >= 0; i--) {
        let mass = 0, sx = 0, sy = 0, sz = 0, a0 = Infinity, a1 = Infinity, a2 = Infinity, b0 = -Infinity, b1 = -Infinity, b2 = -Infinity;
        if (kids[i]) for (let k = kids[i]; ; k++) { const w = cm[k]; mass += w; sx += w * cx[k]; sy += w * cy[k]; sz += w * cz[k]; if (x0[k] < a0) a0 = x0[k]; if (y0[k] < a1) a1 = y0[k]; if (z0[k] < a2) a2 = z0[k]; if (x1[k] > b0) b0 = x1[k]; if (y1[k] > b1) b1 = y1[k]; if (z1[k] > b2) b2 = z1[k]; if (hi[k] === hi[i]) break; }
        else for (let k = lo[i]; k < hi[i]; k++) { const w = M[k], x = X[k], y = Y[k], z = Z[k]; mass += w; sx += w * x; sy += w * y; sz += w * z; if (x < a0) a0 = x; if (y < a1) a1 = y; if (z < a2) a2 = z; if (x > b0) b0 = x; if (y > b1) b1 = y; if (z > b2) b2 = z; }
        cm[i] = mass; const X0 = cx[i] = sx / mass, Y0 = cy[i] = sy / mass, Z0 = cz[i] = sz / mass; x0[i] = a0; y0[i] = a1; z0[i] = a2; x1[i] = b0; y1[i] = b1; z1[i] = b2;
        rad[i] = (Math.max(X0 - a0, b0 - X0) ** 2 + Math.max(Y0 - a1, b1 - Y0) ** 2 + Math.max(Z0 - a2, b2 - Z0) ** 2) / THETA ** 2;
      }
    }
    // Walk the cells as seen from a box. far(cell) for clumps that pull as one, near(from, to) for bodies pulling singly.
    function walk(a0, a1, a2, b0, b1, b2, far, near) {
      let top = 1; queue[0] = 0;
      while (top) {
        const i = queue[--top], x = cx[i], y = cy[i], z = cz[i], dx = x < a0 ? a0 - x : x > b0 ? x - b0 : 0, dy = y < a1 ? a1 - y : y > b1 ? y - b1 : 0, dz = z < a2 ? a2 - z : z > b2 ? z - b2 : 0;
        if (dx * dx + dy * dy + dz * dz > rad[i]) far(i); else if (!kids[i]) near(lo[i], hi[i]); else for (let k = kids[i]; ; k++) { queue[top++] = k; if (hi[k] === hi[i]) break; }
      }
    }
    let L = 0, lx = new Float64Array(4096), ly = lx.slice(), lz = lx.slice(), lm = lx.slice();
    const more = () => { const g = a => { const b = new Float64Array(a.length * 2); b.set(a); return b; }; lx = g(lx); ly = g(ly); lz = g(lz); lm = g(lm); };
    const far = i => { if (L >= lx.length) more(); lx[L] = cx[i]; ly[L] = cy[i]; lz[L] = cz[i]; lm[L++] = cm[i]; }, near = (a, b) => { while (L + b - a >= lx.length) more(); for (let k = a; k < b; k++) { lx[L] = X[k]; ly[L] = Y[k]; lz[L] = Z[k]; lm[L++] = M[k]; } };
    // Pull on bodies whose original number is below `mine`. Neighbours share one list of what pulls on them.
    function pull(a, mine, e2) {
      let work = 0;
      for (let g = 0; g < nodes; g++) {
        if (kids[g]) continue; let some = false; for (let k = lo[g]; k < hi[g] && !some; k++) some = ord[k] < mine; if (!some) continue;
        L = 0; walk(x0[g], y0[g], z0[g], x1[g], y1[g], z1[g], far, near); const px = lx, py = ly, pz = lz, pm = lm, n = L;
        for (let k = lo[g]; k < hi[g]; k++) {
          const o = ord[k]; if (o >= mine) continue; const x = X[k], y = Y[k], z = Z[k]; let ax = 0, ay = 0, az = 0;
          for (let j = 0; j < n; j++) { const dx = px[j] - x, dy = py[j] - y, dz = pz[j] - z, r2 = dx * dx + dy * dy + dz * dz + e2, f = pm[j] / (r2 * Math.sqrt(r2)); ax += dx * f; ay += dy * f; az += dz * f; }
          a[3 * o] = ax; a[3 * o + 1] = ay; a[3 * o + 2] = az; work += n;
        }
      }
      return work;
    }
    // Boxes that together hold every body: a rough shape to hand to another group.
    function shape(parts = 40) {
      const out = [], most = hi[0] / parts; let top = 1; queue[0] = 0;
      while (top) { const i = queue[--top]; if (!kids[i] || hi[i] - lo[i] <= most) out.push(x0[i], y0[i], z0[i], x1[i], y1[i], z1[i]); else for (let k = kids[i]; ; k++) { queue[top++] = k; if (hi[k] === hi[i]) break; } }
      return Float64Array.from(out);
    }
    // What a group of that shape needs to know about this one: [x, y, z, mass] each, fine nearby and coarse far away.
    function outline(boxes) {
      L = 0; let top = 1; queue[0] = 0;
      while (top) {
        const i = queue[--top], x = cx[i], y = cy[i], z = cz[i]; let best = Infinity;
        for (let b = 0; b < boxes.length; b += 6) { const dx = Math.max(boxes[b] - x, 0, x - boxes[b + 3]), dy = Math.max(boxes[b + 1] - y, 0, y - boxes[b + 4]), dz = Math.max(boxes[b + 2] - z, 0, z - boxes[b + 5]), d = dx * dx + dy * dy + dz * dz; if (d < best) best = d; }
        if (best > rad[i]) far(i); else if (!kids[i]) near(lo[i], hi[i]); else for (let k = kids[i]; ; k++) { queue[top++] = k; if (hi[k] === hi[i]) break; }
      }
      const out = new Float64Array(4 * L); for (let i = 0; i < L; i++) { out[4 * i] = lx[i]; out[4 * i + 1] = ly[i]; out[4 * i + 2] = lz[i]; out[4 * i + 3] = lm[i]; } return out;
    }
    return { load, pull, shape, outline };
  }

  // One group's share of the work. swap(list) sends list[i] to group i and resolves to what each group sent back.
  // Resolves the pull on this group's bodies from every body in every group.
  function share(m, e2, swap) {
    const n = m.length, own = tree(n), all = tree(n), a = new Float64Array(3 * n); let Q = new Float64Array(3 * n), W = new Float64Array(n);
    return async q => {
      own.load(q, m, n); const mine = own.shape(), shapes = await swap(null, mine), told = await swap(shapes.map(s => own.outline(s)));
      const extra = told.reduce((s, t) => s + t.length / 4, 0), total = n + extra; if (W.length < total) { Q = new Float64Array(3 * total * 1.2 | 0); W = new Float64Array(Q.length / 3 | 0); }
      Q.set(q); W.set(m); let k = n; for (const t of told) for (let i = 0; i < t.length; i += 4, k++) { Q[3 * k] = t[i]; Q[3 * k + 1] = t[i + 1]; Q[3 * k + 2] = t[i + 2]; W[k] = t[i + 3]; }
      all.load(Q, W, total); all.pull(a, n, e2); return a;
    };
  }
  // Leapfrog, as in sim.js. way = -1 runs backwards. put(step, q) sees every step.
  async function fly(q, v, pull, dt, steps, put) {
    let a = await pull(q);
    for (let s = 1; s <= steps; s++) {
      for (let i = 0; i < q.length; i++) { v[i] += 0.5 * dt * a[i]; q[i] += dt * v[i]; }
      a = await pull(q); for (let i = 0; i < q.length; i++) v[i] += 0.5 * dt * a[i]; put?.(s, q);
    }
  }
  return { tree, share, fly };
})();
