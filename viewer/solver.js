// Find moving masses whose gravity makes free pens draw a glyph. The browser twin of asterize/solve.py:
// springs hold the pens on the strokes while the masses learn the job, then loosen to nothing.
//
// Derivatives are carried through the flight by hand (every body's sensitivity to every mass's start),
// which is what makes this quick enough to watch.
globalThis.Solver = (() => {
  const EPS2 = 0.05 ** 2, PEN = 1e-3, GOOD = { rms: 0.004, worst: 0.02, drift: 0.01 };
  const STAGE = { MEET: 'meeting the masses', HOLD: 'springs holding', LOOSEN: 'springs loosening', FREE: 'free flight' };

  const random = seed => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };

  // paths: one [x0, y0, x1, y1, ...] per pen, evenly spaced in time.
  function thin(path, n) {
    const m = path.length / 2 - 1, out = new Float64Array(2 * (n + 1));
    for (let i = 0; i <= n; i++) { const s = i * m / n, a = Math.min(m - 1, s | 0), f = s - a; for (let d = 0; d < 2; d++) out[2 * i + d] = path[2 * a + d] * (1 - f) + path[2 * a + 2 + d] * f; }
    return out;
  }
  function slope(p, dt) {
    const n = p.length / 2 - 1, v = new Float64Array(p.length);
    for (let i = 0; i <= n; i++) { const a = Math.max(0, i - 1), b = Math.min(n, i + 1); for (let d = 0; d < 2; d++) v[2 * i + d] = (p[2 * b + d] - p[2 * a + d]) / ((b - a) * dt); }
    return v;
  }

  function guess(paths, rnd, offset, pace) {
    const P = paths.length, n = paths[0].length / 2 - 1, dt = 1 / n, rows = [], th = [], between = (a, b) => a + (b - a) * rnd();
    const V = paths.map(p => slope(p, dt)), A = V.map(v => slope(v, dt));
    const counts = V.map(v => { let turn = 0; for (let i = 1; i <= n; i++) { let d = Math.atan2(v[2 * i + 1], v[2 * i]) - Math.atan2(v[2 * i - 1], v[2 * i - 2]); d -= 2 * Math.PI * Math.round(d / (2 * Math.PI)); turn += Math.abs(d); } return Math.max(2, Math.ceil(turn / (Math.PI / 5))); });
    offset *= Math.min(1, Math.sqrt(12 / counts.reduce((a, b) => a + b, 0)));      // crowded letters need closer, lighter passes
    paths.forEach((p, k) => {
      const w = new Float64Array(n + 1); let mean = 0;
      for (let i = 0; i <= n; i++) mean += (w[i] = Math.hypot(A[k][2 * i], A[k][2 * i + 1]) ** 0.5) / (n + 1);
      for (let i = 0, s = 0; i <= n; i++) w[i] = s += w[i] + 0.3 * mean + 1e-6;
      const edge = j => { const goal = w[0] + (w[n] - w[0]) * j / counts[k]; let i = 0; while (i < n && w[i + 1] < goal) i++; return Math.min(1, (i + (goal - w[i]) / ((w[i + 1] ?? w[i] + 1) - w[i])) / n); };
      for (let j = 0; j < counts[k]; j++) {
        const e0 = j ? edge(j) : 0, e1 = j === counts[k] - 1 ? 1 : edge(j + 1), i0 = e0 * n | 0, i1 = Math.min(n, Math.max(e1 * n | 0, i0 + 2));
        const kx = V[k][2 * i1] - V[k][2 * i0], ky = V[k][2 * i1 + 1] - V[k][2 * i0 + 1], size = Math.hypot(kx, ky), bent = size > 0.3, any = between(0, 2 * Math.PI);
        const b = offset * between(0.8, 1.2) * (bent ? 1 : 2), tk = (e0 + e1) / 2, i = tk * n | 0, z = pace * between(0.93, 1.07);
        rows.push([p[2 * i] + b * (bent ? kx / size : Math.cos(any)), p[2 * i + 1] + b * (bent ? ky / size : Math.sin(any)), tk, 0.3 * V[k][2 * i], 0.3 * V[k][2 * i + 1], z, Math.log(Math.max(size, 0.3) * b * z / 2)]);
      }
    });
    while (rows.length < 6) { const a = between(0, 2 * Math.PI), b = between(0.35, 0.6), tk = between(0.1, 0.9), i = tk * n | 0; rows.push([paths[0][2 * i] + b * Math.cos(a), paths[0][2 * i + 1] + b * Math.sin(a), tk, 0, 0, pace * 0.7, 0]); }
    rows.sort((a, b) => a[2] - b[2]).forEach((r, j) => { if (!(j % 2)) r[5] *= -1; });
    paths.forEach((p, k) => th.push(p[0], p[1], 0, V[k][2], V[k][3], 0));
    return { th: Float64Array.from(th.concat(...rows)), K: rows.length, P };
  }

  // deep: how far back each pen and mass sits. The front view cannot see it, so a solution may be spread out in depth.
  function unpack(th, P, K, deep) {
    const N = P + K, q = new Float64Array(3 * N), v = new Float64Array(3 * N), m = new Float64Array(N);
    for (let p = 0; p < P; p++) { m[p] = PEN; for (let d = 0; d < 3; d++) { q[3 * p + d] = th[6 * p + d]; v[3 * p + d] = th[6 * p + 3 + d]; } }
    for (let k = 0; k < K; k++) {
      const h = 6 * P + 7 * k, b = P + k, t = th[h + 2]; m[b] = Math.exp(th[h + 6]);
      for (let d = 0; d < 3; d++) { v[3 * b + d] = th[h + 3 + d]; q[3 * b + d] = (d < 2 ? th[h + d] : 0) - th[h + 3 + d] * t; }
    }
    if (deep) for (let b = 0; b < N; b++) q[3 * b + 2] += deep[b];
    return { q, v, m };
  }

  // outside: bodies that pull but are not being solved for, such as a word's other letters: { mass, pos }, pos at every step.
  function problem(full, P, K, n, deep, outside) {
    const dt = 1 / n, N = P + K, H = 7 * K, W = 6 + H, D = 6 * P + H, every = n / 200, T = full.map(p => thin(p, n)), V = T.map(p => slope(p, dt));
    const tan = V.map(v => { const o = new Float64Array(v.length); for (let i = 0; i <= n; i++) { const s = Math.hypot(v[2 * i], v[2 * i + 1]) + 1e-9; o[2 * i] = v[2 * i] / s; o[2 * i + 1] = v[2 * i + 1] / s; } return o; });
    const a = new Float64Array(3 * N), hv = new Float64Array(2 * P), hx = new Float64Array(2 * P), en0 = new Float64Array(P);
    // Sensitivities: helpers to helper starts (width H), pens to their own start and helper starts (width W).
    const hq = new Float64Array(3 * K * H), hu = new Float64Array(3 * K * H), ha = new Float64Array(3 * K * H);
    const pq = new Float64Array(3 * P * W), pu = new Float64Array(3 * P * W), pa = new Float64Array(3 * P * W), sv = new Float64Array(2 * P * W), sx = new Float64Array(2 * P * W);
    const row = new Float64Array(W), before = new Float64Array(P * W), hr = new Float64Array(H), zero = new Float64Array(W);
    const HH = new Float64Array(D * D), g = new Float64Array(D), own = Array.from({ length: P }, () => new Float64Array(W * W)), ownG = Array.from({ length: P }, () => new Float64Array(W)), hh = new Float64Array(H * H), hg = new Float64Array(H);

    const tide = new Float64Array(9 * N);              // how the outside pull changes from place to place
    function gravity(q, m, c, deriv, step) {
      a.fill(0);
      if (outside) {
        const { pos, mass } = outside, M = mass.length; tide.fill(0);
        for (let i = 0; i < N; i++) for (let e = 0, o = 3 * M * step; e < M; e++, o += 3) {
          const d = [pos[o] - q[3 * i], pos[o + 1] - q[3 * i + 1], pos[o + 2] - q[3 * i + 2]], r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + EPS2, f = mass[e] / (r2 * Math.sqrt(r2));
          for (let x = 0; x < 3; x++) { a[3 * i + x] += d[x] * f; if (deriv) for (let y = 0; y < 3; y++) tide[9 * i + 3 * x + y] += 3 * f / r2 * d[x] * d[y] - (x === y ? f : 0); }
        }
      }
      for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) {
        const dx = q[3 * j] - q[3 * i], dy = q[3 * j + 1] - q[3 * i + 1], dz = q[3 * j + 2] - q[3 * i + 2], r2 = dx * dx + dy * dy + dz * dz + EPS2, f = 1 / (r2 * Math.sqrt(r2)) * (i >= P ? c : 1), fi = f * m[i], fj = f * m[j];
        a[3 * i] += dx * fj; a[3 * i + 1] += dy * fj; a[3 * i + 2] += dz * fj; a[3 * j] -= dx * fi; a[3 * j + 1] -= dy * fi; a[3 * j + 2] -= dz * fi;
      }
      if (!deriv) return;
      ha.fill(0); pa.fill(0);
      if (outside) for (let i = 0; i < N; i++) {
        const [w, A, Q, k] = i < P ? [W, pa, pq, i] : [H, ha, hq, i - P];
        for (let x = 0; x < 3; x++) for (let y = 0; y < 3; y++) { const t = tide[9 * i + 3 * x + y], to = (3 * k + x) * w, from = (3 * k + y) * w; for (let j = 0; j < w; j++) A[to + j] += t * Q[from + j]; }
      }
      if (c > 0) for (let i = 0; i < K; i++) for (let j = i + 1; j < K; j++) {
        const I = 3 * (P + i), J = 3 * (P + j), dx = q[J] - q[I], dy = q[J + 1] - q[I + 1], dz = q[J + 2] - q[I + 2], r2 = dx * dx + dy * dy + dz * dz + EPS2, f = c / (r2 * Math.sqrt(r2)), w = 3 / r2, mi = m[P + i], mj = m[P + j];
        const ix = 3 * i * H, iy = ix + H, iz = iy + H, jx = 3 * j * H, jy = jx + H, jz = jy + H;
        for (let k = 0; k < H; k++) {
          const ex = hq[jx + k] - hq[ix + k], ey = hq[jy + k] - hq[iy + k], ez = hq[jz + k] - hq[iz + k], s = w * (dx * ex + dy * ey + dz * ez), gx = f * (ex - s * dx), gy = f * (ey - s * dy), gz = f * (ez - s * dz);
          ha[ix + k] += mj * gx; ha[iy + k] += mj * gy; ha[iz + k] += mj * gz; ha[jx + k] -= mi * gx; ha[jy + k] -= mi * gy; ha[jz + k] -= mi * gz;
        }
        const li = 7 * i + 6, lj = 7 * j + 6, fi = f * mi, fj = f * mj;
        ha[ix + lj] += fj * dx; ha[iy + lj] += fj * dy; ha[iz + lj] += fj * dz; ha[jx + li] -= fi * dx; ha[jy + li] -= fi * dy; ha[jz + li] -= fi * dz;
      }
      for (let p = 0; p < P; p++) for (let j = 0; j < K; j++) {
        const J = 3 * (P + j), dx = q[J] - q[3 * p], dy = q[J + 1] - q[3 * p + 1], dz = q[J + 2] - q[3 * p + 2], r2 = dx * dx + dy * dy + dz * dz + EPS2, f = m[P + j] / (r2 * Math.sqrt(r2)), w = 3 / r2;
        const x = 3 * p * W, y = x + W, z = y + W, jx = 3 * j * H - 6, jy = jx + H, jz = jy + H;
        for (let k = 0; k < 6; k++) { const ex = -pq[x + k], ey = -pq[y + k], ez = -pq[z + k], s = w * (dx * ex + dy * ey + dz * ez); pa[x + k] += f * (ex - s * dx); pa[y + k] += f * (ey - s * dy); pa[z + k] += f * (ez - s * dz); }
        for (let k = 6; k < W; k++) { const ex = hq[jx + k] - pq[x + k], ey = hq[jy + k] - pq[y + k], ez = hq[jz + k] - pq[z + k], s = w * (dx * ex + dy * ey + dz * ez); pa[x + k] += f * (ex - s * dx); pa[y + k] += f * (ey - s * dy); pa[z + k] += f * (ez - s * dz); }
        const l = 6 + 7 * j + 6; pa[x + l] += f * dx; pa[y + l] += f * dy; pa[z + l] += f * dz;
      }
    }
    const add = (to, from, s) => { for (let i = 0; i < to.length; i++) to[i] += s * from[i]; };
    const outer = (M, G, w, r, value) => { for (let i = 0; i < w; i++) { const x = r[i]; if (x === 0) continue; G[i] += x * value; const o = i * w; for (let j = i; j < w; j++) M[o + j] += x * r[j]; } };

    // Cost, and with deriv the Gauss-Newton matrix and gradient. film collects positions for drawing.
    function fly(th, ref, c, k, fit, deriv, film) {
      const { q, v, m } = unpack(th, P, K, deep), damp = 2 * Math.sqrt(k); let cost = 0;
      hv.fill(0); hx.fill(0);
      if (deriv) {
        for (const x of [hq, hu, pq, pu, sv, sx, HH, g, hh, hg, before]) x.fill(0);
        for (const x of own) x.fill(0); for (const x of ownG) x.fill(0);
        for (let j = 0; j < K; j++) { const h = 6 * P + 7 * j, t = th[h + 2]; for (let d = 0; d < 3; d++) { const o = (3 * j + d) * H + 7 * j; if (d < 2) hq[o + d] = 1; hq[o + 2] = -th[h + 3 + d]; hq[o + 3 + d] = -t; hu[o + 3 + d] = 1; } }
        for (let p = 0; p < P; p++) for (let d = 0; d < 3; d++) { pq[(3 * p + d) * W + d] = 1; pu[(3 * p + d) * W + 3 + d] = 1; }
      }
      const penRow = (p, value) => { cost += value * value; if (deriv) outer(own[p], ownG[p], W, row, value); };
      film?.(0, q); gravity(q, m, c, deriv, 0);
      for (let i = 0; i < n; i++) {
        if (k > 0) for (let p = 0; p < P; p++) for (let d = 0; d < 2; d++) {
          const f = -k * (q[3 * p + d] - T[p][2 * i + d]) - damp * (v[3 * p + d] - V[p][2 * i + d]), o = (3 * p + d) * W, s = (2 * p + d) * W;
          if (deriv) for (let w = 0; w < W; w++) { const df = dt * (-k * pq[o + w] - damp * pu[o + w]); pu[o + w] += df; sv[s + w] += df; }
          v[3 * p + d] += dt * f; hv[2 * p + d] += dt * f;
        }
        add(v, a, dt / 2); add(q, v, dt);
        if (deriv) { add(hu, ha, dt / 2); add(hq, hu, dt); add(pu, pa, dt / 2); add(pq, pu, dt); if (k > 0) add(sx, sv, dt); }
        add(hx, hv, dt); gravity(q, m, c, deriv, i + 1); add(v, a, dt / 2);
        if (deriv) { add(hu, ha, dt / 2); add(pu, pa, dt / 2); }
        film?.(i + 1, q);
        for (let p = 0; p < P; p++) {
          const o = 2 * (i + 1), tx = tan[p][o], ty = tan[p][o + 1], ex = q[3 * p] - T[p][o], ey = q[3 * p + 1] - T[p][o + 1], en = ey * tx - ex * ty, X = 3 * p * W, Y = X + W, line = i % every === 0;
          if (line) { for (let w = 0; deriv && w < W; w++) row[w] = fit * (pq[Y + w] * tx - pq[X + w] * ty); penRow(p, fit * en); for (let w = 0; deriv && w < W; w++) row[w] = 0.4 * (pq[X + w] * tx + pq[Y + w] * ty); penRow(p, 0.4 * (ex * tx + ey * ty)); }
          if (i > 0 && (i - 1) % every === 0) {                                   // heading error: what the eye reads as facets
            const s = 0.02 * fit * n / (Math.hypot(V[p][o - 2], V[p][o - 1]) + 0.3), u = p * W;
            for (let w = 0; deriv && w < W; w++) row[w] = s * (pq[Y + w] * tx - pq[X + w] * ty - before[u + w]);
            penRow(p, s * (en - en0[p]));
          }
          en0[p] = en; if (deriv && line) for (let w = 0; w < W; w++) before[p * W + w] = pq[Y + w] * tx - pq[X + w] * ty;
          if (k > 0 && (i + 1) % every === 0) for (let d = 0; d < 2; d++) { if (deriv) row.set(sx.subarray((2 * p + d) * W, (2 * p + d + 1) * W)); penRow(p, hx[2 * p + d]); }
          if (i % (n / 60) === 0) { for (let w = 0; deriv && w < W; w++) row[w] = 0.01 * pq[Y + W + w]; penRow(p, 0.01 * (q[3 * p + 2] - (deep ? deep[p] : 0))); }
          if (i === n - 1) for (let d = 0; d < 2; d++) { const s = 2 * fit; for (let w = 0; deriv && w < W; w++) row[w] = s * pq[(3 * p + d) * W + w]; penRow(p, s * (d ? ey : ex)); }
        }
        if (i % every === 0) {                                                       // keep masses off each other and off the pens
          let sum = 1e-16; hr.fill(0);
          for (let x = 0; x < K; x++) for (let y = x + 1; y < K; y++) {
            const X = 3 * (P + x), Y = 3 * (P + y), dx = q[X] - q[Y], dy = q[X + 1] - q[Y + 1], dz = q[X + 2] - q[Y + 2], u = 1 - (dx * dx + dy * dy + dz * dz) / 0.0256; if (u <= 0) continue;
            sum += u * u; if (deriv) { const s = -2 * u / 0.0256, A = 3 * x * H, B = 3 * y * H; for (let w = 0; w < H; w++) hr[w] += s * (dx * (hq[A + w] - hq[B + w]) + dy * (hq[A + H + w] - hq[B + H + w]) + dz * (hq[A + 2 * H + w] - hq[B + 2 * H + w])); }
          }
          if (sum > 1e-12) { const r = Math.sqrt(sum); cost += 0.01 * sum; if (deriv) { for (let w = 0; w < H; w++) hr[w] *= 0.1 / r; outer(hh, hg, H, hr, 0.1 * r); } }
          for (let p = 0; p < P; p++) for (let y = 0; y < K; y++) {
            const Y = 3 * (P + y), dx = q[Y] - q[3 * p], dy = q[Y + 1] - q[3 * p + 1], dz = q[Y + 2] - q[3 * p + 2], u = 1 - (dx * dx + dy * dy + dz * dz) / 0.0049; if (u <= 0) continue;
            if (deriv) { const s = -0.2 * u / 0.0049 / (u + 1e-8) * u, A = 3 * p * W, B = 3 * y * H - 6; for (let w = 0; w < W; w++) { const e = w < 6 ? zero : hq; row[w] = s * (dx * ((w < 6 ? 0 : e[B + w]) - pq[A + w]) + dy * ((w < 6 ? 0 : e[B + H + w]) - pq[A + W + w]) + dz * ((w < 6 ? 0 : e[B + 2 * H + w]) - pq[A + 2 * W + w])); } }
            penRow(p, 0.1 * u);
          }
        }
      }
      for (let i = 0; i < D; i++) { const r = 1e-3 * (th[i] - ref[i]); cost += r * r; if (deriv) { HH[i * D + i] += 1e-6; g[i] += 1e-3 * r; } }
      for (let j = 0; j < K; j++) { const i = 6 * P + 7 * j + 6, hi = th[i] - Math.log(20), lo = Math.log(0.15) - th[i], r = 0.1 * Math.max(hi, lo, 0); cost += r * r; if (deriv && r) { HH[i * D + i] += 0.01; g[i] += (hi > 0 ? 0.1 : -0.1) * r; } }
      if (deriv) {
        const at = (p, w) => w < 6 ? 6 * p + w : 6 * P + w - 6;
        for (let p = 0; p < P; p++) for (let i = 0; i < W; i++) { const I = at(p, i); g[I] += ownG[p][i]; for (let j = i; j < W; j++) HH[I * D + at(p, j)] += own[p][i * W + j]; }
        for (let i = 0; i < H; i++) { g[6 * P + i] += hg[i]; for (let j = i; j < H; j++) HH[(6 * P + i) * D + 6 * P + j] += hh[i * H + j]; }
      }
      return cost;
    }

    const L = new Float64Array(D * D);
    function step(th, lam) {                                                       // Cholesky; HH is upper triangular storage
      for (let j = 0; j < D; j++) for (let i = j; i < D; i++) {
        let s = HH[j * D + i] + (i === j ? lam * (HH[j * D + j] + 1e-9) : 0); const ri = i * D, rj = j * D;
        for (let k = 0; k < j; k++) s -= L[ri + k] * L[rj + k];
        if (i === j) { if (!(s > 0)) return null; L[ri + j] = Math.sqrt(s); } else L[ri + j] = s / L[rj + j];
      }
      const x = new Float64Array(D);
      for (let i = 0; i < D; i++) { let s = -g[i]; for (let k = 0; k < i; k++) s -= L[i * D + k] * x[k]; x[i] = s / L[i * D + i]; }
      for (let i = D - 1; i >= 0; i--) { let s = x[i]; for (let k = i + 1; k < D; k++) s -= L[k * D + i] * x[k]; x[i] = s / L[i * D + i]; }
      for (let i = 0; i < D; i++) x[i] += th[i];
      return x;
    }
    return { fly, step, HH, g, D };
  }

  // Levenberg-Marquardt. Yields after every improvement so a page can show it.
  function* improve(prob, th, ref, c, k, fit, iters, tol, late, view) {
    let cost = prob.fly(th, ref, c, k, fit, false), lam = 1e-3;
    for (let it = 0; it < iters && !late(); it++) {
      prob.fly(th, ref, c, k, fit, true);
      let next = null, nc = 0, found = false;
      for (let tries = 0; tries < 7; tries++) { next = prob.step(th, lam); nc = next ? prob.fly(next, ref, c, k, fit, false) : NaN; if (nc < cost) { found = true; break; } lam *= 5; }
      if (!found) break;
      const gain = (cost - nc) / cost; th = next; cost = nc; lam = Math.max(lam / 5, 1e-9);
      yield view(th, c, k);
      if (gain < tol) break;
    }
    return { th, cost };
  }

  function drift(q, v, m, n, times, put) {                                          // plain flight, away from the solver
    const N = m.length, a = new Float64Array(3 * N), dt = 1 / (n * times);
    const pull = () => { a.fill(0); for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) { const dx = q[3 * j] - q[3 * i], dy = q[3 * j + 1] - q[3 * i + 1], dz = q[3 * j + 2] - q[3 * i + 2], r2 = dx * dx + dy * dy + dz * dz + EPS2, f = 1 / (r2 * Math.sqrt(r2)); a[3 * i] += dx * f * m[j]; a[3 * i + 1] += dy * f * m[j]; a[3 * i + 2] += dz * f * m[j]; a[3 * j] -= dx * f * m[i]; a[3 * j + 1] -= dy * f * m[i]; a[3 * j + 2] -= dz * f * m[i]; } };
    pull(); put(0, q);
    for (let i = 1; i <= n * times; i++) { for (let d = 0; d < 3 * N; d++) { v[d] += dt / 2 * a[d]; q[d] += dt * v[d]; } pull(); for (let d = 0; d < 3 * N; d++) v[d] += dt / 2 * a[d]; if (i % times === 0) put(i / times, q); }
  }
  function judge(th, paths, P, K, deep) {
    const n = 600, T = paths.map(p => thin(p, n)), start = unpack(th, P, K, deep), a = new Float64Array(3 * P * (n + 1)); let sum = 0, worst = 0, slip = 0;
    drift(start.q.slice(), start.v.slice(), start.m, n, 1, (i, q) => a.set(q.subarray(0, 3 * P), 3 * P * i));
    drift(start.q.slice(), start.v.slice(), start.m, n, 8, (i, q) => {
      for (let p = 0; p < P; p++) {
        const A = Math.max(0, i - 1), B = Math.min(n, i + 1), tx = T[p][2 * B] - T[p][2 * A], ty = T[p][2 * B + 1] - T[p][2 * A + 1], s = Math.hypot(tx, ty) + 1e-9, ex = q[3 * p] - T[p][2 * i], ey = q[3 * p + 1] - T[p][2 * i + 1];
        const off = i === 0 || i === n ? Math.hypot(ex, ey) : Math.abs(ex * ty - ey * tx) / s;
        sum += off * off; worst = Math.max(worst, off); slip = Math.max(slip, Math.hypot(q[3 * p] - a[3 * (P * i + p)], q[3 * p + 1] - a[3 * (P * i + p) + 1]));
      }
    });
    const rms = Math.sqrt(sum / (P * (n + 1)));
    return { ...start, th, pens: P, rms, worst, drift: slip, ok: rms < GOOD.rms && worst < GOOD.worst && slip < GOOD.drift };
  }

  // What to show: not the pens on their springs, but what these masses would draw right now on gravity alone.
  const FR = 60, look = (prob, n, stage, P, N, tries) => (th, c, k) => { const path = new Float32Array(3 * N * (FR + 1)); let f = 0; prob.fly(th, th, 1, 0, 1, false, (i, q) => { if (i * FR >= f * n) path.set(q, 3 * N * f++); }); return { stage, spring: k, coupling: c, tries, frames: FR, pens: P, path }; };

  // Solve these paths as they are, from fresh guesses until one holds or time runs out.
  function* attempt(paths, { end, seed, now }) {
    const P = paths.length; let best = null, tries = 0;
    while (!best || (!best.ok && now() < end)) {
      const rnd = random(1000 * seed + tries), g = guess(paths.map(p => thin(p, 600)), rnd, [0.18, 0.15, 0.2, 0.12][tries % 4], [6, 8, 5, 11, 7][tries % 5]), K = g.K, N = P + K;
      tries++;
      const rough = problem(paths, P, K, 400), fine = problem(paths, P, K, 600); let limit = end;
      const late = () => now() > limit, show = (prob, n, stage) => look(prob, n, stage, P, N, tries);
      const th = g.th, first = g.th, meet = show(rough, 400, STAGE.MEET); yield meet(th, 0, 0);
      let r = yield* improve(rough, th, first, 0, 400, 1, 12, 1e-3, late, show(rough, 400, STAGE.HOLD)), c = 0, dc = 0.15, stuck = 0;
      while (c < 1 && stuck < 6 && !late()) {
        const nc = Math.min(1, c + dc), next = yield* improve(rough, r.th, first, nc, 400, 1, 5, 1e-3, late, show(rough, 400, STAGE.HOLD));
        if (next.cost < Math.max(4 * r.cost, 0.05)) { r = next; c = nc; dc *= 1.6; stuck = 0; } else { dc /= 2.5; stuck++; }
      }
      if (c < 1) { best ??= { ...judge(r.th, paths, P, K) }; continue; }
      for (const k of [100, 30, 10, 3]) r = yield* improve(rough, r.th, r.th, 1, k, 1, 10, 1e-2, late, show(rough, 400, STAGE.LOOSEN));
      r = yield* improve(fine, r.th, r.th, 1, 0, 1, 25, 1e-2, late, show(fine, 600, STAGE.FREE));
      limit = Math.max(end, now() + 10);
      r = yield* improve(fine, r.th, r.th, 1, 0, 5, 40, 3e-3, late, show(fine, 600, STAGE.FREE));
      const s = judge(r.th, paths, P, K); if (!best || s.rms < best.rms) best = s;
    }
    return { ...best, tries };
  }

  // ---- shapes too hard to solve in one go ----
  // How hard a stroke pulls on its pen: the typical acceleration it asks for.
  const strain = p => { const n = p.length / 2 - 1, h = n / 40, A = slope(slope(thin(p, 40), 1 / 40), 1 / 40); let s = 0; for (let i = 4; i < A.length - 4; i++) s += A[i] ** 2; return Math.sqrt(s / 37); };
  // Two pens covering half a stroke each move half as fast and need a quarter of the pull.
  function halve(paths) {
    const e = paths.map(strain), i = e.indexOf(Math.max(...e)), p = paths[i], n = p.length / 2 - 1, m = 2 * (n >> 1);
    return [...paths.slice(0, i), thin(p.slice(0, m + 2), n), thin(p.slice(m), n), ...paths.slice(i + 1)];
  }
  // Solve a crowded shape a few pens at a time, line the parts up one behind the other, where they barely feel each
  // other, then adjust everything together until it holds in one gravity.
  function* stack(paths, { end, seed, now, few = 4, gap = 8 }) {
    const order = paths.map(p => [strain(p), p]).sort((a, b) => b[0] - a[0]).map(x => x[1]), count = Math.ceil(order.length / few), parts = Array.from({ length: count }, (_, i) => order.slice(Math.round(i * order.length / count), Math.round((i + 1) * order.length / count)));
    const got = []; for (const part of parts) { const s = yield* attempt(part, { end: Math.min(end, now() + 25), seed: seed + 17 * got.length, now }); if (!s.ok) return { ...s, rms: 9 }; got.push(s); }
    const P = order.length, K = got.reduce((s, g) => s + g.m.length - g.pens, 0), pens = [], heavy = [], back = [[], []];
    got.forEach((g, i) => { const z = gap * (i - (count - 1) / 2); pens.push(...g.th.subarray(0, 6 * g.pens)); heavy.push(...g.th.subarray(6 * g.pens)); back[0].push(...Array(g.pens).fill(z)); back[1].push(...Array(g.m.length - g.pens).fill(z)); });
    const th = Float64Array.from(pens.concat(heavy)), deep = back.flat(), all = problem(order, P, K, 600, deep), show = look(all, 600, STAGE.FREE, P, P + K, 1), limit = Math.max(end, now() + 15), late = () => now() > limit;
    let r = { th }; r = yield* improve(all, r.th, r.th, 1, 0, 1, 12, 1e-2, late, show); r = yield* improve(all, r.th, r.th, 1, 0, 5, 25, 3e-3, late, show);
    return { ...judge(r.th, order, P, K, deep), paths: order };
  }

  // Generator. Yields { stage, spring, tries, frames, pens, path } where path holds every body at `frames` + 1 moments.
  // Returns the solution, with the `paths` its pens follow: hard shapes come back with more pens than they went in with.
  function* solve(paths, { budget = 240, seed = 0, now = () => performance.now() / 1000 } = {}) {
    const t0 = now(), end = t0 + budget; let best = null, tries = 0;
    const keep = (s, p) => { tries += s.tries ?? 1; if (!best || s.ok > best.ok || (s.ok === best.ok && s.rms < best.rms)) best = { paths: p, ...s }; return best.ok; }, done = () => ({ ...best, tries, seconds: now() - t0 });
    let p = paths; if (paths.length <= 6) for (const part of [0.2, 0.15, 0.15]) { if (keep(yield* attempt(p, { end: now() + part * budget, seed, now }), p)) return done(); p = halve(p); }
    p = paths; while (Math.max(...p.map(strain)) > 12 && p.length < 2 * paths.length) p = halve(p);
    for (let i = 1; !best || now() < end; i++) if (keep(yield* stack(p, { end, seed: seed + 100 * i, now }), p)) break;
    return done();
  }
  return { solve, problem, guess, judge, halve, stack, strain, thin, unpack, STAGE };
})();
