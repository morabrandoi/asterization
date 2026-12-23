// Turn a font's glyph into pen strokes. The browser twin of asterize/strokes.py.
// Thin the filled shape to a centre line, read it as a graph, join what runs straight on, cut at sharp corners.
// Pixel points are [y, x]; results are in x-heights with the baseline at y = 0 and y up.
globalThis.Strokes = (() => {
  const PX = 220, CORNER = 62, STUB = 0.04, MOST = 12, SOFTEN = [0, 0.035, 0.055, 0.08];   // more than MOST strokes is texture, such as chalk: soften and retrace
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]), mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const lengths = p => { const s = [0]; for (let i = 1; i < p.length; i++) s.push(s[i - 1] + dist(p[i], p[i - 1])); return s; };
  const length = p => lengths(p).at(-1), search = (s, x) => { let i = 0; while (i < s.length && s[i] < x) i++; return i; };

  function thin(src, w, h) {                                       // Zhang-Suen
    const m = Uint8Array.from(src), kill = []; let changed = true;
    while (changed) {
      changed = false;
      for (const odd of [0, 1]) {
        kill.length = 0;
        for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
          const i = y * w + x; if (!m[i]) continue;
          const a = m[i - w], b = m[i - w + 1], c = m[i + 1], d = m[i + w + 1], e = m[i + w], f = m[i + w - 1], g = m[i - 1], k = m[i - w - 1], n = a + b + c + d + e + f + g + k;
          if (n < 2 || n > 6) continue;
          if ((!a && b) + (!b && c) + (!c && d) + (!d && e) + (!e && f) + (!f && g) + (!g && k) + (!k && a) !== 1) continue;
          if (odd ? (a && c && g) || (a && e && g) : (a && c && e) || (c && e && g)) continue;
          kill.push(i);
        }
        for (const i of kill) m[i] = 0; if (kill.length) changed = true;
      }
    }
    return m;
  }
  function depthMap(m, w, h) {                                      // exact distance to the nearest empty pixel
    const F = Float64Array.from(m, v => v ? 1e12 : 0), run = (n, at, step) => {
      const f = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1); let k = 0;
      for (let i = 0; i < n; i++) f[i] = F[at + i * step];
      z[0] = -Infinity; z[1] = Infinity;
      for (let q = 1; q < n; q++) { let s; while ((s = (f[q] + q * q - f[v[k]] - v[k] * v[k]) / (2 * q - 2 * v[k])) <= z[k]) k--; v[++k] = q; z[k] = s; z[k + 1] = Infinity; }
      for (let q = 0, j = 0; q < n; q++) { while (z[j + 1] < q) j++; F[at + q * step] = (q - v[j]) ** 2 + f[v[j]]; }
    };
    for (let x = 0; x < w; x++) run(h, x, w); for (let y = 0; y < h; y++) run(w, y * w, 1);
    return F.map(Math.sqrt);
  }

  function graph(sk, w, h) {
    const N = new Map(), node = new Map(), nodes = [], edges = [], seen = new Set(), pt = i => [i / w | 0, i % w];
    for (let i = 0; i < sk.length; i++) if (sk[i]) {
      const n = [i - w, i + w, i - 1, i + 1].filter(j => sk[j]);
      for (const [dy, dx] of [[-w, -1], [-w, 1], [w, -1], [w, 1]]) if (sk[i + dy + dx] && !sk[i + dy] && !sk[i + dx]) n.push(i + dy + dx);
      N.set(i, n);
    }
    for (const [p, n] of N) {
      if (n.length === 2 || node.has(p)) continue;
      const clump = [], todo = [p]; node.set(p, nodes.length);
      while (todo.length) { const c = todo.pop(); clump.push(c); for (const q of N.get(c)) if (N.get(q).length > 2 && N.get(c).length > 2 && !node.has(q)) { node.set(q, nodes.length); todo.push(q); } }
      nodes.push(clump);
    }
    nodes.forEach((clump, i) => { for (const p of clump) for (const q of N.get(p)) {
      if (node.get(q) === i || seen.has(p + ',' + q)) continue;
      const path = [p, q]; while (!node.has(path.at(-1))) path.push(N.get(path.at(-1)).find(r => r !== path.at(-2)));
      seen.add(p + ',' + q); seen.add(path.at(-1) + ',' + path.at(-2)); edges.push({ a: i, b: node.get(path.at(-1)), p: path });
    } });
    const used = new Set([...node.keys(), ...edges.flatMap(e => e.p)]);
    for (const p of N.keys()) {                                     // closed loops such as "o": open them at the top
      if (used.has(p)) continue;
      let loop = [p], prev = null;
      for (;;) { const nx = N.get(loop.at(-1)).filter(r => r !== prev); prev = loop.at(-1); if (!nx.length || nx[0] === p) break; loop.push(nx[0]); }
      let k = 0; loop.forEach((v, j) => { if ((v / w | 0) < (loop[k] / w | 0)) k = j; });
      loop = loop.slice(k).concat(loop.slice(0, k)); loop.forEach(v => used.add(v));
      nodes.push([loop[0]]); edges.push({ a: nodes.length - 1, b: nodes.length - 1, p: [...loop, loop[0]] });
    }
    return { nodes: nodes.map(c => { const q = c.map(pt); return [q.reduce((s, v) => s + v[0], 0) / q.length, q.reduce((s, v) => s + v[1], 0) / q.length]; }), edges: edges.map(e => ({ ...e, p: e.p.map(pt) })) };
  }

  // Drop spurs, fuse junctions a stroke-width apart. A corner makes a spur that tapers to nothing; in a heavy font a real
  // stem can be just as short for its width, but it is still thick at its tip, so it stays.
  function simplify({ nodes, edges }, r, depth, w) {
    const thick = q => depth[Math.round(q[0]) * w + Math.round(q[1])], real = (p, tip, root) => thick(tip) > 0.3 * r && length(p) + thick(tip) - thick(root) > STUB * PX;
    const up = nodes.map((_, i) => i), find = i => { while (up[i] !== i) i = up[i]; return i; };
    for (let changed = true; changed;) {
      changed = false; const deg = new Array(nodes.length).fill(0);
      for (const e of edges) { deg[find(e.a)]++; deg[find(e.b)]++; }
      for (const e of edges) {
        const a = find(e.a), b = find(e.b), L = length(e.p); if (a === b) continue;
        const spur = (deg[a] === 1) !== (deg[b] === 1) && L < 1.6 * r && !(deg[a] === 1 ? real(e.p, e.p[0], e.p.at(-1)) : real(e.p, e.p.at(-1), e.p[0])), twin = deg[a] > 2 && deg[b] > 2 && L < 2.2 * r;
        if (!spur && !twin) continue;
        if (!spur) { nodes[a] = mid(nodes[a], nodes[b]); up[b] = a; }
        edges.splice(edges.indexOf(e), 1); changed = true; break;
      }
    }
    return edges.map(e => { const a = find(e.a), b = find(e.b); return { a, b, p: e.p.length > 2 ? [nodes[a], ...e.p.slice(1, -1), nodes[b]] : e.p }; });
  }

  function serifs(edges, depth, w) {                                // two short flags at a stem's end become one stroke across
    const ends = new Map(), drop = new Set(), extra = [];
    for (const e of edges) for (const n of [e.a, e.b]) ends.set(n, [...(ends.get(n) ?? []), e]);
    for (const [n, es] of ends) {
      if (es.length !== 3) continue;
      const flags = es.filter(e => { const p = e.a === n ? e.p[0] : e.p.at(-1); return e.a !== e.b && ends.get(e.a === n ? e.b : e.a).length === 1 && length(e.p) < 4 * depth[Math.round(p[0]) * w + Math.round(p[1])]; });
      if (flags.length !== 2) continue;
      const tips = flags.map(e => e.a === n ? e.p.at(-1) : e.p[0]); flags.forEach(e => drop.add(e));
      extra.push({ a: flags[0].a === n ? flags[0].b : flags[0].a, b: flags[1].a === n ? flags[1].b : flags[1].a, p: Array.from({ length: 12 }, (_, i) => [0, 1].map(d => tips[0][d] + (tips[1][d] - tips[0][d]) * i / 11)) });
    }
    return edges.filter(e => !drop.has(e)).concat(extra);
  }

  function leaving(p, r) {
    const s = lengths(p), i = Math.min(search(s, 0.8 * r), p.length - 2), j = Math.min(search(s, 2.6 * r), p.length - 1), q = p[Math.max(j, i + 1)], L = dist(q, p[i]) + 1e-9;
    return [(q[0] - p[i][0]) / L, (q[1] - p[i][1]) / L];
  }
  function join(edges, r) {
    const ends = new Map(), link = new Map(), key = (k, e) => 2 * k + e, put = (n, v) => ends.set(n, [...(ends.get(n) ?? []), v]);
    edges.forEach((e, k) => { put(e.a, { k: key(k, 0), d: leaving(e.p, r) }); put(e.b, { k: key(k, 1), d: leaving([...e.p].reverse(), r) }); });
    for (const list of ends.values()) {
      const pairs = list.flatMap((u, i) => list.slice(i + 1).map(v => [u.d[0] * v.d[0] + u.d[1] * v.d[1], u.k, v.k])).sort((a, b) => a[0] - b[0]);
      for (const [c, u, v] of pairs) if (c < (list.length === 2 ? 0 : -0.72) && !link.has(u) && !link.has(v)) { link.set(u, v); link.set(v, u); }
    }
    const strokes = [], done = new Set(), all = edges.map((_, k) => key(k, 0));
    for (const s of [...edges.flatMap((_, k) => [key(k, 0), key(k, 1)]).filter(k => !link.has(k)), ...all]) {
      let at = s; if (done.has(at >> 1)) continue; const path = [];
      while (!done.has(at >> 1)) {
        const k = at >> 1, e = at & 1; done.add(k); const p = e ? [...edges[k].p].reverse() : edges[k].p;
        path.push(...(path.length ? p.slice(1) : p)); const nx = link.get(key(k, 1 - e)); if (nx === undefined) break; at = nx;
      }
      strokes.push(path);
    }
    return strokes;
  }

  function resample(p, n) {
    const s = lengths(p), L = s.at(-1), out = []; let j = 0;
    for (let i = 0; i < n; i++) { const x = L * i / (n - 1); while (j < s.length - 2 && s[j + 1] < x) j++; const f = Math.min(1, (x - s[j]) / (s[j + 1] - s[j] || 1)); out.push([p[j][0] + f * (p[j + 1][0] - p[j][0]), p[j][1] + f * (p[j + 1][1] - p[j][1])]); }
    return out;
  }
  const kernel = sg => { const R = Math.max(1, Math.ceil(4 * sg)), k = Array.from({ length: 2 * R + 1 }, (_, i) => Math.exp(-0.5 * ((i - R) / sg) ** 2)), t = k.reduce((a, b) => a + b); return { R, k: k.map(v => v / t) }; };
  function blur(q, sg) {                                            // Gaussian; the ends stay put because the path is reflected through them
    const { R, k } = kernel(sg), n = q.length, at = i => { if (i < 0) { const m = q[Math.min(n - 1, -i)]; return [2 * q[0][0] - m[0], 2 * q[0][1] - m[1]]; } if (i >= n) { const m = q[Math.max(0, 2 * n - 2 - i)]; return [2 * q[n - 1][0] - m[0], 2 * q[n - 1][1] - m[1]]; } return q[i]; };
    return q.map((_, i) => { let y = 0, x = 0; for (let j = -R; j <= R; j++) { const p = at(i + j); y += k[j + R] * p[0]; x += k[j + R] * p[1]; } return [y, x]; });
  }
  const smooth = (p, sg) => blur(resample(p, Math.max(8, length(p) | 0)), sg);

  function cut(p, r) {
    const q = smooth(p, 0.25 * r), w = Math.max(1.3 * r | 0, 3), n = q.length, turn = new Float64Array(n), cuts = []; if (n < 4 * w) return [p];
    for (let i = w; i < n - w; i++) { const a = [q[i][0] - q[i - w][0], q[i][1] - q[i - w][1]], b = [q[i + w][0] - q[i][0], q[i + w][1] - q[i][1]]; turn[i] = Math.acos(Math.max(-1, Math.min(1, (a[0] * b[0] + a[1] * b[1]) / (Math.hypot(...a) * Math.hypot(...b) + 1e-9)))) * 180 / Math.PI; }
    for (;;) { let i = 0; turn.forEach((v, j) => { if (v > turn[i]) i = j; }); if (turn[i] <= CORNER) break; cuts.push(i); turn.fill(0, Math.max(0, i - 3 * w), i + 3 * w); }
    const out = []; let last = 0; for (const c of [...cuts.sort((a, b) => a - b), n - 1]) { if (c - last > w) out.push(q.slice(last, c + 1)); last = c; }
    return out;
  }
  function tip(q, r) {                                              // thinning eats a stroke's tip: trim the bent part, extend straight
    const s = lengths(q), i = search(s, 1.5 * r), j = search(s, 3.2 * r), L = dist(q[i], q[j]) + 1e-9;
    return [[q[i][0] + 1.9 * r * (q[i][0] - q[j][0]) / L, q[i][1] + 1.9 * r * (q[i][1] - q[j][1]) / L], ...q.slice(i)];
  }

  function soften(data, w, h, sg) {
    const { R, k } = kernel(sg), pass = (src, n, m, step, next) => { const out = new Float32Array(w * h); for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) { let v = 0; for (let o = Math.max(-R, -i); o <= R && i + o < n; o++) v += k[o + R] * src[j * next + (i + o) * step]; out[j * next + i * step] = v; } return out; };
    const m = pass(pass(data, w, h, 1, w), h, w, w, 1), out = new Uint8Array(w * h); for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) out[y * w + x] = m[y * w + x] > 0.5 ? 1 : 0; return out;
  }
  function centre(data, w, h) {                                     // filled shape to centre lines in pixels
    const sk = thin(data, w, h), depth = depthMap(data, w, h), on = []; sk.forEach((v, i) => { if (v) on.push(depth[i]); });
    if (!on.length) return null;
    const r = on.sort((a, b) => a - b)[on.length >> 1], edges = serifs(simplify(graph(sk, w, h), r, depth, w), depth, w);
    let raw = join(edges, r).flatMap(p => cut(p, r));
    const lab = new Int32Array(w * h); let blobs = 0;                // dots vanish when thinned: give each small blob its own short stroke
    for (let s = 0; s < lab.length; s++) if (data[s] && !lab[s]) {
      const todo = [s], id = ++blobs; lab[s] = id; let n = 0, sy = 0, sx = 0;
      while (todo.length) { const i = todo.pop(); n++; sy += i / w | 0; sx += i % w; for (const j of [i - w, i + w, i - 1, i + 1]) if (data[j] && !lab[j]) { lab[j] = id; todo.push(j); } }
      if (n >= (3.2 * r) ** 2) continue;
      raw = raw.filter(p => { const c = p[p.length >> 1]; return lab[Math.round(c[0]) * w + Math.round(c[1])] !== id; });
      raw.push(Array.from({ length: 8 }, (_, i) => [sy / n, sx / n + 0.45 * r * (i / 3.5 - 1)]));
    }
    return { raw, r };
  }

  // mask: { w, h, data (0/1) } with a 3-pixel empty border; left and top place it relative to the glyph origin.
  function trace({ w, h, data }, left, top) {
    let raw = [], r = 1; for (const s of SOFTEN) { const c = centre(s ? soften(data, w, h, s * PX) : data, w, h); if (!c) break; ({ raw, r } = c); if (raw.length <= MOST) break; }
    const ends = raw.flatMap(p => [p[0], p.at(-1)]);
    return raw.map(p => {
      let q = length(p) > 4 * r ? smooth(p, 0.45 * r) : p;
      if (length(q) > 6 * r && dist(q[0], q.at(-1)) > 2 * r) {
        const free = [q[0], q.at(-1)].map(e => ends.filter(o => dist(o, e) < 1.5 * r).length === 1);
        if (free[0]) q = tip(q, r); if (free[1]) q = tip([...q].reverse(), r).reverse();
      }
      const xy = q.map(([y, x]) => [(x + left) / PX, (top - y) / PX]);
      return 0.35 * (xy.at(-1)[0] - xy[0][0]) - (xy.at(-1)[1] - xy[0][1]) < 0 ? xy.reverse() : xy;
    }).sort((a, b) => length(b) - length(a));
  }

  // Pen positions over one writing-time as [x0, y0, x1, y1, ...], slowing in bends the way handwriting does.
  function timed(p, n = 1200) {
    const out = new Float64Array(2 * (n + 1)), L = length(p), put = q => { q.forEach(([x, y], i) => { out[2 * i] = x; out[2 * i + 1] = y; }); return out; };
    if (p.length < 12 || L < 0.25) return put(resample([p[0], p.at(-1)], n + 1));
    const M = 1500, q = blur(resample(p, M), 0.035 / L * M), g = (a, i) => { const u = a[Math.max(0, i - 1)], v = a[Math.min(M - 1, i + 1)], k = (Math.min(M - 1, i + 1) - Math.max(0, i - 1)) / (M - 1); return [(v[0] - u[0]) / k, (v[1] - u[1]) / k]; };
    const d1 = q.map((_, i) => g(q, i)), d2 = d1.map((_, i) => g(d1, i)), sp = d1.map(d => Math.hypot(...d) + 1e-9);
    const soft = (a, sg) => { const { R, k } = kernel(sg); return a.map((_, i) => { let s = 0; for (let j = -R; j <= R; j++) s += k[j + R] * a[Math.max(0, Math.min(M - 1, i + j))]; return s; }); };
    const v = soft(soft(d1.map((d, i) => Math.abs(d[0] * d2[i][1] - d[1] * d2[i][0]) / sp[i] ** 3), 20).map(k => (k + 1) ** (-1 / 3)), 30), t = [0];
    for (let i = 1; i < M; i++) t.push(t[i - 1] + 0.5 * (sp[i] / v[i] + sp[i - 1] / v[i - 1]));
    const path = []; for (let i = 0, j = 0; i <= n; i++) { const x = t[M - 1] * i / n; while (j < M - 2 && t[j + 1] < x) j++; const f = (x - t[j]) / (t[j + 1] - t[j]); path.push([q[j][0] + f * (q[j + 1][0] - q[j][0]), q[j][1] + f * (q[j + 1][1] - q[j][1])]); }
    return put(blur(path, n / 150));
  }

  // ---- browser only: read glyphs through the canvas ----
  let cv, cx;
  function canvas(size) { cv ??= document.createElement('canvas'); cx ??= cv.getContext('2d', { willReadFrequently: true }); cv.width = Math.ceil(size * 2.6); cv.height = Math.ceil(size * 2.4); return cx; }
  function reader(family) {
    const probe = canvas(400); probe.font = `1000px "${family}"`; const x = probe.measureText('x').actualBoundingBoxAscent || 500, size = 1000 * PX / x;
    const small = (c, back) => { const k = canvas(60); k.font = `60px "${family}", ${back}`; k.fillText(c, 40, 90); return k.getImageData(0, 0, cv.width, cv.height).data; };
    return {
      space: (() => { probe.font = `${size}px "${family}"`; return probe.measureText(' ').width / PX; })(),
      has(c) { const a = small(c, 'serif'), b = small(c, 'monospace'); for (let i = 3; i < a.length; i += 4) if (a[i] !== b[i]) return false; return true; },   // a missing glyph shows the fallback font instead
      glyph(c) {
        const k = canvas(size), W = cv.width, H = cv.height, ox = size * 0.7 | 0, oy = size * 1.6 | 0; k.font = `${size}px "${family}"`; k.fillText(c, ox, oy);
        const advance = k.measureText(c).width / PX, px = k.getImageData(0, 0, W, H).data; let x0 = W, x1 = -1, y0 = H, y1 = -1;
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (px[4 * (y * W + x) + 3] > 127) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
        if (x1 < 0) return { advance, strokes: [] };
        const w = x1 - x0 + 7, h = y1 - y0 + 7, data = new Uint8Array(w * h); for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) data[(y - y0 + 3) * w + x - x0 + 3] = px[4 * (y * W + x) + 3] > 127 ? 1 : 0;
        return { advance, strokes: trace({ w, h, data }, x0 - 3 - ox, oy - y0 + 3) };
      },
    };
  }
  return { trace, timed, reader, length };
})();
