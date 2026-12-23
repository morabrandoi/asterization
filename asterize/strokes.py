"""Turn a font glyph into pen strokes: ordered centre lines, one per pen.

Fonts store outlines. We thin the filled glyph to a one-pixel skeleton, read that as a graph,
join edges that run straight through a junction, and cut where a stroke turns a sharp corner.

Units: x-height = 1, baseline at y = 0, y up. x starts at the glyph origin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import freetype
import numpy as np
from scipy.interpolate import splev, splprep
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, label, map_coordinates
from skimage.morphology import skeletonize

PX = 220  # x-height in pixels while tracing
CORNER_DEG = 62.0  # sharper than this and the stroke is split between two pens
STUB = 0.04  # a branch must stick out this far, in x-heights, to count as a stroke
MOST = 12  # more strokes than this is texture, such as chalk, not writing: soften the shape and retrace
SOFTEN = (0.0, 0.035, 0.055, 0.08)  # blur to try, in x-heights


@dataclass
class Glyph:
    char: str
    advance: float
    strokes: list[np.ndarray] = field(default_factory=list)  # each (n, 2)
    widths: list[np.ndarray] = field(default_factory=list)  # font thickness at each stroke point
    weight: float = 0.0  # typical stroke thickness


def _raster(font: str | Path, ch: str):
    face = freetype.Face(str(font))
    face.set_pixel_sizes(0, 1000)
    face.load_char("x", freetype.FT_LOAD_NO_BITMAP | freetype.FT_LOAD_NO_HINTING)
    size = int(round(1000 * PX / (face.glyph.metrics.height / 64)))
    face.set_pixel_sizes(0, size)
    face.load_char(ch, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
    g = face.glyph
    bm = g.bitmap
    if bm.width == 0:
        return None, 0, 0, g.linearHoriAdvance / 65536
    img = np.array(bm.buffer, np.uint8).reshape(bm.rows, bm.pitch)[:, : bm.width] > 127
    return np.pad(img, 3), g.bitmap_left - 3, g.bitmap_top + 3, g.linearHoriAdvance / 65536


def _graph(sk: np.ndarray):
    """Skeleton pixels -> (nodes, edges). Clumps of junction pixels become one node."""
    pts = [tuple(p) for p in np.argwhere(sk)]
    on = set(pts)

    def nbrs(p):
        y, x = p
        four = [q for q in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)) if q in on]
        diag = []
        for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            q = (y + dy, x + dx)
            if q in on and (y + dy, x) not in on and (y, x + dx) not in on:
                diag.append(q)
        return four + diag

    N = {p: nbrs(p) for p in pts}
    node_of: dict = {}
    nodes: list[list] = []
    for p in pts:
        if len(N[p]) == 2 or p in node_of:
            continue
        clump, todo = [], [p]
        node_of[p] = len(nodes)
        while todo:
            c = todo.pop()
            clump.append(c)
            for q in N[c]:
                if len(N[q]) > 2 and len(N[c]) > 2 and q not in node_of:
                    node_of[q] = len(nodes)
                    todo.append(q)
        nodes.append(clump)
    edges, seen = [], set()
    for i, clump in enumerate(nodes):
        for p in clump:
            for q in N[p]:
                if node_of.get(q) == i or (p, q) in seen:
                    continue
                path = [p, q]
                while path[-1] not in node_of:
                    nxt = [r for r in N[path[-1]] if r != path[-2]]
                    path.append(nxt[0])
                seen.add((path[0], path[1]))
                seen.add((path[-1], path[-2]))
                edges.append([i, node_of[path[-1]], path])
    used = {p for e in edges for p in e[2]} | set(node_of)
    for p in pts:  # closed loops with no node, such as "o": open them at the top
        if p in used:
            continue
        loop, prev = [p], None
        while True:
            nxt = [r for r in N[loop[-1]] if r != prev]
            prev = loop[-1]
            if not nxt or nxt[0] == p:
                break
            loop.append(nxt[0])
        k = min(range(len(loop)), key=lambda j: loop[j][0])
        loop = loop[k:] + loop[:k]
        used |= set(loop)
        nodes.append([loop[0]])
        edges.append([len(nodes) - 1, len(nodes) - 1, loop + [loop[0]]])
    return [np.mean(c, axis=0) for c in nodes], edges


def _length(p):
    return float(np.linalg.norm(np.diff(np.asarray(p, float), axis=0), axis=1).sum())


def _simplify(nodes, edges, r, depth):
    """Drop spurs and fuse junctions closer than about one stroke width (r = half width, px).

    A corner of the outline makes a spur that tapers to nothing. In a heavy font a real stem can be
    just as short for its width, but it is still thick at its tip, so it stays.
    """

    def real(p, tip, root):
        end, base = (depth[tuple(np.round(q).astype(int))] for q in (p[tip], p[root]))
        return end > 0.3 * r and _length(p) + end - base > STUB * PX

    parent = list(range(len(nodes)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    changed = True
    while changed:
        changed = False
        deg = np.zeros(len(nodes), int)
        for a, b, _ in edges:
            deg[find(a)] += 1
            deg[find(b)] += 1
        for e in list(edges):
            a, b = find(e[0]), find(e[1])
            L = _length(e[2])
            tip, root = (0, -1) if deg[a] == 1 else (-1, 0)
            if a != b and (deg[a] == 1) != (deg[b] == 1) and L < 1.6 * r and not real(e[2], tip, root):
                edges.remove(e)
                changed = True
                break
            if a != b and deg[a] > 2 and deg[b] > 2 and L < 2.2 * r:
                nodes[a] = (nodes[a] + nodes[b]) / 2
                parent[b] = a
                edges.remove(e)
                changed = True
                break
    out = []
    for a, b, p in edges:
        a, b = find(a), find(b)
        p = np.asarray(p, float)
        out.append([a, b, np.vstack([nodes[a], p[1:-1], nodes[b]]) if len(p) > 2 else p])
    return nodes, out


def _serifs(edges, depth):
    """Two short flags at the end of a stem are a serif: draw one short stroke across instead."""
    ends: dict[int, list] = {}
    for e in edges:
        ends.setdefault(e[0], []).append(e)
        ends.setdefault(e[1], []).append(e)
    drop, add = [], []
    for n, es in ends.items():
        if len(es) != 3:
            continue
        flags = []
        for e in es:
            p = e[2] if e[0] == n else e[2][::-1]
            thick = depth[tuple(np.round(p[0]).astype(int))]
            if e[0] != e[1] and len(ends[e[1] if e[0] == n else e[0]]) == 1 and _length(p) < 4 * thick:
                flags.append((e, p))
        if len(flags) == 2:
            (e1, p1), (e2, p2) = flags
            drop += [e1, e2]
            a, b = (e[1] if e[0] == n else e[0] for e in (e1, e2))
            add.append([a, b, np.linspace(p1[-1], p2[-1], 12)])
    return [e for e in edges if not any(e is d for d in drop)] + add


def _direction(p, r):
    """Unit direction leaving the start of p, measured past the junction blur."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    i = min(np.searchsorted(s, 0.8 * r), len(p) - 2)
    j = min(np.searchsorted(s, 2.6 * r), len(p) - 1)
    d = p[max(j, i + 1)] - p[i]
    return d / (np.linalg.norm(d) + 1e-9)


def _join(edges, r):
    """Join edge ends that carry straight on through a junction."""
    ends: dict[int, list] = {}
    for k, (a, b, p) in enumerate(edges):
        ends.setdefault(a, []).append((k, 0, _direction(p, r)))
        ends.setdefault(b, []).append((k, 1, _direction(p[::-1], r)))
    link = {}
    for lst in ends.values():
        pairs = sorted(
            (float(d1 @ d2), (k1, e1), (k2, e2)) for i, (k1, e1, d1) in enumerate(lst) for k2, e2, d2 in lst[i + 1 :]
        )
        limit = -0.0 if len(lst) == 2 else -0.72
        for c, u, v in pairs:
            if c < limit and u not in link and v not in link:
                link[u], link[v] = v, u
    strokes, done = [], set()
    starts = [(k, e) for k in range(len(edges)) for e in (0, 1) if (k, e) not in link]
    for k, e in starts + [(k, 0) for k in range(len(edges))]:
        if k in done:
            continue
        path = []
        while k not in done:
            done.add(k)
            p = edges[k][2] if e == 0 else edges[k][2][::-1]
            path.append(p if not path else p[1:])
            nxt = link.get((k, 1 - e))
            if nxt is None:
                break
            k, e = nxt
        strokes.append(np.vstack(path))
    return strokes


def _smooth(p, sigma):
    """Even spacing, then smooth, keeping the ends where they are."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    keep = np.concatenate([[True], np.diff(s) > 0])
    p, s = p[keep], s[keep]
    n = max(int(s[-1]), 8)
    u = np.linspace(0, s[-1], n)
    q = np.stack([np.interp(u, s, p[:, i]) for i in range(2)], 1)
    pad = min(int(4 * sigma), n - 1)
    ext = np.vstack([2 * q[0] - q[pad:0:-1], q, 2 * q[-1] - q[-2 : -pad - 2 : -1]])
    return gaussian_filter1d(ext, sigma, axis=0)[pad : pad + n]


def _true_tip(q, r):
    """Thinning eats a stroke's tip and drags it to a corner. Trim that part, then extend straight."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    i, j = np.searchsorted(s, [1.5 * r, 3.2 * r])
    d = q[i] - q[j]
    return np.vstack([q[i] + 1.9 * r * d / (np.linalg.norm(d) + 1e-9), q[i:]])


def _tip_widths(q, w, r):
    """Thickness reads falsely thin near a tip, so carry the last trustworthy value out to it."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    if s[-1] < 5 * r:
        return np.full_like(w, w.max())
    i, j = np.searchsorted(s, [2 * r, s[-1] - 2 * r])
    w = w.copy()
    w[:i], w[j:] = w[i], w[j]
    return w


def _cut_corners(p, r):
    """Split where the heading turns more than CORNER_DEG within about one stroke width."""
    q = _smooth(p, 0.25 * r)
    w = max(int(1.3 * r), 3)
    if len(q) < 4 * w:
        return [p]
    n = len(q)
    turn = np.zeros(n)
    for i in range(w, n - w):
        a, b = q[i] - q[i - w], q[i + w] - q[i]
        turn[i] = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1)))
    cuts = []
    while turn.max() > CORNER_DEG:
        i = int(turn.argmax())
        cuts.append(i)
        turn[max(0, i - 3 * w) : i + 3 * w] = 0
    out, last = [], 0
    for c in sorted(cuts) + [n - 1]:
        if c - last > w:
            out.append(q[last : c + 1])
        last = c
    return out


def _centre_lines(img):
    """Filled shape -> (centre lines in pixels, depth map, half width)."""
    sk = skeletonize(img)
    depth = distance_transform_edt(img)
    r = float(np.median(depth[sk]))
    nodes, edges = _graph(sk)
    nodes, edges = _simplify(nodes, edges, r, depth)
    edges = _serifs(edges, depth)
    raw = [s for p in _join(edges, r) for s in _cut_corners(p, r)]
    # Dots vanish in the skeleton; give each uncovered blob a short stroke of its own.
    lab, k = label(img)
    for j in range(1, k + 1):
        ys, xs = np.nonzero(lab == j)
        if len(ys) < (3.2 * r) ** 2:
            raw = [s for s in raw if lab[tuple(np.round(s[len(s) // 2]).astype(int))] != j]
            c = np.array([ys.mean(), xs.mean()])
            raw.append(np.linspace(c - [0, 0.45 * r], c + [0, 0.45 * r], 8))
    return raw, depth, r


def glyph_strokes(font: str | Path, ch: str) -> Glyph:
    img, left, top, adv = _raster(font, ch)
    g = Glyph(ch, adv / PX)
    if img is None:
        return g
    for blur in SOFTEN:
        soft = gaussian_filter(img.astype(float), blur * PX) > 0.5 if blur else img
        if not soft.any():
            break
        raw, depth, r = _centre_lines(soft)
        if len(raw) <= MOST:
            break
    g.weight = 2 * r / PX
    ends = [s[i] for s in raw for i in (0, -1)]
    for s in raw:
        q = _smooth(s, 0.45 * r) if _length(s) > 4 * r else s
        if _length(q) > 6 * r and np.linalg.norm(q[0] - q[-1]) > 2 * r:
            free = [sum(np.linalg.norm(q[i] - e) < 1.5 * r for e in ends) == 1 for i in (0, -1)]
            q = _true_tip(q, r) if free[0] else q
            q = _true_tip(q[::-1], r)[::-1] if free[1] else q
        xy = np.stack([(q[:, 1] + left) / PX, (top - q[:, 0]) / PX], 1)
        wide = _tip_widths(q, 2 * map_coordinates(depth, q.T, order=1, mode="nearest") / PX, r)
        if (xy[-1] - xy[0]) @ [0.35, -1] < 0:  # write downwards and rightwards by default
            xy, wide = xy[::-1], wide[::-1]
        g.strokes.append(xy)
        g.widths.append(wide)
    order = sorted(range(len(g.strokes)), key=lambda i: -_length(g.strokes[i]))
    g.strokes, g.widths = [g.strokes[i] for i in order], [g.widths[i] for i in order]
    return g


def timed(stroke: np.ndarray, n: int) -> np.ndarray:
    """n + 1 pen positions over one writing-time, slowing in bends the way handwriting does."""
    L = _length(stroke)
    if len(stroke) < 12 or L < 0.25:
        return np.linspace(stroke[0], stroke[-1], n + 1)
    tck, _ = splprep(stroke.T, s=3e-6 * len(stroke), k=5)
    u = np.linspace(0, 1, 3000)
    x = np.array(splev(u, tck)).T
    d1 = np.gradient(x, u, axis=0)
    d2 = np.gradient(d1, u, axis=0)
    sp = np.hypot(*d1.T) + 1e-9
    k = gaussian_filter1d(np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / sp**3, 40)
    v = gaussian_filter1d((k + 1.0) ** (-1 / 3), 60, mode="nearest")
    t = np.concatenate([[0], np.cumsum(0.5 * (sp[1:] / v[1:] + sp[:-1] / v[:-1]) * np.diff(u))])
    tt = np.linspace(0, t[-1], n + 1)
    out = np.stack([np.interp(tt, t, x[:, i]) for i in range(2)], 1)
    pad = n // 20
    ext = np.vstack([2 * out[0] - out[pad:0:-1], out, 2 * out[-1] - out[-2 : -pad - 2 : -1]])
    return gaussian_filter1d(ext, n / 150, axis=0)[pad : pad + n + 1]


def thickness(path: np.ndarray, stroke: np.ndarray, widths: np.ndarray, samples: int = 41) -> np.ndarray:
    """Font thickness at evenly spaced writing times. Reads high where strokes merge."""
    at = path[np.linspace(0, len(path) - 1, samples).round().astype(int)]
    near = np.linalg.norm(at[:, None] - stroke[None], axis=-1).argmin(1)
    return np.maximum(widths[near], 0.02)
