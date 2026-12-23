"""Find moving masses whose gravity makes free pens draw a glyph.

Start: one light mass per bend, timed to cross the page in depth just as its kick is needed.
Then, in one continuous deformation of the problem:
  1. pens are held to the strokes by a spring while the masses' pull on each other fades in;
  2. the spring is loosened to zero, so the last solve is free flight under gravity alone.
What the spring had to do is penalised throughout, so by the end there is nothing left for it to do.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .physics import EPS2, PEN_MASS, fly

jax.config.update("jax_enable_x64", True)

STEPS = 600
GOOD_RMS, GOOD_MAX = 0.004, 0.02  # in x-heights


@dataclass
class Solution:
    q: np.ndarray  # bodies at the moment writing starts; pens first
    v: np.ndarray
    m: np.ndarray
    pens: int
    rms: float
    worst: float
    drift: float  # how far the drawing moves when time steps are 8x finer
    closest: float
    seconds: float = 0.0
    tries: int = 1

    @property
    def ok(self) -> bool:
        return self.rms < GOOD_RMS and self.worst < GOOD_MAX and self.drift < 0.01


def unpack(th, P, K):
    pen = th[: 6 * P].reshape(P, 6)
    h = th[6 * P :].reshape(K, 7)  # crossing x, y, time; velocity; log mass
    u = h[:, 3:6]
    q0 = jnp.concatenate([h[:, :2], jnp.zeros((K, 1))], 1) - u * h[:, 2:3]
    return (
        jnp.concatenate([pen[:, :3], q0]),
        jnp.concatenate([pen[:, 3:], u]),
        jnp.concatenate([jnp.full(P, PEN_MASS), jnp.exp(h[:, 6])]),
    )


def _guess(T, rng, offset, depth_speed):
    P, n = T.shape[0], T.shape[1] - 1
    V = np.gradient(T, 1.0 / n, axis=1)
    A = np.gradient(V, 1.0 / n, axis=1)
    rows = []
    head = np.unwrap(np.arctan2(V[..., 1], V[..., 0]), axis=1)
    counts = np.maximum(2, np.ceil(np.abs(np.diff(head, axis=1)).sum(1) / np.radians(36))).astype(int)
    offset *= min(1.0, np.sqrt(12 / counts.sum()))  # a crowded letter needs closer, lighter passes
    for p, k in enumerate(counts):
        w = np.hypot(*A[p].T) ** 0.5
        w = np.cumsum(w + 0.3 * w.mean() + 1e-6)
        edge = np.interp(np.arange(k + 1) / k, (w - w[0]) / (w[-1] - w[0]), np.linspace(0, 1, n + 1))
        for e0, e1 in zip(edge[:-1], edge[1:]):
            i0, i1 = int(e0 * n), min(max(int(e1 * n), int(e0 * n) + 2), n)
            kick = V[p, i1] - V[p, i0]
            size = np.hypot(*kick)
            d = kick / size if size > 0.3 else (lambda a: np.array([np.cos(a), np.sin(a)]))(rng.uniform(0, 2 * np.pi))
            b = offset * rng.uniform(0.8, 1.2) * (1 if size > 0.3 else 2)
            tk = 0.5 * (e0 + e1)
            i = int(tk * n)
            z = depth_speed * rng.uniform(0.93, 1.07)
            rows.append([*(T[p, i] + b * d), tk, *(0.3 * V[p, i]), z, np.log(max(size, 0.3) * b * z / 2)])
    while len(rows) < 6:  # plain strokes barely need steering, but nothing here should be bare
        a, b, tk = rng.uniform(0, 2 * np.pi), rng.uniform(0.35, 0.6), rng.uniform(0.1, 0.9)
        i = int(tk * n)
        rows.append([*(T[0, i] + b * np.array([np.cos(a), np.sin(a)])), tk, 0, 0, depth_speed * 0.7, np.log(1.0)])
    rows.sort(key=lambda r: r[2])
    for j, r in enumerate(rows):
        r[5] *= 1 if j % 2 else -1
    pen = np.concatenate([T[:, 0], np.zeros((P, 1)), V[:, 1], np.zeros((P, 1))], 1)
    return np.concatenate([pen.ravel(), np.array(rows).ravel()]), len(rows)


def _problem(T, P, K):
    n = T.shape[1] - 1
    dt = 1.0 / n
    Tj = jnp.asarray(np.swapaxes(T, 0, 1))  # (time, pen, 2)
    V = jnp.asarray(np.swapaxes(np.gradient(T, dt, axis=1), 0, 1))
    tan = V / (jnp.linalg.norm(V, axis=-1, keepdims=True) + 1e-9)
    speed = jnp.linalg.norm(V, axis=-1) + 0.3
    nor = jnp.stack([-tan[..., 1], tan[..., 0]], -1)
    iu = np.triu_indices(K, 1)

    def residual(th, ref, c, k, fit):
        q, v, m = unpack(th, P, K)
        scale = jnp.ones((P + K, P + K)).at[P:, P:].set(c)

        def grav(q):
            d = q[None] - q[:, None]
            r2 = (d**2).sum(-1) + EPS2
            return (d * ((scale * m[None, :])[..., None] * r2[..., None] ** -1.5)).sum(1)

        def step(s, ref_t):
            q, v, a, hv, hx = s
            x, xd = ref_t
            f = -k * (q[:P, :2] - x) - 2 * jnp.sqrt(k + 1e-12) * (v[:P, :2] - xd)
            f = jnp.where(k > 0, f, 0.0)
            v = v + 0.5 * dt * a
            v = v.at[:P, :2].add(dt * f)
            q = q + dt * v
            a = grav(q)
            v = v + 0.5 * dt * a
            hv = hv + dt * f
            hx = hx + dt * hv
            return (q, v, a, hv, hx), (q, hx)

        z = jnp.zeros((P, 2))
        _, (tr, hidden) = jax.lax.scan(step, (q, v, grav(q), z, z), (Tj[:-1], V[:-1]))
        e = tr[:, :P, :2] - Tj[1:]
        en, et = (e * nor[1:]).sum(-1), (e * tan[1:]).sum(-1)
        turn = jnp.diff(en, axis=0) * n / speed[1:-1]  # heading error, radians: what the eye reads as facets
        h = tr[::3, P:]
        d2 = ((h[:, iu[0]] - h[:, iu[1]]) ** 2).sum(-1)
        close = jnp.sqrt((jax.nn.relu(1 - d2 / 0.16**2) ** 2).sum(1) + 1e-16)
        dp2 = ((h[:, :, None] - tr[::3, None, :P]) ** 2).sum(-1)
        graze = jnp.sqrt((jax.nn.relu(1 - dp2 / 0.07**2) ** 2).sum((1, 2)) + 1e-16)
        lm = jnp.log(m[P:])
        return jnp.concatenate(
            [
                fit * en[::3].ravel(),
                0.4 * et[::3].ravel(),
                2.0 * fit * e[-1].ravel(),
                0.02 * fit * turn[::3].ravel(),
                (hidden[2::3] * jnp.where(k > 0, 1.0, 0.0)).ravel(),
                0.01 * tr[::10, :P, 2].ravel(),
                0.1 * close,
                0.1 * graze,
                0.1 * jax.nn.relu(lm - np.log(20.0)),
                0.1 * jax.nn.relu(np.log(0.15) - lm),
                1e-3 * (th - ref),
            ]
        )

    def normal(th, *a):
        r = residual(th, *a)
        J = jax.jacfwd(residual)(th, *a)
        return J.T @ J, J.T @ r

    def trial(th, H, g, lam, *a):
        s = jnp.linalg.solve(H + lam * jnp.diag(jnp.diag(H) + 1e-9), -g)
        r = residual(th + s, *a)
        return th + s, r @ r

    cost = lambda th, *a: (lambda r: r @ r)(residual(th, *a))  # noqa: E731
    return jax.jit(normal), jax.jit(trial), jax.jit(cost)


def _lm(prob, th, args, iters, deadline, lam=1e-3, tol=1e-3):
    normal, trial, cost = prob
    c = float(cost(th, *args))
    for _ in range(iters):
        if time.time() > deadline:
            break
        H, g = normal(th, *args)
        for _ in range(7):
            t2, c2 = trial(th, H, g, lam, *args)
            c2 = float(c2)
            if np.isfinite(c2) and c2 < c:
                break
            lam *= 5
        else:
            break
        gain = (c - c2) / c
        th, c, lam = t2, c2, max(lam / 5, 1e-9)
        if gain < tol:
            break
    return th, c


def judge(th, T, P, K) -> Solution:
    """Score with the plain integrator, away from the solver, and again at 8x finer steps."""
    q, v, m = (np.asarray(x) for x in unpack(th, P, K))
    n = T.shape[1] - 1
    target = np.swapaxes(T, 0, 1)
    _, _, a = fly(q, v, m, 1.0 / n, n)
    _, _, b = fly(q, v, m, 1.0 / n / 8, n * 8)
    b = b[::8]
    tan = np.gradient(target, axis=0)
    tan /= np.linalg.norm(tan, axis=-1, keepdims=True) + 1e-9
    e = b[:, :P, :2] - target
    off = np.abs(e[..., 0] * tan[..., 1] - e[..., 1] * tan[..., 0])  # distance off the line
    off[[0, -1]] = np.linalg.norm(e[[0, -1]], axis=-1)
    d = np.linalg.norm(b[:, :, None] - b[:, None], axis=-1) + 9 * np.eye(P + K)
    return Solution(
        q, v, m, P, float(np.sqrt((off**2).mean())), float(off.max()),
        float(np.linalg.norm(a[:, :P, :2] - b[:, :P, :2], axis=-1).max()), float(d.min()),
    )  # fmt: skip


def solve(
    T: np.ndarray, budget=60.0, seed=0, log=None, offsets=(0.18, 0.15, 0.2, 0.12), speeds=(6.0, 8.0, 5.0, 11.0, 7.0)
) -> Solution:
    """T: (pens, STEPS + 1, 2) target positions. Tries new starts until one is good or time runs out."""
    say = log or (lambda *_: None)
    t0 = time.time()
    best, tries, probs = None, 0, {}
    while best is None or (not best.ok and time.time() - t0 < budget):
        rng = np.random.default_rng(1000 * seed + tries)
        offset = offsets[tries % len(offsets)]
        speed = speeds[tries % len(speeds)]
        tries += 1
        th, K = _guess(T, rng, offset, speed)
        P = len(T)
        prob = probs.setdefault(K, None) or _problem(T, P, K)
        probs[K] = prob
        ref = th = jnp.asarray(th)
        end = t0 + budget
        hist = []
        th, cost = _lm(prob, th, (ref, 0.0, 400.0, 1.0), 12, end)
        hist.append(f"{cost:.2g}")
        c, dc, stuck = 0.0, 0.15, 0
        while c < 1 and stuck < 6 and time.time() < end:
            nc = min(1.0, c + dc)
            t2, c2 = _lm(prob, th, (ref, nc, 400.0, 1.0), 5, end)
            if c2 < max(4 * cost, 0.05):
                th, cost, c, dc, stuck = t2, c2, nc, dc * 1.6, 0
            else:
                dc, stuck = dc / 2.5, stuck + 1
        hist.append(f"c={c:.2f}:{cost:.2g}")
        if c < 1:
            say(f"   try {tries} K={K} {' '.join(hist)} gave up {time.time() - t0:.0f}s")
            if best is None:
                best = judge(th, T, P, K)
            continue
        for k in (100.0, 30.0, 10.0, 3.0, 0.0):
            th, cost = _lm(prob, th, (th, 1.0, k, 1.0), 10 if k else 25, end, tol=1e-2 if k else 1e-3)
            hist.append(f"{cost:.2g}")
        th, cost = _lm(prob, th, (th, 1.0, 0.0, 5.0), 40, max(end, time.time() + 15), tol=3e-3)  # polish
        hist.append(f"{cost:.2g}")
        s = judge(th, T, P, K)
        score = f"rms {s.rms:.4f} max {s.worst:.4f} drift {s.drift:.4f}"
        say(f"   try {tries} K={K} {' '.join(hist)} -> {score} {time.time() - t0:.0f}s")
        if best is None or s.rms < best.rms:
            best = s
    best.seconds, best.tries = time.time() - t0, tries
    return best
