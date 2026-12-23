"""Mutual gravity in 3D, stepped with leapfrog so the motion can be run backwards exactly.

Every body moves and every body pulls on every other. No fixed masses, no damping, no speed limit.
Units: x-height = 1, G = 1, and one writing-time = 1. Screen is x, y; z is depth.
"""

import numpy as np

SOFTENING = 0.05  # bodies act like small fuzzy balls rather than points
EPS2 = SOFTENING**2
PEN_MASS = 1e-3

# Saved in every asterized font, so the file alone is enough to redraw it.
RULES = {
    "units": "x-height = 1, gravitational constant = 1, time to write a letter = 1",
    "axes": "x right, y up from the baseline, z toward the reader, who looks straight along z",
    "gravity": "a[i] = sum over j != i of m[j] * (q[j] - q[i]) / (|q[j] - q[i]|^2 + softening^2)^1.5",
    "step": "leapfrog: v += a*dt/2; q += v*dt; a = gravity(q); v += a*dt/2",
    "steps": 1200,
    "start": "q, v and m are each body's position, velocity and mass at t = 0, when writing starts",
    "pens": "the first `pens` bodies draw the letter from t = 0 to t = 1; the others only pull",
    "while_writing": "a body feels only the bodies of its own letter",
    "before_and_after": "every body in the text pulls on every other; for t < 0 run the steps with negative dt",
    "placing": "adding a constant to x or y moves a letter; adding one to z, or to every vz, changes only the side view",
}


def gravity(q: np.ndarray, m: np.ndarray) -> np.ndarray:
    d = q[None] - q[:, None]
    r2 = (d**2).sum(-1) + EPS2
    return (d * (m[None, :, None] * r2[..., None] ** -1.5)).sum(1)


def fly(q, v, m, dt, steps):
    """Returns final position, final velocity and all positions (steps + 1, bodies, 3)."""
    q, v = np.array(q, float), np.array(v, float)
    out = np.empty((steps + 1, *q.shape))
    out[0] = q
    a = gravity(q, m)
    for i in range(steps):
        v += 0.5 * dt * a
        q += dt * v
        a = gravity(q, m)
        v += 0.5 * dt * a
        out[i + 1] = q
    return q, v, out


def rewind(q, v, m, dt, steps):
    """State `steps` earlier. Gravity is time-symmetric: flip velocities, fly, flip back."""
    q, v, out = fly(q, -np.asarray(v), m, dt, steps)
    return q, -v, out[::-1]
