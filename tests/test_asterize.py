import json
from pathlib import Path

import numpy as np
import pytest

from asterize.physics import RULES, fly, rewind
from asterize.strokes import MOST, _centre_lines, glyph_strokes, timed

ROOT = Path(__file__).resolve().parent.parent
DEJAVU, SERIF = ROOT / "viewer/fonts/DejaVuSans.ttf", ROOT / "fonts/Lorestta.otf"


def test_rewinding_then_flying_returns_to_the_start():
    rng = np.random.default_rng(3)
    q, v, m = rng.normal(size=(12, 3)), rng.normal(size=(12, 3)) * 3, rng.uniform(0.2, 5, 12)
    q0, v0, _ = rewind(q, v, m, 1 / 1200, 1200)
    assert np.abs(q0 - q).max() > 0.5
    q1, v1, _ = fly(q0, v0, m, 1 / 1200, 1200)
    assert np.abs(q1 - q).max() < 1e-9 and np.abs(v1 - v).max() < 1e-9


@pytest.mark.parametrize("ch,pens", [("c", 1), ("o", 1), ("s", 1), ("l", 1), ("i", 2), ("x", 2), ("n", 2), ("z", 3), ("m", 3)])
def test_strokes_match_how_the_letter_is_written(ch, pens):
    g = glyph_strokes(DEJAVU, ch)
    assert len(g.strokes) == pens
    assert all(len(w) == len(s) and (w > 0).all() for s, w in zip(g.strokes, g.widths))


def test_serif_font_gives_strokes_for_every_letter():
    for ch in "abcdefghijklmnopqrstuvwxyz":
        g = glyph_strokes(SERIF, ch)
        assert 1 <= len(g.strokes) <= 8, ch


def test_timing_covers_the_stroke_and_slows_in_bends():
    g = glyph_strokes(DEJAVU, "s")
    p = timed(g.strokes[0], 600)
    assert np.linalg.norm(p[0] - g.strokes[0][0]) < 0.03 and np.linalg.norm(p[-1] - g.strokes[0][-1]) < 0.03
    speed = np.linalg.norm(np.diff(p, axis=0), axis=1)
    assert speed.max() > 1.2 * speed.min()


def test_heavy_stem_is_kept_and_corners_are_not():
    img = np.zeros((300, 260), bool)
    img[10:290, 20:90] = True  # a stem 70 px wide
    img[110:290, 20:240] = True  # and a heavy bowl
    img[180:220, 90:170] = False
    raw, _, _ = _centre_lines(img)
    assert min(s[:, 0].min() for s in raw) < 60, "the stem above the bowl went missing"
    assert len(raw) <= MOST


@pytest.mark.parametrize("path", sorted((ROOT / "fonts").glob("*.asterized.json")), ids=lambda p: p.stem)
def test_a_saved_font_is_enough_to_redraw_it(path):
    """Follow the rules written in the file, using nothing from the package."""
    font = json.loads(path.read_text())
    assert font["rules"] == RULES
    steps, eps2 = font["rules"]["steps"], font["softening"] ** 2

    def gravity(q, m):
        d = q[None] - q[:, None]
        return (d * (m[None, :, None] * ((d**2).sum(-1) + eps2)[..., None] ** -1.5)).sum(1)

    for ch in [c for c in "aes" if c in font["glyphs"]] or list(font["glyphs"])[:3]:
        g = font["glyphs"][ch]
        q, v, m, dt = np.array(g["q"]), np.array(g["v"]), np.array(g["m"]), 1 / steps
        drawn, a = [q[: g["pens"], :2].copy()], gravity(q, m)
        for _ in range(steps):
            v = v + a * dt / 2
            q = q + v * dt
            a = gravity(q, m)
            v = v + a * dt / 2
            drawn.append(q[: g["pens"], :2].copy())
        off = np.array(drawn)[:: steps // 40].transpose(1, 0, 2) - np.array(g["target"])
        assert np.linalg.norm(off, axis=-1).max() < 0.035, ch
