"""python -m asterize some-font.ttf   ->   fonts/some-font.asterized.json"""

import argparse
import json
import os
import string
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

DEFAULT = string.ascii_lowercase + string.ascii_uppercase + string.digits + ".,!?'-"


def _name(font: Path) -> str:
    import freetype

    face = freetype.Face(str(font))
    family, style = (x.decode(errors="replace") if x else "" for x in (face.family_name, face.style_name))
    return (family or font.stem) + ("" if style.lower() in ("", "regular", "book", "roman") else f" {style}")


def notice(font: Path) -> dict:
    """The font's own copyright and licence lines. Most open licences ask that they travel with anything made from it."""
    import freetype

    face, found = freetype.Face(str(font)), {}
    for i in range(face.sfnt_name_count):
        n = face.get_sfnt_name(i)
        if n.name_id in (0, 13, 14):
            text = n.string.decode("latin-1" if n.platform_id == 1 else "utf-16-be", errors="replace")
            found.setdefault(n.name_id, " ".join(text.split()))
    licence = " ".join(found[k] for k in (13, 14) if found.get(k) and found[k] not in found.get(k - 1, ""))
    return {k: v for k, v in (("copyright", found.get(0)), ("license", licence)) if v}


def aim(font, ch: str, shared: int = 0):
    """What the pens should draw: paths over time, and the saved fields that describe them."""
    import numpy as np

    from .solve import STEPS
    from .strokes import glyph_strokes, thickness, timed

    g = glyph_strokes(font, ch)
    if not g.strokes:
        return None, {"advance": round(g.advance, 5), "target": [], "thickness": []}
    T, whose = np.stack([timed(s, STEPS) for s in g.strokes]), list(range(len(g.strokes)))
    for _ in range(shared):
        T, whose = share(T, whose)
    wide = [np.round(thickness(p, g.strokes[i], g.widths[i]), 4).tolist() for p, i in zip(T, whose)]
    return T, {"advance": round(g.advance, 5), "target": np.round(T[:, :: STEPS // 40], 4).tolist(), "thickness": wide}


def share(T, whose):
    """Split the stroke that asks most of its pen between two pens. Each moves half as fast and needs a quarter of the pull."""
    import numpy as np

    n = T.shape[1] - 1
    rough = T[:, :: n // 40]
    i = int(np.square(np.diff(rough, 2, axis=1)).sum((1, 2)).argmax())
    fine = np.stack([np.interp(np.arange(2 * n + 1) / 2, np.arange(n + 1), T[i, :, d]) for d in (0, 1)], 1)
    return np.concatenate([T[:i], [fine[: n + 1], fine[n:]], T[i + 1 :]]), [*whose[: i + 1], *whose[i:]]


def follows(saved: dict, T) -> bool:
    """Is a saved letter still drawn along these strokes, however many pens share them?"""
    import numpy as np

    near = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=-1).min(1).max()  # noqa: E731
    was, now = np.array(saved["target"]).reshape(-1, 2), T[:, ::5].reshape(-1, 2)
    return len(was) > 0 and near(was, now) < 0.02 and near(now, was) < 0.12


def work(font: str, ch: str, budget: float, saved: dict | None):
    import numpy as np

    from .solve import solve

    T, info = aim(font, ch)
    if T is None:
        return ch, {**info, "pens": 0, "q": [], "v": [], "m": []}, None
    if saved and saved.get("fit", {}).get("ok") and follows(saved, T):
        return ch, saved, None  # same strokes: the solution still stands
    s = solve(T, budget=budget)
    for shared in (1, 2):
        if s.ok:
            break
        T, info = aim(font, ch, shared)
        s = solve(T, budget=budget)
    num = np.vectorize(lambda x: float(f"{x:.11g}"))
    fit = {"rms": round(s.rms, 5), "max": round(s.worst, 5), "ok": s.ok}
    return ch, {**info, "pens": s.pens, "q": num(s.q).tolist(), "v": num(s.v).tolist(), "m": num(s.m).tolist(), "fit": fit}, s


def main():
    ap = argparse.ArgumentParser(prog="asterize", description="Solve a font into letters drawn by gravity.")
    ap.add_argument("font", type=Path)
    ap.add_argument("-o", "--out", type=Path)
    ap.add_argument("--chars", default=DEFAULT)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--budget", type=float, default=240, help="most seconds to spend on one letter")
    ap.add_argument("--redo", action="store_true", help="solve again even if already in the output file")
    a = ap.parse_args()
    out = a.out or Path("fonts") / f"{a.font.stem}.asterized.json"
    from .physics import RULES, SOFTENING
    from .strokes import glyph_strokes

    data = {"format": "asterized-font/1", "font": a.font.stem, "softening": SOFTENING, "rules": RULES, "glyphs": {}}
    if out.exists() and not a.redo:
        data = json.loads(out.read_text())
    data = {"format": data["format"], "font": _name(a.font), **notice(a.font), **{k: v for k, v in data.items() if k != "font"}}
    data["rules"] = RULES
    data["space"] = round(glyph_strokes(a.font, " ").advance, 5)
    todo = [c for c in dict.fromkeys(a.chars) if not c.isspace()]
    # One thread per worker: many small solves beat one wide one.
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()
    print(f"{a.font.name}: {len(todo)} letters, {a.workers} at a time", flush=True)
    bad = []
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(work, str(a.font), c, a.budget, data["glyphs"].get(c)): c for c in todo}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                ch, g, s = job.result()
            except Exception as e:  # one odd glyph must not sink the font
                bad.append(jobs[job])
                print(f"[{i}/{len(todo)}] {jobs[job]}  FAILED {type(e).__name__}: {e}", flush=True)
                continue
            data["glyphs"][ch] = g
            if s and not s.ok:
                bad.append(ch)
            if s:
                print(f"[{i}/{len(todo)}] {ch}  {'ok ' if s.ok else 'POOR'} pens {s.pens} masses {len(s.m) - s.pens} "
                      f"off by {s.rms:.4f} avg {s.worst:.4f} max, tries {s.tries}, {s.seconds:.0f}s", flush=True)  # fmt: skip
            data["glyphs"] = dict(sorted(data["glyphs"].items()))
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
            tmp.replace(out)
    from .bundle import bundle

    bundle()
    print(f"done in {time.time() - t0:.0f}s -> {out}" + (f"; needs work: {''.join(bad)}" if bad else ""), flush=True)
    return 1 if bad else 0
