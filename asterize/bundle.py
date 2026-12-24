"""python -m asterize.bundle   ->   viewer/fonts.js and viewer/fonts/*.json, every solved font in fonts/ as the site loads it.

The first font is in the page from the start. The rest are only named there, and load when someone picks them.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIRST = "DejaVuSans"  # also stands in for characters another font lacks
EMOJI = "Emoji"  # not a font to pick: lends its symbols to all the others
KEEP = ("advance", "pens", "q", "v", "m")


def bundle(fonts: Path = ROOT / "fonts", viewer: Path = ROOT / "viewer") -> int:
    names = [f.name.removesuffix(".asterized.json") for f in fonts.glob("*.asterized.json")]
    names.sort(key=lambda n: (n != FIRST, n))
    (viewer / "fonts").mkdir(exist_ok=True)
    pack, emoji, made = [], None, set()

    def write(data) -> str:
        return json.dumps(data, separators=(",", ":"), ensure_ascii=False)

    for name in names:
        d = json.loads((fonts / f"{name}.asterized.json").read_text())
        d["glyphs"] = {c: {k: g[k] for k in KEEP} for c, g in d["glyphs"].items() if g.get("fit", {}).get("ok", True)}
        if not d["glyphs"]:
            continue
        if not pack and name != EMOJI:
            pack.append(d)
            continue
        d.pop("rules")  # the same for every font, so the first one's copy will do
        file = f"fonts/{name}.json"
        (viewer / file).write_text(write(d))
        made.add(viewer / file)
        if name == EMOJI:
            emoji = {"font": d["font"], "file": file, "has": "".join(d["glyphs"])}
        else:
            pack.append({"font": d["font"], "file": file})
    for old in set((viewer / "fonts").glob("*.json")) - made:
        old.unlink()
    (viewer / "fonts.js").write_text(
        "globalThis.ASTERIZED = [\n" + ",\n".join(map(write, pack)) + f"\n];\nglobalThis.EMOJI = {write(emoji)};\n"
    )
    return len(pack)


if __name__ == "__main__":
    print(f"{bundle()} font(s) -> viewer/fonts.js")
