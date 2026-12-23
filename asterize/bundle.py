"""python -m asterize.bundle   ->   viewer/fonts.js, every solved font in fonts/ in one file the viewer can load."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def bundle(fonts: Path = ROOT / "fonts", out: Path = ROOT / "viewer" / "fonts.js") -> int:
    pack = []
    for f in sorted(fonts.glob("*.asterized.json")):
        d = json.loads(f.read_text())
        if not d["glyphs"]:
            continue
        keep = ("advance", "pens", "q", "v", "m")
        d["glyphs"] = {c: {k: g[k] for k in keep} for c, g in d["glyphs"].items() if g.get("fit", {}).get("ok", True)}
        pack.append(d)
    out.write_text("globalThis.ASTERIZED = [\n" + ",\n".join(json.dumps(d, separators=(",", ":")) for d in pack) + "\n];\n")
    return len(pack)


if __name__ == "__main__":
    print(f"{bundle()} font(s) -> viewer/fonts.js")
