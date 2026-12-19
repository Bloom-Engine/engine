#!/usr/bin/env python3
"""Build the engine's built-in font, native/shared/assets/NotoSans-Regular.ttf.

Noto Sans Regular, with the symbols games commonly draw added from three
other OFL Noto fonts: box drawing and block elements from Noto Sans Mono
(U+2500-259F, cell-width glyphs), and arrows, math operators, geometric
shapes, card suits and music notes from Noto Sans Math and Noto Sans
Symbols 2. Every source is pinned by release URL and SHA-256.

Usage: python3 tools/default_font.py <download dir>
Needs fontTools and network access. Writes the font in place; the result
is byte-reproducible for the pinned inputs.
"""

import copy
import hashlib
import io
import os
import sys
import urllib.request
import zipfile

from fontTools import subset
from fontTools.ttLib import TTFont

SOURCES = {
    "sans": (
        "https://github.com/notofonts/latin-greek-cyrillic/releases/download/NotoSans-v2.015/NotoSans-v2.015.zip",
        "NotoSans/unhinted/ttf/NotoSans-Regular.ttf",
        "f3961a9cde016d41a4879aecda1474d3a36d6bf54fa0e4643de029cc2248b0e8",
    ),
    "mono": (
        "https://github.com/notofonts/latin-greek-cyrillic/releases/download/NotoSansMono-v2.015/NotoSansMono-v2.015.zip",
        "NotoSansMono/unhinted/ttf/NotoSansMono-Regular.ttf",
        "b08581eed23b186c88738cebd46f40773650fbf8abc985d439a1642b6886af20",
    ),
    "sym2": (
        "https://github.com/notofonts/symbols/releases/download/NotoSansSymbols2-v2.008/NotoSansSymbols2-v2.008.zip",
        "NotoSansSymbols2/unhinted/ttf/NotoSansSymbols2-Regular.ttf",
        "c4a0a80f0041ce4be81e2478faad22776d23edb98ae3f0d19bd37044820ecf9d",
    ),
    "math": (
        "https://github.com/notofonts/math/releases/download/NotoSansMath-v3.000/NotoSansMath-v3.000.zip",
        "NotoSansMath/unhinted/ttf/NotoSansMath-Regular.ttf",
        "b127e84699212b6b2ef50aff58e0ebebeec04ffe6db1b9eb9e209c8c3d97b4aa",
    ),
}

# Box drawing and block elements, taken whole from the monospace font.
BOX = list(range(0x2500, 0x25A0))

# Symbols the previous built-in font had and Noto Sans lacks.
SYMBOL_RANGES = [
    (0x2190, 0x2195), (0x21A8, 0x21A8),
    (0x2202, 0x2202), (0x2206, 0x2206), (0x220F, 0x220F), (0x2211, 0x2211),
    (0x2215, 0x2215), (0x2219, 0x221A), (0x221E, 0x221F), (0x2229, 0x2229),
    (0x222B, 0x222B), (0x2248, 0x2248), (0x2260, 0x2261), (0x2264, 0x2265),
    (0x2302, 0x2302), (0x2310, 0x2310), (0x2320, 0x2321),
    (0x25A0, 0x25A1), (0x25AA, 0x25AC), (0x25B2, 0x25B2), (0x25BA, 0x25BA),
    (0x25BC, 0x25BC), (0x25C4, 0x25C4), (0x25CA, 0x25CB), (0x25CF, 0x25CF),
    (0x25D8, 0x25D9), (0x25E6, 0x25E6),
    (0x263A, 0x263C), (0x2640, 0x2640), (0x2642, 0x2642), (0x2660, 0x2660),
    (0x2663, 0x2663), (0x2665, 0x2666), (0x266A, 0x266B), (0x266F, 0x266F),
]
SYMBOLS = [c for a, b in SYMBOL_RANGES for c in range(a, b + 1)]

OUT = os.path.join(
    os.path.dirname(__file__), "..", "native", "shared", "assets", "NotoSans-Regular.ttf"
)


def fetch(key, cache):
    url, member, sha = SOURCES[key]
    path = os.path.join(cache, os.path.basename(member))
    if not os.path.exists(path):
        data = urllib.request.urlopen(url).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            name = next(n for n in z.namelist() if n.endswith(member))
            with open(path, "wb") as f:
                f.write(z.read(name))
    got = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if got != sha:
        sys.exit(f"{path}: sha256 {got}, expected {sha}")
    return path


def cut(path, codepoints):
    """Subset to plain outlines for the given code points (no layout tables)."""
    font = TTFont(path)
    opts = subset.Options()
    opts.layout_features = []
    opts.notdef_outline = False
    opts.glyph_names = True
    opts.drop_tables += ["MATH", "GSUB", "GPOS", "GDEF", "BASE", "STAT", "FFTM", "DSIG"]
    sub = subset.Subsetter(opts)
    sub.populate(unicodes=codepoints)
    sub.subset(font)
    buf = io.BytesIO()
    font.save(buf)
    buf.seek(0)
    return TTFont(buf)


def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(cache, exist_ok=True)
    base = TTFont(fetch("sans", cache))
    order = base.getGlyphOrder()
    glyf, hmtx = base["glyf"], base["hmtx"]
    taken = set(base.getBestCmap())

    def add(part, glyph, prefix, done):
        name = prefix + glyph
        if name not in done:
            g = copy.deepcopy(part["glyf"][glyph])
            if g.isComposite():
                for comp in g.components:
                    comp.glyphName = add(part, comp.glyphName, prefix, done)
            done.add(name)
            order.append(name)
            glyf.glyphs[name] = g
            hmtx.metrics[name] = part["hmtx"].metrics[glyph]
        return name

    for key, wanted in (("mono", BOX), ("sym2", SYMBOLS), ("math", SYMBOLS)):
        src = TTFont(fetch(key, cache))
        have = src.getBestCmap()
        mine = [c for c in wanted if c in have and c not in taken]
        taken.update(mine)
        part = cut(fetch(key, cache), mine)
        done = set()
        for cp, glyph in sorted(part.getBestCmap().items()):
            name = add(part, glyph, key + ".", done)
            for table in base["cmap"].tables:
                if table.isUnicode() and (table.format == 12 or cp <= 0xFFFF):
                    table.cmap[cp] = name

    base.setGlyphOrder(order)
    glyf.glyphOrder = order
    base["maxp"].numGlyphs = len(order)
    for t in ("hdmx", "LTSH", "VDMX"):
        if t in base:
            del base[t]
    base.save(OUT)
    missing = [hex(c) for c in BOX + SYMBOLS if c not in taken]
    print(f"{OUT}: {len(order)} glyphs; not in any source: {missing or 'none'}")


if __name__ == "__main__":
    main()
