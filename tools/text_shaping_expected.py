#!/usr/bin/env python3
"""Writes native/shared/tests/fonts/shaping_expected.txt: how HarfBuzz shapes the lines that the tests of
native/shared/src/text_shaping.rs check rustybuzz against. Needs hb-shape (HarfBuzz) on the PATH.

    python3 tools/text_shaping_expected.py

A line is given in pieces of one direction and script, in the order they stand on the screen: cutting it
is the engine's part, not HarfBuzz's, so it is done by hand here."""
import json
import os
import subprocess
import unicodedata

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "native", "shared")
BUILT_IN = os.path.join(ROOT, "assets", "NotoSans-Regular.ttf")
RTL, LTR = "rtl", "ltr"
# font, the line as it is written, its pieces on the screen from left to right
LINES = [
    ("Thai", "ที่นี่น้ำใส ปู่กับปี่ กำลังเดินทาง", None),
    ("Thai", "ซื้อชุดเกราะ ป้องกัน", None),
    ("Lao", "ຍິນດີຕ້ອນຮັບ ນ້ຳ", None),
    ("Khmer", "សូមស្វាគមន៍ ខ្មែរ", None),
    ("Devanagari", "क्षत्रिय हिन्दी में स्वागत है", None),
    ("Devanagari", "क्भिं र्कि", None),
    ("Hebrew", "שָׁלוֹם עוֹלָם", [("שָׁלוֹם עוֹלָם", RTL)]),
    ("Arabic", "مرحبا بالعالم", [("مرحبا بالعالم", RTL)]),
    ("Arabic", "العملات: 120 من 350", [("350", LTR), (" من ", RTL), ("120", LTR), ("العملات: ", RTL)]),
    ("built-in", unicodedata.normalize("NFD", "Tiếng Việt: Nhiệm vụ đã hoàn thành"), None),
    ("built-in", "Tiếng Việt: Nhiệm vụ đã hoàn thành", None),
]
# Where rustybuzz 0.14 rightly differs. It follows an older HarfBuzz, which put vav + holam and
# shin + shin dot into the font's composed letters (126, 101); HarfBuzz 15.2 keeps letter and mark apart.
# It looks the same, but for a kerning of 10 units on the second vav, which the composed letter lacks.
OLDER = {
    "שָׁלוֹם עוֹלָם": "23+684@0,0 79+0@104,0 55+522@0,0 126+301@0,0 10+593@0,0 106+270@0,0 23+684@0,0 126+301@0,0 "
    "55+522@0,0 79+0@227,0 101+730@0,0",
}


def font_path(name):
    return BUILT_IN if name == "built-in" else os.path.join(ROOT, "tests", "fonts", f"NotoSans{name}-Regular.ttf")


def shaped(font, text, direction):
    out = subprocess.run(
        ["hb-shape", "--output-format=json", "--no-glyph-names", f"--direction={direction}", font_path(font), text],
        capture_output=True, text=True, check=True).stdout
    return [f"{g['g']}+{g['ax']}@{g['dx']},{g['dy']}" for g in json.loads(out)]


def main():
    version = subprocess.run(["hb-shape", "--version"], capture_output=True, text=True, check=True).stdout.split("\n")[0]
    rows = [f"# {version}, by tools/text_shaping_expected.py. font | line | glyph+advance@x,y from left to right"]
    for font, line, pieces in LINES:
        glyphs = [g for text, direction in pieces or [(line, LTR)] for g in shaped(font, text, direction)]
        if line in OLDER:
            rows.append("# as rustybuzz 0.14 has it, see OLDER in the script; HarfBuzz: " + " ".join(glyphs))
        rows.append(f"{font}|{line}|{OLDER.get(line) or ' '.join(glyphs)}")
    with open(os.path.join(ROOT, "tests", "fonts", "shaping_expected.txt"), "w", encoding="utf-8") as file:
        file.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
