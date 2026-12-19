# Third-party notices

The engine is under the MIT licence (LICENSE). It embeds data from others as described below.
**A game that ships the engine must pass this notice on.** Include the applicable sections and
the text of each licence they name, for example on the game's credits or licences screen or as
files beside the game.

(Libraries the engine is built with carry their own licences in their own packages and under
`native/third_party`; this file does not list them.)

## Noto Sans Regular 2.015, with symbols from Noto Sans Mono, Noto Sans Symbols 2 and Noto Sans Math

- Copyright 2022 The Noto Project Authors (https://github.com/notofonts/latin-greek-cyrillic, https://github.com/notofonts/symbols, https://github.com/notofonts/math)
- Sources: Noto Sans 2.015 and Noto Sans Mono 2.015 (https://github.com/notofonts/latin-greek-cyrillic/releases), Noto Sans Symbols 2 2.008 (https://github.com/notofonts/symbols/releases), Noto Sans Math 3.000 (https://github.com/notofonts/math/releases).
- Licence: SIL Open Font License 1.1 (OFL), included in `native/shared/assets/OFL-NotoSans.txt`.
- Used in: `native/shared/assets/NotoSans-Regular.ttf`, the shared renderer's default font.
- Modified: yes. Noto Sans Regular (unhinted) with box drawing and block elements (U+2500-259F) from Noto Sans Mono, and arrows, math operators, geometric shapes, card suits and music notes from Noto Sans Math and Noto Sans Symbols 2, merged by `tools/default_font.py` from pinned, hash-checked release files.

## Sheen table of "Practical Multiple-Scattering Sheen Using Linearly Transformed Cosines"

- Authors: Tizian Zeltner, Brent Burley, Matt Jen-Yuan Chiang (SIGGRAPH 2022 talk)
- Source: https://github.com/tizian/ltc-sheen, commit 92624114a8ffc433389256f79a10332e54ba17f6,
  `fitting/python/data/ltc_table_sheen_volume.cpp`
- Licence: Apache License, Version 2.0; its text is in `licenses/ltc-sheen/LICENSE`, copied from the
  source. The source has no NOTICE file, and its licence file leaves the copyright line's template
  unfilled, so there is no copyright line to reproduce.
- Used in: `native/shared/src/renderer/fabric_fuzz_fit.rs`, the default fuzz lobe of the fabric layer.
- Modified: yes. The table's 32 by 32 entries are sampled between entries at ten roughnesses and
  eight view cosines and rounded to five decimals; entries that reflect under 0.0001 are replaced by a
  cosine lobe that reflects nothing.

## ICU's Thai word list (`thaidict.txt`)

- Copyright © 1991-2026 Unicode, Inc.; the file also names International Business Machines
  Corporation, Apple Inc., and others.
- Source: https://github.com/unicode-org/icu, commit 929cf40ecbf464bb133113995185c7353f2e106d,
  `icu4c/source/data/brkitr/dictionaries/thaidict.txt`
- Licence: Unicode License v3; its text is in `licenses/icu/LICENSE`, copied from the source.
- Used in: `native/shared/assets/thai_words.bin`, read by `native/shared/src/text_thai.rs` to break
  Thai lines between words. Only in builds with the `thai-words` feature, which is on by default; a
  game built without it need not pass this section on.
- Modified: yes. `tools/thai_words.py` keeps all 26,383 words, drops the comment lines, and stores
  the words sorted in its own compact form.
