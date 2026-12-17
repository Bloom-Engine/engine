# Third-party notices

The engine is under the MIT licence (LICENSE). The data below comes from others and is compiled
into every build of the engine. **A game that ships the engine must pass this notice on**: show or
include the section below and the text of the licence it names, for example on the game's credits or
licences screen or as files beside the game.

(Libraries the engine is built with carry their own licences in their own packages and under
`native/third_party`; this file does not list them.)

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
