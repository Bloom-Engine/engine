#!/usr/bin/env python3
"""Makes native/shared/assets/thai_words.bin, the Thai word list the line breaker reads
(native/shared/src/text_thai.rs, issue #680), from ICU's thaidict.txt.

    python3 tools/thai_words.py <thaidict.txt> [out]

The source: https://github.com/unicode-org/icu, commit 929cf40ecbf464bb133113995185c7353f2e106d,
icu4c/source/data/brkitr/dictionaries/thaidict.txt (SHA-256 3166abde40c0f44a…4274), under the Unicode
License v3 (licenses/icu/LICENSE, THIRD_PARTY_NOTICES.md).

Every word is in the Thai block (U+0E00 to U+0E7F); one that is not would be left out. The file:
"BTW1", the word count (u32, little-endian), then the words sorted by their bytes, each as the
length of the part it shares with the word before (u8), the length of the rest (u8) and the rest, a
character a byte: its code point minus U+0E00, plus 1.
"""
import struct
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "native/shared/assets/thai_words.bin"


def encode(word):
    return bytes(ord(c) - 0x0E00 + 1 for c in word)


def words_of(text):
    out = set()
    for line in text.splitlines():
        word = line.lstrip("\ufeff").strip()
        if word and not word.startswith("#") and all(0x0E00 <= ord(c) <= 0x0E7F for c in word):
            out.add(encode(word))
    return sorted(out)


def pack(words):
    data, before = bytearray(b"BTW1" + struct.pack("<I", len(words))), b""
    for word in words:
        shared = 0
        while shared < min(len(word), len(before), 255) and word[shared] == before[shared]:
            shared += 1
        rest = word[shared:]
        assert len(rest) < 256, word
        data += bytes([shared, len(rest)]) + rest
        before = word
    return bytes(data)


def unpack(data):
    assert data[:4] == b"BTW1"
    (count,), at, words, before = struct.unpack_from("<I", data, 4), 8, [], b""
    for _ in range(count):
        shared, rest = data[at], data[at + 1]
        word = before[:shared] + data[at + 2:at + 2 + rest]
        words.append(word)
        before, at = word, at + 2 + rest
    assert at == len(data)
    return words


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    words = words_of(Path(sys.argv[1]).read_text(encoding="utf-8"))
    data = pack(words)
    assert unpack(data) == words
    out = Path(sys.argv[2]) if len(sys.argv) == 3 else OUT
    out.write_bytes(data)
    print(f"thai_words: {len(words)} words, {len(data)} bytes -> {out}")


if __name__ == "__main__":
    main()
