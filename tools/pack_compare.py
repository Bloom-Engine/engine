#!/usr/bin/env python3
"""Compare two packs of cooked shaders (native/bgpu/src/gpu/cooked.rs, `BLPACK02`).

    python3 tools/pack_compare.py <a.pack> <b.pack>

Exit 0 and "packs: identical (<sha256>)" when the bytes are the same. Otherwise the parts that
differ: the text, the backend's section, the cooker's version, the variants, the modules (by entry
point name and bytes) and their keys. A key is a hash of the request and of the cooker's version,
so a new cooker version changes every key and nothing else: "only the cooker's version and the
keys differ" says the modules themselves are the same bytes, exit 3. Exit 1 when anything else
differs.
"""
import hashlib
import struct
import sys
from collections import Counter


def parse(path):
    data = open(path, "rb").read()
    at = 0

    def take(n):
        nonlocal at
        if at + n > len(data):
            raise ValueError(f"{path}: cut short")
        part = data[at:at + n]
        at += n
        return part

    def u32():
        return struct.unpack("<I", take(4))[0]

    def text():
        return take(u32())

    if take(8) != b"BLPACK02":
        raise ValueError(f"{path}: not a pack")
    about = text().decode("utf-8", "replace")
    sections = u32()
    if sections != 1:
        raise ValueError(f"{path}: {sections} sections, this script reads one")
    tag = take(4)
    cooker = text()
    variants = [text().decode() for _ in range(u32())]
    modules = []
    for _ in range(u32()):
        key = take(16)
        name_len, payload_len = u32(), u32()
        name = take(name_len).decode()
        payload = take(payload_len)
        modules.append((key, name, payload))
    take(16)
    if at != len(data):
        raise ValueError(f"{path}: {len(data) - at} bytes after the end")
    return data, about, tag, cooker, variants, modules


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    a, b = (parse(p) for p in sys.argv[1:3])
    if a[0] == b[0]:
        print(f"packs: identical ({hashlib.sha256(a[0]).hexdigest()})")
        return 0
    differ = []
    for index, label in ((1, "text"), (2, "backend"), (3, "cooker's version"), (4, "variants")):
        if a[index] != b[index]:
            differ.append(label)
            print(f"{label}: {a[index]!r}\n   vs {b[index]!r}")
    bodies = [Counter((name, hashlib.sha256(payload).hexdigest()) for _, name, payload in m[5])
              for m in (a, b)]
    if bodies[0] != bodies[1]:
        differ.append("modules")
        print(f"modules: {sum((bodies[0] - bodies[1]).values())} only in the first, "
              f"{sum((bodies[1] - bodies[0]).values())} only in the second")
    keys = [[key for key, _, _ in m[5]] for m in (a, b)]
    if keys[0] != keys[1]:
        differ.append("keys")
    print(f"packs differ: {', '.join(differ)}")
    if set(differ) <= {"cooker's version", "keys"}:
        print("only the cooker's version and the keys differ: the modules are the same bytes")
        return 3
    return 1


if __name__ == "__main__":
    sys.exit(main())
