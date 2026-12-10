#!/usr/bin/env python3
"""Compare the machine code of two arm64 Mach-O executables, symbol by symbol.

    tools/compare_code.py before after        (both with symbols, e.g. PERRY_KEEP_SYMBOLS=1)

Functions are matched by name (Rust's crate hashes removed). An instruction that differs only in an address
(adrp/adr and the immediate of the add or load after it, a branch's target, a literal load) counts as relocated,
because data that moves by a few bytes changes those. Anything else is a real difference. Exit code 1 if there is one.
"""
import collections, re, subprocess, sys

LIMIT = 200    # names printed per list


def text(path):
    out = subprocess.run(["otool", "-l", path], capture_output=True, text=True, check=True).stdout
    m = re.search(r"sectname __text\n\s+segname __TEXT\n\s+addr (0x[0-9a-f]+)\n\s+size (0x[0-9a-f]+)\n\s+offset (\d+)", out)
    addr, size, off = int(m[1], 16), int(m[2], 16), int(m[3])
    with open(path, "rb") as f:
        f.seek(off)
        return addr, f.read(size)


def functions(path):
    addr, code = text(path)
    at = collections.defaultdict(list)
    for line in subprocess.run(["nm", "-n", path], capture_output=True, text=True).stdout.splitlines():
        p = line.split(None, 2)
        if len(p) == 3 and p[1] in "tT" and addr <= int(p[0], 16) < addr + len(code):
            at[int(p[0], 16)].append(p[2])
    starts = sorted(at) + [addr + len(code)]
    funcs = collections.defaultdict(list)
    for a, b in zip(starts, starts[1:]):
        funcs[clean(sorted(at[a])[0])].append((a, code[a - addr:b - addr]))
    return funcs, len(code), code


def called(funcs):
    """The function at each address, to compare what branches lead to."""
    return {a: name for name, list_ in funcs.items() for a, _ in list_}


def target(word, pc):
    d = word & 0x03FFFFFF
    return pc + 4 * (d - 0x04000000 if d & 0x02000000 else d)


def clean(name):
    name = re.sub(r"17h[0-9a-f]{16}E", "", name)                # legacy mangling
    name = re.sub(r"Cs[0-9A-Za-z]{10,12}_(?=\d)", "Cs_", name)      # v0 crate disambiguators
    if name.startswith("__R"):                                      # v0 back references are offsets into the name:
        name = re.sub(r"B[0-9A-Za-z]{0,2}_", "B_", name)            # they move with the length of a disambiguator
    return re.sub(r"\.llvm\.\d+$", "", name)


def relocated(x, y):
    """Whether two differing instruction words differ in an address only."""
    for mask, value, imm in (
        (0x1F000000, 0x10000000, 0x60FFFFE0),    # adr, adrp
        (0x7C000000, 0x14000000, 0x03FFFFFF),    # b, bl
        (0x7F800000, 0x11000000, 0x003FFC00),    # add immediate (the page offset)
        (0x3B000000, 0x39000000, 0x003FFC00),    # ldr/str, unsigned offset
        (0x3B000000, 0x18000000, 0x00FFFFE0),    # ldr literal
    ):
        if x & mask == value and y & mask == value and (x & ~imm) == (y & ~imm):
            return True
    return False


def main():
    (fa, na, ca), (fb, nb, cb) = functions(sys.argv[1]), functions(sys.argv[2])
    print(f"code section: {na} bytes before, {nb} after ({nb - na:+d}); byte for byte {'equal' if ca == cb else 'different'}")
    ta, tb = called(fa), called(fb)
    only_a, only_b = sorted(set(fa) - set(fb)), sorted(set(fb) - set(fa))
    same = reloc = insns = 0
    bad = []
    for name in fa.keys() & fb.keys():
        la, lb = fa[name], fb[name]
        if len(la) != len(lb):
            bad.append((name, f"{len(la)} copies before, {len(lb)} after"))
            continue
        # copies of one name (generics in several units) may come in another order
        rest = list(lb)
        for pa, a in la:
            best = None
            for k, (pb, b) in enumerate(rest):
                if len(a) != len(b):
                    continue
                real = moved = 0
                for i in range(0, len(a) - 3, 4):
                    x, y = int.from_bytes(a[i:i + 4], "little"), int.from_bytes(b[i:i + 4], "little")
                    if x != y:
                        ok = relocated(x, y)
                        if ok and x & 0x7C000000 == 0x14000000:     # b, bl: to the same function?
                            ok = ta.get(target(x, pa + i)) == tb.get(target(y, pb + i))
                        if ok:
                            moved += 1
                        else:
                            real += 1
                if best is None or real < best[0]:
                    best = (real, moved, k)
                if real == 0:
                    break
            if best is None:
                bad.append((name, f"size {len(a)} before, {[len(b) for _, b in rest]} after"))
                continue
            rest.pop(best[2])
            if best[0]:
                bad.append((name, f"{best[0]} of {len(a) // 4} instructions differ"))
            elif best[1]:
                reloc += 1
                insns += best[1]
            else:
                same += 1
    print(f"functions: {same} byte-identical, {reloc} identical but for {insns} addresses, {len(bad)} different, "
          f"{len(only_a)} only before, {len(only_b)} only after")
    for title, rows in (("different", [f"{n}: {w}" for n, w in sorted(bad)]), ("only before", only_a), ("only after", only_b)):
        for r in rows[:LIMIT]:
            print(f"  {title}: {r[:220]}")
        if len(rows) > LIMIT:
            print(f"  ... {len(rows) - LIMIT} more")
    sys.exit(1 if bad or only_a or only_b else 0)


if __name__ == "__main__":
    main()
