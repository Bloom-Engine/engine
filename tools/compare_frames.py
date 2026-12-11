#!/usr/bin/env python3
"""Compare two folders of captured frames pixel for pixel.

    BLOOM_FRAME_DUMP_DIR=/tmp/a cargo test --release --test golden_render -- --test-threads=2
    ... change the engine ...
    BLOOM_FRAME_DUMP_DIR=/tmp/b cargo test --release --test golden_render -- --test-threads=2
    tools/compare_frames.py /tmp/a /tmp/b

Use at least two test threads: with one, libtest runs every test on the main
thread and the files lose their test names. Some scenes differ between two runs
of the same build (asynchronous GPU work); pass a second run of the first build
with --noise to separate those from real differences. Exit code 1 when a frame
that is stable within the first build differs, or a frame is missing.
"""
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image


def load(folder):
    return {p.name: np.asarray(Image.open(p).convert("RGBA")).astype(np.int16) for p in sorted(Path(folder).glob("*.png"))}


def diff(a, b):
    if a.shape != b.shape:
        return None
    d = np.abs(a - b)
    return int(d.max()), float(d.mean()), int((d.max(axis=2) > 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before"), ap.add_argument("after")
    ap.add_argument("--noise", action="append", default=[], help="another run of the 'before' build (repeatable)")
    args = ap.parse_args()
    a, b = load(args.before), load(args.after)
    if not a:
        sys.exit(f"no frames in {args.before}")
    unstable = {}
    for folder in args.noise:
        n = load(folder)
        for k in a:
            if k not in n or a[k].shape != n[k].shape or (a[k] != n[k]).any():
                unstable.setdefault(k, []).append(diff(a[k], n[k]) if k in n else None)
    missing = sorted(set(a) ^ set(b))
    same, bad, noisy = 0, [], []
    for k in sorted(set(a) & set(b)):
        if a[k].shape == b[k].shape and (a[k] == b[k]).all():
            same += 1
        elif k in unstable:
            noisy.append(k)
        else:
            bad.append(k)
    print(f"{len(a)} frames before, {len(b)} after; {same} bit-identical, {len(noisy)} differ but also differ "
          f"between runs of the same build, {len(bad)} differ, {len(missing)} missing on one side")
    for k in noisy:
        print(f"  unstable  {k}  (max, mean, pixels) {diff(a[k], b[k])}; same build {unstable[k]}")
    for k in bad:
        print(f"  DIFFERS   {k}  (max, mean, pixels) {diff(a[k], b[k])}")
    for k in missing:
        print(f"  MISSING   {k}")
    sys.exit(1 if bad or missing else 0)


main()
