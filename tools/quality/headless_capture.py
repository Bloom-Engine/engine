#!/usr/bin/env python3
"""A headless macOS run without BLOOM_HEADLESS_PIXEL_EXACT must still write its capture.

The quality suite runs with BLOOM_HEADLESS_PIXEL_EXACT=1, which has always drawn offscreen. Plain
BLOOM_HEADLESS=1 (what games and agents use for batch captures) once drew into its hidden window's
surface instead, and Bloom's Metal surface hands no drawable to a window that is ordered out: every
frame was skipped and no screenshot was ever written, with the process still exiting 0. This kit
runs one quality example that way and fails if the capture is missing, is not the requested size
times one whole backing scale, or is a single colour.

  python3 tools/quality/headless_capture.py [--example examples/pbr-spheres] [--out DIR] [--timeout S]

Exit 0: the capture is there and drawn. 1: it is not (the regression). 2: the kit could not run.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIDTH, HEIGHT = 256, 192


def read_png(path: Path) -> tuple[int, int, int, bytes]:
    """Width, height, bytes per pixel and the unfiltered pixel rows of an 8-bit RGB or RGBA PNG."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    at, idat, header = 8, bytearray(), None
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        kind = data[at + 4 : at + 8]
        body = data[at + 8 : at + 8 + length]
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        at += 12 + length
    if header is None:
        raise ValueError("no IHDR")
    width, height, depth, colour, _, _, interlace = header
    if depth != 8 or colour not in (2, 6) or interlace != 0:
        raise ValueError(f"unexpected PNG format (depth {depth}, colour {colour}, interlace {interlace})")
    bpp = 3 if colour == 2 else 4
    stride = width * bpp
    raw = zlib.decompress(bytes(idat))
    rows, previous = bytearray(), bytearray(stride)
    for y in range(height):
        kind = raw[y * (stride + 1)]
        row = bytearray(raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)])
        for x in range(stride):
            a = row[x - bpp] if x >= bpp else 0
            b = previous[x]
            c = previous[x - bpp] if x >= bpp else 0
            if kind == 1:
                row[x] = (row[x] + a) & 255
            elif kind == 2:
                row[x] = (row[x] + b) & 255
            elif kind == 3:
                row[x] = (row[x] + (a + b) // 2) & 255
            elif kind == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                row[x] = (row[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows += row
        previous = row
    return width, height, bpp, bytes(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--example", default="examples/pbr-spheres")
    parser.add_argument("--out", default="tools/quality/out/ci-headless-capture")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    if sys.platform != "darwin":
        print("headless-capture: macOS only", file=sys.stderr)
        return 2
    example = (ROOT / args.example).resolve()
    out = (ROOT / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    built = subprocess.run(
        [sys.executable, str(ROOT / "tools/quality/build_example.py"), str(example)], cwd=example
    )
    if built.returncode != 0 or not (example / "main").is_file():
        print(f"headless-capture: could not build {example}", file=sys.stderr)
        return 2
    candidate, telemetry, intermediates = out / "capture.png", out / "telemetry.json", out / "intermediates"
    intermediates.mkdir(exist_ok=True)
    candidate.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("BLOOM_")}
    # BLOOM_HEADLESS without BLOOM_HEADLESS_PIXEL_EXACT: the path games take.
    env.update(
        {
            "BLOOM_HEADLESS": "1",
            "BLOOM_NO_FULLSCREEN": "1",
            "BLOOM_QUALITY": "1",
            "BLOOM_QUALITY_CASE": "headless-capture",
            "BLOOM_QUALITY_SEED": "0",
            "BLOOM_QUALITY_FIXED_TIMESTEP": "0.016666666667",
            "BLOOM_QUALITY_WARMUP_FRAMES": "8",
            "BLOOM_QUALITY_MEASURED_FRAMES": "4",
            "BLOOM_QUALITY_TELEMETRY": str(telemetry),
            "BLOOM_QUALITY_INTERMEDIATES": str(intermediates),
            "RUST_BACKTRACE": "1",
        }
    )
    argv = [
        "./main",
        "--camera", "0", "0", "7", "0", "0", "0", "45",
        "--res", str(WIDTH), str(HEIGHT),
        "--quality-preset", "3", "--render-scale", "1.0",
        "--quality-run", "8", "4", "0.016666666667",
        str(candidate), str(telemetry), str(intermediates),
    ]
    try:
        run = subprocess.run(argv, cwd=example, env=env, timeout=args.timeout,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except subprocess.TimeoutExpired:
        print(f"FAIL  headless run did not finish in {args.timeout:.0f} s", file=sys.stderr)
        return 1
    (out / "run.log").write_text(run.stdout)
    skipped = run.stdout.count("skipping frame")
    if run.returncode != 0:
        print(run.stdout[-4000:])
        print(f"FAIL  headless run exited {run.returncode}", file=sys.stderr)
        return 1
    if not candidate.is_file():
        print(run.stdout[-4000:])
        print(f"FAIL  BLOOM_HEADLESS=1 wrote no capture ({skipped} frame(s) skipped as occluded)",
              file=sys.stderr)
        return 1
    try:
        width, height, bpp, pixels = read_png(candidate)
    except (ValueError, zlib.error) as error:
        print(f"FAIL  capture is not a readable PNG: {error}", file=sys.stderr)
        return 1
    scale = width // WIDTH
    if scale < 1 or width != WIDTH * scale or height != HEIGHT * scale:
        print(f"FAIL  capture is {width}x{height}, not {WIDTH}x{HEIGHT} times one backing scale",
              file=sys.stderr)
        return 1
    first = pixels[:bpp]
    if all(pixels[i : i + bpp] == first for i in range(0, len(pixels), bpp * 97)):
        print(f"FAIL  capture {width}x{height} is a single colour {tuple(first)}", file=sys.stderr)
        return 1
    print(f"ok    BLOOM_HEADLESS=1 capture {width}x{height} (scale {scale}), "
          f"{skipped} frame(s) skipped as occluded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
