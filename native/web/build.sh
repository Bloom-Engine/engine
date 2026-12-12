#!/bin/bash
# Build Bloom Engine for Web
#
# Usage:
#   bloom-web [game.ts] [--output dist/]
#
# Steps:
#   1. Build bloom_web.wasm via wasm-pack
#   2. Compile game TypeScript via perry --target wasm (if provided)
#   3. Assemble output directory with all files needed to serve
#
# Prerequisites:
#   - wasm-pack: cargo install wasm-pack
#   - perry: ../../../perry/perry/target/release/perry (or in PATH)
#   - wasm-opt (optional): for binary size optimization

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ENGINE_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
CALLER_DIR="$(pwd)"
WEB_CRATE="$SCRIPT_DIR"
OUTPUT_DIR=""
GAME_FILE=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --output)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --output requires a directory"
        exit 2
      fi
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --output=*)
      OUTPUT_DIR="${1#*=}"
      shift
      ;;
    -h|--help)
      echo "Usage: bloom-web [game.ts] [--output dist/]"
      exit 0
      ;;
    -*)
      echo "ERROR: unknown option: $1"
      exit 2
      ;;
    *)
      if [ -n "$GAME_FILE" ]; then
        echo "ERROR: only one game entry file may be supplied"
        exit 2
      fi
      GAME_FILE="$1"
      shift
      ;;
  esac
done

if [ -z "$OUTPUT_DIR" ]; then
  OUTPUT_DIR="$CALLER_DIR/dist/web"
elif [ "${OUTPUT_DIR#/}" = "$OUTPUT_DIR" ]; then
  OUTPUT_DIR="$CALLER_DIR/$OUTPUT_DIR"
fi

# Resolve the game file to an absolute path NOW, while still in the caller's
# working directory — the build cd's into the web crate before compiling, so a
# relative path like `examples/pong/main.ts` would otherwise no longer resolve.
if [ -n "$GAME_FILE" ]; then
  if [ -f "$GAME_FILE" ]; then
    GAME_FILE="$(cd "$(dirname "$GAME_FILE")" && pwd)/$(basename "$GAME_FILE")"
  else
    echo "ERROR: game file not found: $GAME_FILE"
    exit 1
  fi
fi

echo "=== Bloom Web Build ==="
echo ""

# 1. Build Bloom WASM via wasm-pack
echo "[1/4] Building bloom_web.wasm..."
cd "$WEB_CRATE"
# BLOOM_WEB_FEATURES: extra cargo features for the engine, e.g. webgpu-backend (docs/webgpu-backend.md).
wasm-pack build --target web --out-dir pkg --no-typescript ${BLOOM_WEB_FEATURES:+-- --features "$BLOOM_WEB_FEATURES"} 2>&1 | tail -3
echo "  Output: $WEB_CRATE/pkg/"

python3 "$WEB_CRATE/use_bloom_gpu.py" "$WEB_CRATE/pkg"

# 2. Optimize WASM binary (if wasm-opt is available)
if command -v wasm-opt &> /dev/null; then
  echo "[2/4] Optimizing WASM with wasm-opt..."
  WASM_FILE="$WEB_CRATE/pkg/bloom_web_bg.wasm"
  ORIG_SIZE=$(wc -c < "$WASM_FILE")
  wasm-opt -Oz "$WASM_FILE" -o "$WASM_FILE.opt"
  mv "$WASM_FILE.opt" "$WASM_FILE"
  OPT_SIZE=$(wc -c < "$WASM_FILE")
  echo "  Optimized: $((ORIG_SIZE / 1024))KB → $((OPT_SIZE / 1024))KB"
else
  echo "[2/4] Skipping wasm-opt (not installed). Install with: cargo install wasm-opt"
fi

# 3. Compile game (if provided)
PERRY_HTML=""
if [ -n "$GAME_FILE" ] && [ -f "$GAME_FILE" ]; then
  echo "[3/4] Compiling game: $GAME_FILE"

  # Find perry compiler
  PERRY=""
  if command -v perry &> /dev/null; then
    PERRY="perry"
  elif [ -f "$ENGINE_DIR/../../perry/perry/target/release/perry" ]; then
    PERRY="$ENGINE_DIR/../../perry/perry/target/release/perry"
  else
    echo "  ERROR: perry compiler not found. Install it or add to PATH."
    exit 1
  fi

  # Perry emits a self-contained HTML carrying the game WASM (base64) plus its
  # full runtime bridge (the ~280 `rt`-namespace host functions + NaN-boxing +
  # closure dispatch). build.sh later splices the Bloom engine bootstrap into it.
  # Use a temp dir (portable across GNU/BSD mktemp) so cleanup is a single rm.
  PERRY_TMP="$(mktemp -d)"
  PERRY_HTML="$PERRY_TMP/game.html"
  $PERRY "$GAME_FILE" --target wasm -o "$PERRY_HTML"
  echo "  Game compiled to WASM ($PERRY_HTML)"
else
  echo "[3/4] No game file specified, skipping game compilation"
fi

# 4. Assemble output directory
echo "[4/4] Assembling output..."
mkdir -p "$OUTPUT_DIR"

# Copy Bloom WASM package
cp -r "$WEB_CRATE/pkg" "$OUTPUT_DIR/pkg"

# Engine bootstrap + Jolt bridge are needed by both the game and engine-only pages.
cp "$WEB_CRATE/bloom_glue.js" "$OUTPUT_DIR/bloom_glue.js"
cp "$WEB_CRATE/jolt_bridge.js" "$OUTPUT_DIR/jolt_bridge.js"

if [ -n "$PERRY_HTML" ]; then
  # Game build: splice the Bloom bootstrap into Perry's HTML and gate the game's
  # bootPerryWasm() call on engine readiness → dist/web/index.html.
  python3 "$WEB_CRATE/splice_game.py" "$PERRY_HTML" "$OUTPUT_DIR/index.html"
  rm -rf "$PERRY_TMP"
  echo "  Spliced game + engine into index.html"
else
  # No game: ship the engine-only standalone page.
  cp "$WEB_CRATE/index.html" "$OUTPUT_DIR/index.html"
  echo "  Copied engine-only index.html (no game compiled)"
fi

# Copy the game's assets/ folder: the one beside the entry file, or beside the folder that file is
# in (src/main.ts with assets/ at the project's top), or where the build was called from.
if [ -n "$GAME_FILE" ]; then
  GAME_DIR="$(dirname "$(realpath "$GAME_FILE")")"
  for ASSETS in "$GAME_DIR/assets" "$GAME_DIR/../assets" "$CALLER_DIR/assets"; do
    if [ -d "$ASSETS" ]; then
      rm -rf "$OUTPUT_DIR/assets"
      cp -r "$ASSETS" "$OUTPUT_DIR/assets"
      echo "  Copied assets/ directory ($ASSETS)"
      break
    fi
  done
fi

# The list of the asset files, which bloom_glue.js fetches before the game starts. Without it every
# load falls back to a blocking request, which a browser refuses in a page: no asset would load.
if [ -d "$OUTPUT_DIR/assets" ]; then
  python3 - "$OUTPUT_DIR" <<'MANIFEST'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
files = sorted(p.relative_to(out).as_posix() for p in (out / "assets").rglob("*") if p.is_file() and not p.name.startswith("."))
(out / "assets_manifest.json").write_text(json.dumps({"files": files}))
print(f"  Wrote assets_manifest.json ({len(files)} files)")
MANIFEST
fi

# Calculate total size
TOTAL_SIZE=$(du -sh "$OUTPUT_DIR" | cut -f1)
WASM_SIZE=$(wc -c < "$OUTPUT_DIR/pkg/bloom_web_bg.wasm" 2>/dev/null || echo "0")

echo ""
echo "=== Build Complete ==="
echo "  Output: $OUTPUT_DIR"
echo "  WASM size: $((WASM_SIZE / 1024))KB"
echo "  Total size: $TOTAL_SIZE"
echo ""
echo "To serve locally:"
echo "  cd $OUTPUT_DIR && python3 -m http.server 8080"
echo "  Open http://localhost:8080"
