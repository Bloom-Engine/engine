#!/usr/bin/env python3
"""What a frame costs the CPU in a browser: the smoke check's 3D scene on a requestAnimationFrame loop.

    python3 tools/web_cost.py <package folder> [frames] [--count] [--adb] [--canvas=WxH]

The package is wasm-pack's output for native/web (after native/web/use_bloom_gpu.py when it was built
with `--features webgpu-backend`). Prints one line of JSON: milliseconds of CPU from bloom_begin_drawing
to the return of bloom_end_drawing, per frame, and with --count the calls from wasm into JavaScript per
frame (counting slows the calls: take the milliseconds from a run without it). Nothing is read back.
Headless Chrome; the page is cross-origin isolated so that the clock has 5 microsecond steps.

--adb: Chrome on the Android phone attached over adb instead, unlocked and with its screen on. Nothing
is installed or written there: the phone reaches this computer's server through `adb reverse`, a tab is
opened in its Chrome, read through Chrome's own debugging socket, and closed again.
--canvas=WxH: the canvas in CSS pixels instead of the whole window (a phone's full screen at this
scene's quality does not fit in its memory).
"""
import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "ci"))
import web_smoke  # noqa: E402

HOOK = """<script>
globalThis.__cost = { ms: [], calls: [], crossings: 0 };
if (new URLSearchParams(location.search).has("count")) {
  const counted = (imports) => {
    for (const [module, items] of Object.entries(imports)) {
      const wrapped = {};
      for (const [name, item] of Object.entries(items)) wrapped[name] = typeof item === "function" ? (...a) => (globalThis.__cost.crossings++, item(...a)) : item;
      imports[module] = wrapped;
    }
    return imports;
  };
  for (const name of ["instantiate", "instantiateStreaming"]) {
    const real = WebAssembly[name];
    WebAssembly[name] = (source, imports) => real(source, counted(imports));
  }
}
</script>
<script type="module">"""


def page(canvas=None):
    html = web_smoke.SMOKE_HTML
    if canvas:
        whole = "#bloom-canvas { position:fixed; inset:0; width:100%; height:100%; display:block }"
        if html.count(whole) != 1:
            sys.exit("tools/ci/web_smoke.py's page changed: web_cost.py no longer fits it")
        width, height = canvas.split("x")
        html = html.replace(whole, f"#bloom-canvas {{ position:fixed; left:0; top:0; width:{int(width)}px; height:{int(height)}px; display:block }}")
    begin = "    bloom.bloom_begin_drawing();\n    bloom.bloom_clear_background(23, 34, 55, 255);"
    end = "    bloom.bloom_end_drawing();\n    await new Promise((resolve) => requestAnimationFrame(resolve));\n    await device.queue.onSubmittedWorkDone();"
    for piece in (begin, end, '<script type="module">'):
        if html.count(piece) != 1:
            sys.exit("tools/ci/web_smoke.py's page changed: web_cost.py no longer fits it")
    html = html.replace(begin, "    const __from = performance.now(), __calls = globalThis.__cost.crossings;\n" + begin)
    html = html.replace(end, "    bloom.bloom_end_drawing();\n    globalThis.__cost.ms.push(performance.now() - __from);\n"
                        "    globalThis.__cost.calls.push(globalThis.__cost.crossings - __calls);\n"
                        "    await new Promise((resolve) => requestAnimationFrame(resolve));")
    return html.replace('<script type="module">', HOOK)


class Isolated(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def log_message(self, *a):
        pass


def main():
    canvas = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--canvas=")), None)
    arguments = [a for a in sys.argv[1:] if a not in ("--count", "--adb") and not a.startswith("--canvas=")]
    count, phone = "--count" in sys.argv[1:], "--adb" in sys.argv[1:]
    package, frames = Path(arguments[0]), int(arguments[1]) if len(arguments) > 1 else 300
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        site = Path(work) / "site"
        site.mkdir()
        shutil.copytree(package, site / "pkg")
        for name in ("native/web/bloom_glue.js", "native/web/jolt_bridge.js", "examples/renderer-test/assets/DamagedHelmet.glb"):
            shutil.copy2(ROOT / name, site)
        (site / "index.html").write_text(page(canvas))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Isolated, directory=str(site)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/index.html" + ("?count" if count else "")
        port = web_smoke.free_local_port()
        adb = lambda *a: subprocess.run(["adb", *a], check=True, capture_output=True, text=True).stdout
        process = None
        if phone:
            adb("reverse", f"tcp:{server.server_port}", f"tcp:{server.server_port}")
            adb("forward", f"tcp:{port}", "localabstract:chrome_devtools_remote")
            adb("shell", "am", "start", "-a", "android.intent.action.VIEW", "-d", url, "com.android.chrome")
        else:
            chrome = os.environ.get("BLOOM_CHROME") or web_smoke.browser_path(None)
            process = subprocess.Popen([chrome, "--headless=new", "--disable-features=MacAppCodeSignClone", "--no-sandbox", "--enable-unsafe-webgpu", "--ignore-gpu-blocklist",
                                        "--window-size=640,360", "--remote-allow-origins=*", f"--remote-debugging-port={port}",
                                        f"--user-data-dir={work}/profile", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        target = None
        try:
            target = web_smoke.devtools_target(port, url, time.monotonic() + 30)
            if target is None:
                sys.exit("no tab with the page: is the phone unlocked and Chrome past its first-run screens?" if phone else "Chrome did not open the page")
            devtools = web_smoke.DevTools(target, 300.0, origin=not phone)
            value = lambda expression: web_smoke.evaluated_value(devtools, expression)
            end = time.monotonic() + 90
            def up():
                try:  # the page may still be loading: it has nothing to evaluate in yet
                    return value("document.documentElement.dataset.bloomSmoke || ''") == "pass"
                except RuntimeError:
                    return False

            while not up():
                if time.monotonic() > end:
                    sys.exit("the page did not come up: " + str(value("document.getElementById('loading').textContent")))
                time.sleep(0.2)
            value("window.__bloomSmokePrepareTsr(1.0, 60, true)")
            value("(globalThis.__cost.ms.length = 0, globalThis.__cost.calls.length = 0)")
            value(f"(async () => {{ for (let i = 0; i < {frames}; i++) await window.__bloomSmokeRenderTsrFrame(-0.042 + 0.0005 * i); return 0; }})()")
            cost = json.loads(value("JSON.stringify(globalThis.__cost)"))
            done = value("window.__bloomSmokeFinishTsr().then((r) => JSON.stringify(r.validationError))")
            ms, calls = sorted(cost["ms"]), sorted(cost["calls"])
            middle = lambda v: v[len(v) // 2]
            print(json.dumps({
                "browser": value("navigator.userAgent.match(/Chrome\\/[0-9.]+( Mobile)?/)?.[0]"), "adapter": value("(async () => { const a = await navigator.gpu.requestAdapter(); return [a.info.vendor, a.info.architecture].join(' '); })()"),
                "own_backend": "bloomOwnGpu" in (package / "bloom_web.js").read_text(), "frames": len(ms), "isolated": value("crossOriginIsolated"),
                "canvas": value("[document.getElementById('bloom-canvas').width, document.getElementById('bloom-canvas').height]"),
                "ms_mean": round(sum(ms) / len(ms), 4), "ms_median": round(middle(ms), 4), "ms_p10": round(ms[len(ms) // 10], 4),
                "ms_p90": round(ms[len(ms) * 9 // 10], 4),
                "calls_median": middle(calls) if count else None, "calls_mean": round(sum(calls) / len(calls), 1) if count else None,
                "validation_error": json.loads(done),
            }))
        finally:
            if phone:
                # Every tab on this run's page, and no other: the port is this run's own. Checked,
                # because a tab left open on someone's phone keeps its memory.
                try:
                    for _ in range(5):
                        mine = [t for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5)) if t.get("url", "").startswith(url.split("?")[0])]
                        if not mine:
                            break
                        for t in mine:
                            urllib.request.urlopen(f"http://127.0.0.1:{port}/json/close/{t['id']}", timeout=5).read()
                        time.sleep(1)
                    else:
                        print("a tab of this run is still open on the phone", file=sys.stderr)
                except OSError as error:
                    print(f"could not close this run's tab on the phone: {error}", file=sys.stderr)
                adb("forward", "--remove", f"tcp:{port}")
                adb("reverse", "--remove", f"tcp:{server.server_port}")
            else:
                process.terminate()
                process.wait(timeout=10)
            server.shutdown()


if __name__ == "__main__":
    main()
