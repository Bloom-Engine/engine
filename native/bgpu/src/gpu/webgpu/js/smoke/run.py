#!/usr/bin/env python3
"""Builds the smoke module and runs it against ../bloom_gpu.js in headless Chrome. Exit 0: the picture came back right,
with no WebGPU validation error and no object left in the table."""
import functools, http.server, json, shutil, socket, subprocess, sys, tempfile, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[6]))
from tools.ci import web_smoke  # noqa: E402

PAGE = """<!doctype html><meta charset="utf-8"><body><canvas id="c" width="64" height="48"></canvas><script type="module">
import { createBloomGpu } from "./bloom_gpu.js";
const out = {};
try {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
  const gpu = createBloomGpu(device, document.getElementById("c"));
  const { instance } = await WebAssembly.instantiateStreaming(fetch("./smoke.wasm"), { bloom_gpu: gpu.imports });
  gpu.setExports(instance.exports);
  instance.exports.start();
  instance.exports.start_compute();
  out.canvas_width = instance.exports.show();
  // The canvas as the page will show it, read through a 2D canvas in the same task: its texture is gone after.
  const copy = document.createElement("canvas");
  copy.width = 64; copy.height = 48;
  const c2d = copy.getContext("2d");
  c2d.drawImage(document.getElementById("c"), 0, 0);
  out.canvas = Array.from(c2d.getImageData(32, 24, 1, 1).data);
  await device.queue.onSubmittedWorkDone();
  const pending = () => instance.exports.result() === 0 || instance.exports.compute_result() === 0;
  for (let n = 0; n < 200 && pending(); n++) await new Promise((r) => setTimeout(r, 10));
  out.compute = instance.exports.compute_result();
  out.result = instance.exports.result();
  out.inside = (instance.exports.pixel(8, 56) >>> 0).toString(16);
  out.outside = (instance.exports.pixel(56, 8) >>> 0).toString(16);
  out.live = gpu.live();
  out.errors = errors;
} catch (e) { out.error = String(e && e.stack || e); }
globalThis.__result = out; document.title = "done";
</script>
"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def main():
    subprocess.run(["cargo", "build", "--release", "--target", "wasm32-unknown-unknown"], cwd=HERE, check=True)
    site = HERE / "site"
    site.mkdir(exist_ok=True)
    shutil.copy(HERE / "target/wasm32-unknown-unknown/release/bloom_gpu_js_smoke.wasm", site / "smoke.wasm")
    shutil.copy(HERE.parent / "bloom_gpu.js", site)
    (site / "index.html").write_text(PAGE)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    url = f"http://127.0.0.1:{server.server_address[1]}/index.html"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        chrome = subprocess.Popen([web_smoke.browser_path(None), "--headless=new", "--disable-features=MacAppCodeSignClone", "--no-sandbox", "--enable-unsafe-webgpu", "--ignore-gpu-blocklist",
                                   "--remote-allow-origins=*", f"--remote-debugging-port={port}", f"--user-data-dir={profile}", url],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            devtools = web_smoke.DevTools(web_smoke.devtools_target(port, url, time.monotonic() + 30), 60)
            end = time.monotonic() + 60
            while time.monotonic() < end and web_smoke.evaluated_value(devtools, "document.title") != "done":
                time.sleep(0.2)
            r = json.loads(web_smoke.evaluated_value(devtools, "JSON.stringify(globalThis.__result || {error:'no result'})"))
        finally:
            chrome.terminate()
            chrome.wait(timeout=10)
    print(json.dumps(r))
    good = (r.get("result") == 1 and r.get("compute") == 1 and r.get("canvas") == [32, 112, 223, 255] and r.get("canvas_width") == 64
            and not r.get("errors") and r.get("live") == 0)
    print("PASS" if good else "FAIL")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
