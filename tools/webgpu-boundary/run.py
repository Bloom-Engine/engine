#!/usr/bin/env python3
"""What the boundary between wasm and JavaScript costs for WebGPU commands, three ways (README.md).

    run.py            builds the module, runs the page in headless Chrome, prints the table
    run.py serve      builds it and serves the page on http://localhost:8377/ for another browser; the page shows
                      its own table and a line to copy. WebGPU needs https or localhost: for a phone on a cable,
                      `adb reverse tcp:8377 tcp:8377` and open the same address there."""
import functools, http.server, json, shutil, socket, statistics, subprocess, sys, tempfile, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from tools.ci import web_smoke  # noqa: E402


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def build():
    subprocess.run(["cargo", "build", "--release", "--target", "wasm32-unknown-unknown"], cwd=HERE, check=True)
    shutil.copy(HERE / "target/wasm32-unknown-unknown/release/webgpu_boundary.wasm", HERE / "site")


def main():
    build()
    handler = functools.partial(Quiet, directory=str(HERE / "site"))
    if sys.argv[1:] == ["serve"]:
        print("http://localhost:8377/  (Ctrl-C ends it)")
        return http.server.ThreadingHTTPServer(("127.0.0.1", 8377), handler).serve_forever()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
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
            devtools = web_smoke.DevTools(web_smoke.devtools_target(port, url, time.monotonic() + 30), 300)
            end = time.monotonic() + 280
            while time.monotonic() < end and web_smoke.evaluated_value(devtools, "document.title") != "done":
                time.sleep(0.5)
            r = json.loads(web_smoke.evaluated_value(devtools, "JSON.stringify(globalThis.__result || {error:'no result'})"))
        finally:
            chrome.terminate()
            chrome.wait(timeout=10)
    print("adapter:", r.get("adapter"), "| validation:", r.get("validation"), "| error:", r.get("error"))
    for name, row in r.get("scenes", {}).items():
        c, m = row["crossings"], row["ms"]
        q = lambda v: f"{statistics.median(v) * 1000:7.1f} us ({sorted(v)[3] * 1000:.1f} to {sorted(v)[26] * 1000:.1f})"
        print(f"{name:13} crossings: calls {c['by_calls']:6} fields {c['by_fields']:6} buffer {c['by_buffer']} | calls {q(m['by_calls'])} | fields {q(m['by_fields'])} | buffer {q(m['by_buffer'])}")


if __name__ == "__main__":
    main()
