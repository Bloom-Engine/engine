#!/usr/bin/env python3
"""Does Firefox on this machine give a WebGPU adapter at all? A diagnostic, outside Bloom.

    python3 tools/ci/firefox_adapter_probe.py --out target/ci/firefox-adapter-probe

The smoke on Bloom's own WebGPU backend has never passed in Firefox on the hosted macOS runner:
`requestAdapter()` gives nothing there, before any of Bloom's code draws (issue 600). This asks
the same of a page with no Bloom in it, in four Firefoxes: headless and with a window, each with
the smoke's preferences and with every preference that forces acceleration on. For each it prints
what `requestAdapter` gave for four sets of options, the WebGL renderer (whether anything is
accelerated at all), and what Firefox wrote to the page's console, where it says why it refuses.

It judges nothing: it exits 0 when every Firefox answered, whatever the answers, and 2 when one
did not answer (so the probe proved nothing about it). Lines for a job summary go to --summary.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from web_smoke import FIREFOX_PREFS, DevTools, free_local_port  # noqa: E402

FIREFOX = "/Applications/Firefox.app/Contents/MacOS/firefox"

# The page: no Bloom, no canvas. What `requestAdapter` gives for each set of options, and the
# WebGL renderer, as one promise the probe awaits.
PAGE = """<!doctype html>
<title>adapter probe</title>
<script>
const within = (promise, ms) => Promise.race([promise, new Promise((_, no) => setTimeout(() => no(new Error("no answer in " + ms + " ms")), ms))]);
async function ask(options) {
  if (!navigator.gpu) return { error: "navigator.gpu is " + typeof navigator.gpu };
  try {
    const adapter = await within(navigator.gpu.requestAdapter(options), 20000);
    if (!adapter) return { adapter: null };
    const info = adapter.info || {};
    return { adapter: { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description,
      fallback: adapter.isFallbackAdapter ?? info.isFallbackAdapter, features: adapter.features.size } };
  } catch (error) { return { error: String(error) }; }
}
function webgl() {
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    if (!gl) return "no webgl2 context";
    const names = gl.getExtension("WEBGL_debug_renderer_info");
    return names ? gl.getParameter(names.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  } catch (error) { return String(error); }
}
globalThis.__probe = (async () => ({
  agent: navigator.userAgent, secure: isSecureContext, gpu: typeof navigator.gpu, webgl: webgl(),
  asked: { "{}": await ask({}), "low-power": await ask({ powerPreference: "low-power" }),
    "high-performance": await ask({ powerPreference: "high-performance" }), "fallback": await ask({ forceFallbackAdapter: true }) },
}))();
</script>
"""

# Every preference known to force acceleration or WebGPU on, whatever the blocklist says. One
# Firefox does not know is ignored by it.
FORCED_PREFS = """
user_pref("gfx.webrender.all", true);
user_pref("gfx.webrender.software", false);
user_pref("layers.acceleration.force-enabled", true);
user_pref("layers.gpu-process.enabled", true);
user_pref("layers.gpu-process.force-enabled", true);
user_pref("webgl.force-enabled", true);
user_pref("gfx.blocklist.all", -1);
user_pref("dom.webgpu.wgpu-backend", "metal");
user_pref("dom.webgpu.allow-software-adapter", true);
"""

# The four Firefoxes: (name, headless, preferences added to the smoke's).
FIREFOXES = [
    ("headless, the smoke's preferences", True, ""),
    ("with a window, the smoke's preferences", False, ""),
    ("headless, acceleration forced", True, FORCED_PREFS),
    ("with a window, acceleration forced", False, FORCED_PREFS),
]


class Page(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: object) -> None:
        pass


class Session(DevTools):
    """WebDriver BiDi, keeping what the page's console got (`log.entryAdded`)."""

    def __init__(self, port: int, timeout: float):
        super().__init__(f"ws://127.0.0.1:{port}/session", timeout, origin=False)
        self.console: list[str] = []

    def receive_json(self) -> dict[str, Any]:
        message = super().receive_json()
        if message.get("method") == "log.entryAdded":
            entry = message.get("params", {})
            self.console.append(f"{entry.get('level', '?')}: {entry.get('text', '')}"[:400])
        return message

    def result(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        return self.call(method, params)


def probe(name: str, headless: bool, prefs: str, url: str, out: Path, timeout: float) -> dict[str, Any]:
    """One Firefox: what the page said, or why nothing was said."""
    report: dict[str, Any] = {"firefox": name}
    port = free_local_port()
    with tempfile.TemporaryDirectory(prefix="firefox-adapter-probe-") as profile:
        Path(profile, "user.js").write_text(FIREFOX_PREFS + prefs, encoding="utf-8")
        command = [FIREFOX, "--no-remote", f"--profile={profile}", f"--remote-debugging-port={port}"]
        command += ["--headless"] if headless else []
        command += ["--window-size=320,240"]
        slug = "".join(c if c.isalnum() else "-" for c in name)
        report["handed over"] = False
        with (out / f"{slug}.stderr.log").open("wb") as stderr:
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=stderr)
            session = None
            try:
                deadline = time.monotonic() + timeout
                # Not given up when the process ends: on macOS the first start with a new profile
                # may hand over to another process, which listens on the same port.
                while session is None and time.monotonic() < deadline:
                    try:
                        session = Session(port, timeout)
                    except OSError:
                        time.sleep(0.25)
                if session is None:
                    report["nothing"] = f"WebDriver BiDi did not answer in {timeout:.0f} s"
                    return report
                report["handed over"] = process.poll() is not None
                session.result("session.new", {"capabilities": {}})
                session.result("session.subscribe", {"events": ["log.entryAdded"]})
                contexts = session.result("browsingContext.getTree", {}).get("contexts") or []
                if not contexts:
                    report["nothing"] = "Firefox has no browsing context"
                    return report
                context = contexts[0]["context"]
                session.result("browsingContext.navigate", {"context": context, "url": url, "wait": "complete"})
                answer = session.result(
                    "script.evaluate",
                    {
                        "expression": "(async () => JSON.stringify(await globalThis.__probe))()",
                        "target": {"context": context},
                        "awaitPromise": True,
                        "resultOwnership": "none",
                    },
                )
                value = answer.get("result", {})
                if answer.get("type") == "exception" or value.get("type") != "string":
                    report["nothing"] = f"the page gave no answer: {json.dumps(answer)[:300]}"
                else:
                    report["page"] = json.loads(value["value"])
                # A turn of the loop, so a console line written after the answer still arrives.
                session.result("browsingContext.getTree", {})
                report["console"] = session.console
            except (OSError, RuntimeError, ConnectionError, ValueError) as error:
                report["nothing"] = f"{type(error).__name__}: {error}"[:300]
            finally:
                if session is not None:
                    try:
                        session.result("browser.close", {})
                    except (OSError, RuntimeError, ConnectionError, ValueError):
                        pass
                    session.close()
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                # A Firefox the first one handed over to is not this process's child: by its
                # profile, which no other Firefox has.
                subprocess.run(["pkill", "-f", profile], check=False)
                time.sleep(1)
                written = Path(profile, "prefs.js")
                lines = written.read_text(errors="replace").splitlines() if written.is_file() else []
                report["prefs"] = [line for line in lines if "webgpu" in line or "gpu-process" in line or "webrender" in line]
    return report


def lines_of(report: dict[str, Any]) -> list[str]:
    name = report["firefox"]
    if "nothing" in report:
        return [f"- {name}: PROBE PROVED NOTHING: {report['nothing']}"]
    page = report["page"]
    given = []
    for options, answer in page["asked"].items():
        if answer.get("adapter"):
            adapter = answer["adapter"]
            what = ", ".join(str(adapter.get(key) or "-") for key in ("vendor", "architecture", "device", "description"))
            given.append(f"{options}: an adapter ({what}; fallback {adapter.get('fallback')}; {adapter.get('features')} features)")
        elif "error" in answer:
            given.append(f"{options}: {answer['error']}")
        else:
            given.append(f"{options}: no adapter")
    lines = [f"- {name}: " + "; ".join(given)]
    lines.append(f"  - WebGL renderer: {page.get('webgl')}; navigator.gpu: {page.get('gpu')}; secure context: {page.get('secure')}")
    for entry in report.get("console") or []:
        lines.append(f"  - console: {entry}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="target/ci/firefox-adapter-probe")
    parser.add_argument("--summary", help="a file the lines are added to (a job's summary)")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--only", default="", help="only the Firefoxes whose name holds this (\"headless\")")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["### Firefox adapter probe (a page with no Bloom in it; a diagnostic, it gates nothing)"]
    reports: list[dict[str, Any]] = []
    if not Path(FIREFOX).is_file():
        lines.append(f"- PROBE PROVED NOTHING: Firefox is not on this machine ({FIREFOX})")
    else:
        version = subprocess.run([FIREFOX, "--version"], capture_output=True, text=True, check=False).stdout.strip()
        lines.append(f"- {version}")
        server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        for name, headless, prefs in [each for each in FIREFOXES if args.only in each[0]]:
            report = probe(name, headless, prefs, url, out, args.timeout)
            reports.append(report)
            lines.extend(lines_of(report))
        server.shutdown()
        any_adapter = [
            report["firefox"]
            for report in reports
            if any(answer.get("adapter") for answer in report.get("page", {}).get("asked", {}).values())
        ]
        lines.append(
            "- so: an adapter in " + "; ".join(any_adapter)
            if any_adapter
            else "- so: no Firefox here gave an adapter for any options"
        )
    (out / "result.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as summary:
            summary.write(text)
    proved = bool(reports) and all("nothing" not in report for report in reports)
    return 0 if proved else 2


if __name__ == "__main__":
    raise SystemExit(main())
