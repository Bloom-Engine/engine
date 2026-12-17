#!/usr/bin/env python3
"""The golden tests in a browser, on Bloom's WebGPU backend, against the stored pictures.

    web_goldens.py build <name> [cargo arguments]   the tests as a page, e.g. `build native --features webgpu-backend`
    web_goldens.py list <name>                      the tests it holds
    web_goldens.py run <name> <folder> [tests]      runs them in headless Chrome and writes their frames to
                                                    <folder>/<name>, named as BLOOM_FRAME_DUMP_DIR names them
    web_goldens.py run <name> <folder> --adb [tests]   the same in Chrome on the Android phone adb has (one
                                                    device, or ANDROID_SERIAL): unlocked, screen on, Chrome
                                                    past its first-run screens. Nothing is installed or
                                                    written there: the phone reaches this computer's server
                                                    through `adb reverse`, and the run's tab is closed after.
Two runs' frames can be compared with compare_frames.py <folder>/<one> <folder>/<other> (tools/web_goldens_kit.sh
does, as evidence of repeatability).

The test bodies are the native ones, unchanged. They wait for the GPU, which a page cannot do, so the page runs them
with JavaScript Promise Integration (native/shared/src/web_goldens.rs says how). Chrome has it and Safari does not:
this is a test tool for Chrome. Each test runs in a worker of its own, so a panic costs that test only.

A page has no folders: the crate's files (the goldens, the fixtures) are asked of this runner, which serves them
(tests/golden_render/files.rs), so each test compares with its stored picture as natively."""
import functools, http.server, json, os, re, shutil, socket, struct, subprocess, sys, tempfile, threading, time, zlib
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from bgpu_source import bgpu_source

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / "native/shared"
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", SHARED / "target"))
TRIPLE = "wasm32-unknown-unknown"
FEATURES = "web-goldens,models3d,image-extras"
PREFIX = "golden_render::"
SECONDS_PER_TEST = float(os.environ.get("BLOOM_WEB_GOLDEN_SECONDS", "120"))

sys.path.insert(0, str(ROOT))
from tools.ci import web_smoke  # noqa: E402  (its server-less parts: Chrome, the DevTools socket)

WORKER = r"""
import init from "./goldens.js";
import { requestBloomGpu } from "./bloom_gpu.js";
const post = (kind, data) => postMessage({ kind, ...data });
const devices = [];
const request = GPUAdapter.prototype.requestDevice;
GPUAdapter.prototype.requestDevice = async function (...a) { const d = await request.apply(this, a); devices.push(d); return d; };
// The mappings asked for and not yet answered. "The GPU's work is done" does not say they are: the
// browser may answer a mapping a little later, and a test reads the buffer as soon as its wait returns.
const mappings = new Set();
const mapAsync = GPUBuffer.prototype.mapAsync;
GPUBuffer.prototype.mapAsync = function (...a) {
  const asked = mapAsync.apply(this, a);
  const settled = asked.then(() => {}, () => {}).finally(() => mappings.delete(settled));
  mappings.add(settled);
  return asked;
};
const turn = () => new Promise((done) => { const c = new MessageChannel(); c.port1.onmessage = () => done(); c.port2.postMessage(0); });
let memory, test = "", frames = 0, fetched = null;
// The cost of each frame: calls from wasm into JavaScript (counted only when asked: counting slows them) and
// milliseconds the test ran between two frames, without the time it was suspended or sending a frame.
const costs = [];
let crossings = 0, away = 0, since = 0;
const counted = (imports) => {
  for (const [module, items] of Object.entries(imports)) {
    if (items === globalThis.__bloomGoldens) continue;
    const wrapped = {};
    for (const [name, item] of Object.entries(items)) wrapped[name] = typeof item === "function" ? (...a) => (crossings++, item(...a)) : item;
    imports[module] = wrapped;
  }
  return imports;
};
// Said before anything that can fail to return, so that a test that never ends tells where it stopped.
const at = (stage) => post("stage", { stage: `${stage}, frame ${frames}` });
const waited = (wait, stage) => async () => { at(stage); const from = performance.now(); await wait(); away += performance.now() - from; at("running after " + stage); };
const text = (ptr, len) => new TextDecoder().decode(new Uint8Array(memory.buffer, ptr, len).slice());
globalThis.__bloomGoldens = {
  tick: new WebAssembly.Suspending(waited(turn, "a turn of the browser")),
  gpu_done: new WebAssembly.Suspending(waited(async () => { await Promise.all(devices.map((d) => d.queue.onSubmittedWorkDone())); await Promise.all([...mappings]); await turn(); }, "the GPU's work")),
  frame: (ptr, len, width, height) => {
    costs.push([crossings, Math.round((performance.now() - since - away) * 1000) / 1000]);
    at("sending a frame");
    const x = new XMLHttpRequest();
    x.open("POST", `/frame?test=${encodeURIComponent(test)}&n=${frames++}&w=${width}&h=${height}`, false);
    x.send(new Uint8Array(memory.buffer, ptr, len).slice());
    crossings = 0, away = 0, since = performance.now();
    at("running after a frame");
  },
  line: (ptr, len) => post("line", { text: text(ptr, len) }),
  // A file of native/shared, for a test that reads a golden or a fixture: its length or -1, then its bytes.
  file: (ptr, len) => {
    const x = new XMLHttpRequest();
    x.open("GET", "/file?path=" + encodeURIComponent(text(ptr, len)), false);
    x.responseType = "arraybuffer";
    x.send();
    fetched = x.status === 200 ? new Uint8Array(x.response) : null;
    return fetched ? fetched.length : -1;
  },
  file_take: (to) => new Uint8Array(memory.buffer, to, fetched.length).set(fetched),
};
onmessage = async (m) => {
  test = m.data.test;
  const started = performance.now();
  try {
    // Bloom's own backend takes the device from the page, made before the engine starts.
    const own = WebAssembly.Module.imports(m.data.module).some((i) => i.module === "bloom_gpu");
    if (own) {
      globalThis.__bloomGpu = await requestBloomGpu(null, { limits: "all", features: ["texture-compression-bc", "texture-compression-astc"] });  // what tests/golden_render.rs asks
      globalThis.__bloomGpu.device.addEventListener("uncapturederror", (e) => post("line", { text: "gpu error: " + e.error.message.slice(0, 400) }));
    }
    if (m.data.count) {
      const instantiate = WebAssembly.instantiate;
      WebAssembly.instantiate = (module, imports) => instantiate(module, counted(imports));
    }
    const wasm = await init({ module_or_path: m.data.module });
    if (own) globalThis.__bloomGpu.setExports(wasm);
    memory = wasm.memory;
    wasm.bloom_goldens_start();
    since = performance.now();
    await WebAssembly.promising(wasm[m.data.name])();
    post("done", { ok: true, ms: performance.now() - started, frames, costs });
  } catch (e) {
    post("done", { ok: false, ms: performance.now() - started, frames, error: String(e).slice(0, 300) });
  }
};
"""

PAGE = r"""<!doctype html><meta charset="utf-8"><body><script type="module">
const module = await WebAssembly.compileStreaming(fetch("./goldens_bg.wasm"));
const names = WebAssembly.Module.exports(module).map((e) => e.name).filter((n) => /^(test|ignored):/.test(n));
const adapter = await navigator.gpu?.requestAdapter();
globalThis.__about = { names, jspi: typeof WebAssembly.Suspending === "function", agent: navigator.userAgent,
  adapter: adapter ? [adapter.info.vendor, adapter.info.architecture, adapter.info.device, adapter.info.description].join(" ").trim() : null };
globalThis.__run = (name, test, seconds, count) => new Promise((done) => {
  const worker = new Worker("./worker.js", { type: "module" });
  const lines = [];
  let stage = "starting";
  const end = (result) => { clearTimeout(timer); worker.terminate(); done(JSON.stringify({ ...result, lines })); };
  const timer = setTimeout(() => end({ ok: false, error: `no end after ${seconds} s; last: ${stage}` }), seconds * 1000);
  worker.onmessage = (m) => (m.data.kind === "stage" ? (stage = m.data.stage) : m.data.kind === "line" ? lines.push(m.data.text) : end(m.data));
  worker.onerror = (e) => end({ ok: false, error: "worker: " + e.message });
  worker.postMessage({ module, name, test, count });
});
document.title = "ready";
</script>
"""


def run(*a, **k):
    return subprocess.run([str(x) for x in a], check=True, **k)


def site(name):
    return ROOT / f"target/gpu-layer/web/{name}"


def bindgen():
    """wasm-bindgen's tool, of the version the tests were compiled against; it refuses any other."""
    lock = (SHARED / "Cargo.lock").read_text()
    version = re.search(r'name = "wasm-bindgen"\nversion = "([^"]+)"', lock).group(1)
    home = Path(os.environ.get("BLOOM_WASM_BINDGEN_ROOT", TARGET / f"wasm-bindgen-{version}"))
    tool = home / "bin/wasm-bindgen"
    if not tool.exists():
        run("cargo", "install", "wasm-bindgen-cli", "--version", version, "--locked", "--root", home)
    print(f"wasm-bindgen {version} ({tool})")
    return tool


def build(name, arguments):
    out = run("cargo", "test", "--release", "--no-run", "--test", "golden_render", "--target", TRIPLE, "--no-default-features",
              "--features", FEATURES, "--message-format=json-render-diagnostics", *arguments, cwd=SHARED,
              env=dict(os.environ, CARGO_TARGET_DIR=str(TARGET)), stdout=subprocess.PIPE, text=True).stdout
    tests = [m["executable"] for m in map(json.loads, out.splitlines()) if m.get("executable") and m["target"]["name"] == "golden_render"]
    to = site(name)
    shutil.rmtree(to, ignore_errors=True)
    to.mkdir(parents=True)
    run(bindgen(), "--target", "web", "--out-dir", to, "--out-name", "goldens", tests[-1])
    # The four calls of web_goldens.rs come as imports of a module "bloom_goldens". The worker gives them as an object,
    # because two of them must be suspending functions, which a module cannot export.
    glue = to / "goldens.js"
    text = re.sub(r'^import \* as (import\d+) from "bloom_(goldens|gpu)";?\n', "", glue.read_text(), flags=re.M)
    text, count = re.subn(r'"bloom_goldens": import\d+', '"bloom_goldens": globalThis.__bloomGoldens', text)
    # Bloom's own WebGPU backend (the build has `--features webgpu-backend`): its imports come from bloom_gpu.js.
    text, own = re.subn(r'"bloom_gpu": import\d+', '"bloom_gpu": globalThis.__bloomGpu.imports', text)
    shutil.copy(bgpu_source(SHARED / "Cargo.toml") / "src/gpu/webgpu/js/bloom_gpu.js", to)
    if count == 0 or "import * as" in text:
        sys.exit("the bindings' shape is not the expected one: bloom_goldens is not imported as a module")
    glue.write_text(text)
    (to / "worker.js").write_text(WORKER)
    (to / "index.html").write_text(PAGE)
    print(f"{to}: {(to / 'goldens_bg.wasm').stat().st_size / 1e6:.1f} MB, {'Bloom\'s own WebGPU backend' if own else 'wgpu'}")


def png(width, height, rgba):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    row = width * 4
    raw = b"".join(b"\0" + rgba[y * row:(y + 1) * row] for y in range(height))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


class Handler(http.server.SimpleHTTPRequestHandler):
    frames = None

    def log_message(self, *a):
        pass

    def do_GET(self):
        url = urlparse(self.path)
        if url.path != "/file":
            return super().do_GET()
        # Only files of the crate's folder, whatever the path says.
        wanted = (SHARED / parse_qs(url.query)["path"][0]).resolve()
        if SHARED.resolve() not in wanted.parents or not wanted.is_file():
            return self.send_error(404)
        body = wanted.read_bytes()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        q = parse_qs(urlparse(self.path).query)
        body = self.rfile.read(int(self.headers["Content-Length"]))
        width, height = int(q["w"][0]), int(q["h"][0])
        test = re.sub(r"[^A-Za-z0-9_:]", "_", q["test"][0]).replace("::", "-")
        if len(body) == width * height * 4:
            (self.frames / f"{test}-{int(q['n'][0]):03}.png").write_bytes(png(width, height, body))
        self.send_response(204)
        self.end_headers()


def adb(*arguments):
    return subprocess.run(["adb", *arguments], check=True, capture_output=True, text=True).stdout


class Browser:
    def __init__(self, folder, frames, phone=False):
        Handler.frames = frames
        self.phone, self.process, self.profile = phone, None, None
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(folder)))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        url = f"http://127.0.0.1:{self.server.server_address[1]}/index.html"
        self.url, self.port = url, port
        if phone:
            # The phone opens this computer's server as its own 127.0.0.1; its Chrome's DevTools come here.
            adb("reverse", f"tcp:{self.server.server_address[1]}", f"tcp:{self.server.server_address[1]}")
            adb("forward", f"tcp:{port}", "localabstract:chrome_devtools_remote")
            adb("shell", "am", "start", "-a", "android.intent.action.VIEW", "-d", url, "com.android.chrome")
        else:
            self.profile = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
            chrome = os.environ.get("BLOOM_CHROME") or web_smoke.browser_path(None)
            self.process = subprocess.Popen([chrome, "--headless=new", "--disable-features=MacAppCodeSignClone", "--no-sandbox", "--enable-unsafe-webgpu", "--ignore-gpu-blocklist",
                                             "--remote-allow-origins=*", f"--remote-debugging-port={port}", f"--user-data-dir={self.profile.name}", url],
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            target = web_smoke.devtools_target(port, url, time.monotonic() + 30)
            if target is None:
                sys.exit("no tab with the page: is the phone unlocked and Chrome past its first-run screens?" if phone else "Chrome did not open the page")
            # A phone's Chrome was not started with --remote-allow-origins: it takes a connection that names no origin.
            self.devtools = web_smoke.DevTools(target, SECONDS_PER_TEST + 30, origin=not phone)
            end = time.monotonic() + 60
            while self.value("document.title") != "ready":
                if time.monotonic() > end:
                    sys.exit("the page did not come up")
                time.sleep(0.2)
            self.about = self.value("globalThis.__about")
        except BaseException:
            self.close()  # or the Chrome started above outlives this script
            raise

    def value(self, expression):
        return web_smoke.evaluated_value(self.devtools, expression)

    def close(self):
        if self.phone:
            self.close_tabs()
            for undo in (("forward", "--remove", f"tcp:{self.port}"), ("reverse", "--remove", f"tcp:{self.server.server_address[1]}")):
                try:
                    adb(*undo)
                except subprocess.CalledProcessError as error:
                    print(f"adb {' '.join(undo)}: {error.stderr.strip()}", file=sys.stderr)
        else:
            self.process.terminate()
            self.process.wait(timeout=10)
            self.profile.cleanup()
        self.server.shutdown()

    def close_tabs(self):
        """Every tab on this run's page and no other (the server's port is this run's own), checked: a tab
        left open on someone's phone keeps its memory."""
        import urllib.request
        try:
            for _ in range(5):
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/list", timeout=5))
                mine = [t for t in tabs if t.get("url", "").startswith(self.url.rsplit("/", 1)[0] + "/")]
                if not mine:
                    return
                for t in mine:
                    urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json/close/{t['id']}", timeout=5).read()
                time.sleep(1)
            print("a tab of this run is still open on the phone", file=sys.stderr)
        except OSError as error:
            print(f"could not close this run's tab on the phone: {error}", file=sys.stderr)


# Count the calls from wasm into JavaScript of each frame (result.json, "costs": [calls, milliseconds] a frame).
# The milliseconds are always there; with the count on they are not to be trusted.
COUNT = os.environ.get("BLOOM_WEB_GOLDEN_COUNT") == "1"


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("build", "list", "run"):
        sys.exit(__doc__)
    command, name = sys.argv[1], sys.argv[2]
    if command == "build":
        return build(name, sys.argv[3:])
    if command == "run" and len(sys.argv) < 4:
        sys.exit(__doc__)
    frames = Path(sys.argv[3] if command == "run" else tempfile.mkdtemp()) / name
    shutil.rmtree(frames, ignore_errors=True)
    frames.mkdir(parents=True)
    # The page and the worker are this script's: a change to them needs no new build.
    (site(name) / "worker.js").write_text(WORKER)
    (site(name) / "index.html").write_text(PAGE)
    phone = "--adb" in sys.argv[4:]
    if phone:
        sys.argv.remove("--adb")
    browser = Browser(site(name), frames, phone)
    try:
        about = browser.about
        tests = sorted(n.split(":", 1)[1].removeprefix(PREFIX) for n in about["names"] if n.startswith("test:"))
        ignored = sorted(n.split(":", 1)[1].removeprefix(PREFIX) for n in about["names"] if n.startswith("ignored:"))
        if command == "list":
            print("\n".join(tests + [f"{t} (ignored)" for t in ignored]))
            return
        print(f"golden adapter: {about['adapter']} | {re.search(r'Chrome/[0-9.]+', about['agent']).group(0)} | jspi {about['jspi']}", flush=True)
        if not about["jspi"] or not about["adapter"]:
            sys.exit("this browser cannot run the tests: it needs WebGPU and JavaScript Promise Integration")
        wanted = sys.argv[4:]
        chosen = [t for t in tests if not wanted or any(w in t for w in wanted)]
        results, started = {}, time.monotonic()
        for test in chosen:
            r = json.loads(browser.value(f"globalThis.__run({json.dumps('test:' + PREFIX + test)}, {json.dumps(test)}, {SECONDS_PER_TEST}, {json.dumps(COUNT)})"))
            results[test] = r
            written = len(list(frames.glob(test.replace("::", "-") + "-*.png")))
            print(f"test {test} ... {'ok' if r['ok'] else 'FAILED'} ({r.get('ms', 0) / 1000:.1f} s, {written} frames)", flush=True)
            if not r["ok"]:
                for line in (r.get("lines") or [])[-3:] + [r.get("error", "")]:
                    print(f"    {line[:300]}", flush=True)
        passed = sum(r["ok"] for r in results.values())
        total = len(list(frames.glob("*.png")))
        print(f"test result: {passed} passed; {len(results) - passed} failed; {len(ignored)} ignored; {total} frames; {time.monotonic() - started:.0f} s")
        (frames / "result.json").write_text(json.dumps({"about": about["adapter"], "agent": about["agent"], "tests": results}, indent=1))
    finally:
        browser.close()


if __name__ == "__main__":
    main()
