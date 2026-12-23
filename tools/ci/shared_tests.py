#!/usr/bin/env python3
"""bloom-shared's tests as `cargo test --release` runs them, but one test file at a time, each with a time
limit, and a file or two apart for a second runner.

    shared_tests.py                 everything
    shared_tests.py --part rest     everything but the files in APART
    shared_tests.py --part <file>   one of the files in APART

For Windows in CI, where the tests draw on WARP, a software adapter: a few files take most of the job, and a
hang once cost the job's whole limit without naming the file. A file that passes its limit is stopped and
named, the others still run, and the exit code is 1. The times are listed at the end."""
import argparse, json, os, signal, subprocess, sys, time

SHARED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "native", "shared")

# Each of these has a runner of its own (test.yml, shared-tests-windows-slow; check-ci-contract.js holds
# that job's list to this one).
APART = ["contact_face_rows", "volumetric_clouds_pan"]

# Minutes a file may take: a new file's, and those of the files that take longer. On WARP contact_face_rows
# took 31 to 39 minutes by the runner, volumetric_clouds 21, volumetric_clouds_pan 48 and the library 5.
LIMIT = 15
LIMITS = {"contact_face_rows": 65, "volumetric_clouds": 40, "volumetric_clouds_pan": 75}


def built(select):
    """Builds the tests; cargo's arguments and the name of each, in cargo's order."""
    command = ["cargo", "test", "--release", "--no-run", "--message-format=json-render-diagnostics", *select]
    build = subprocess.Popen(command, cwd=SHARED, stdout=subprocess.PIPE, encoding="utf-8")
    found = []
    for line in build.stdout:
        message = json.loads(line) if line.startswith("{") else {}
        if message.get("reason") != "compiler-artifact" or not message["profile"]["test"]:
            continue
        name, kind = message["target"]["name"], message["target"]["kind"][0]
        if kind in ("test", "bin", "example", "bench"):
            found.append((1 if kind == "bin" else 2, name, [f"--{kind}", name]))
        else:
            found.append((0, "the library", ["--lib"]))
    if build.wait() != 0:
        sys.exit("shared_tests: the build failed")
    return [(name, arguments) for _, name, arguments in sorted(found)]


def stop(process):
    """The process and what it started: cargo's child is the test."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], stdout=subprocess.DEVNULL)
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def run(name, arguments):
    """The verdict and the seconds."""
    limit = LIMITS.get(name, LIMIT)
    started = time.monotonic()
    process = subprocess.Popen(
        ["cargo", "test", "--release", *arguments], cwd=SHARED, start_new_session=os.name != "nt"
    )
    try:
        verdict = "ok" if process.wait(limit * 60) == 0 else "FAILED"
    except subprocess.TimeoutExpired:
        stop(process)
        verdict = f"STOPPED after its {limit} minutes"
        print(f"shared_tests: {name} did not end in {limit} minutes and was stopped. Its tests without a "
              "result above were running, or waiting for one that was.", flush=True)
    except BaseException:
        stop(process)
        raise
    return verdict, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=["all", "rest", *APART], default="all")
    part = parser.parse_args().part
    if part in APART:
        files = built(["--test", part])
    else:
        files = built([])
        missing = set(APART) - {name for name, _ in files}
        if missing:
            sys.exit(f"shared_tests: APART names no test file: {', '.join(sorted(missing))}")
        if part == "rest":
            files = [(name, arguments) for name, arguments in files if name not in APART]
        files.append(("the documentation's examples", ["--doc"]))
    if not files:
        sys.exit("shared_tests: nothing to run")
    results = [(name, *run(name, arguments)) for name, arguments in files]

    print(f"\nshared_tests: {len(results)} files, the slowest first")
    for name, verdict, seconds in sorted(results, key=lambda result: -result[2]):
        if seconds >= 10 or verdict != "ok":
            print(f"{seconds:7.0f} s  {name}: {verdict}")
    bad = [f"{name}: {verdict}" for name, verdict, _ in results if verdict != "ok"]
    if part == "rest":
        print(f"not here, each on a runner of its own: {', '.join(APART)}")
    if bad:
        sys.exit("shared_tests: " + "; ".join(bad))


if __name__ == "__main__":
    main()
