#!/usr/bin/env node
// Prevent local and PR command inventories from silently diverging.

const fs = require("fs");
const path = require("path");
const { spawnSync } = require("child_process");

const root = path.resolve(__dirname, "..");
const read = (relative) =>
  fs.readFileSync(path.join(root, relative), "utf8").replace(/\r\n/g, "\n");

const expectedLanes = new Map([
  ["quick", ["contracts", "file-ratchet", "gpu-facade", "fmt", "clippy", "shared-tests", "wasm-check", "quality-contract", "example-inventory"]],
  ["full", ["contracts", "file-ratchet", "gpu-facade", "fmt", "clippy", "shared-tests", "wasm-check", "quality-contract", "example-inventory", "host-build", "wasm-build", "shared-tests-backend", "package-check"]],
  ["web", ["wasm-check", "wasm-build", "browser-smoke"]],
  ["cross", ["target-check"]],
  ["software", ["vulkan-lavapipe", "vulkan-lavapipe-windows", "external-backend", "cook-proof-d3d12"]],
  ["hardware", ["example-compile", "quality-check", "quality-faults", "quality-run", "fractional-native-throughput", "virtual-geometry-stress", "headless-capture", "bgpu-metal-tests"]],
]);

const listing = spawnSync("bash", ["scripts/ci-check.sh", "--list"], {
  cwd: root,
  encoding: "utf8",
});
if (listing.status !== 0) {
  console.error(listing.stderr || "ci-check.sh --list failed");
  process.exit(1);
}

const actualLanes = new Map(
  listing.stdout.trim().split("\n").map((line) => {
    const [lane, components] = line.split("\t");
    return [lane, components.split(/\s+/)];
  }),
);

let failures = 0;
for (const [lane, expected] of expectedLanes) {
  const actual = actualLanes.get(lane);
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    console.error(`FAIL  ${lane} lane: expected ${expected.join(" ")}, got ${(actual || []).join(" ")}`);
    failures += 1;
  }
}

const testWorkflow = read(".github/workflows/test.yml");
const qualityWorkflow = read(".github/workflows/quality.yml");
const releaseWorkflow = read(".github/workflows/release.yml");
const failureAction = read(".github/actions/upload-ci-failure/action.yml");
const workflowCommands = [
  "./scripts/ci-check.sh --quick --component shared-tests",
  "./scripts/ci-check.sh --quick --component contracts",
  "./scripts/ci-check.sh --quick --component gpu-facade",
  "./scripts/ci-check.sh --quick --component file-ratchet",
  "./scripts/ci-check.sh --quick --component fmt",
  "./scripts/ci-check.sh --quick --component clippy",
  "./scripts/ci-check.sh --full --component host-build",
  "./scripts/ci-check.sh --full --component shared-tests-backend",
  "./scripts/ci-check.sh --full --component package-check",
  "./scripts/ci-check.sh --web --component wasm-check",
  "./scripts/ci-check.sh --web --component wasm-build",
  "./scripts/ci-check.sh --web --component browser-smoke",
  "./scripts/ci-check.sh --cross --component target-check",
  "./scripts/ci-check.sh --software --component vulkan-lavapipe",
  "./scripts/ci-check.sh --software --component external-backend",
  "./scripts/ci-check.sh --software --component vulkan-lavapipe-windows",
  "./scripts/ci-check.sh --software --component cook-proof-d3d12",
  "./scripts/ci-check.sh --quick --component quality-contract",
  "./scripts/ci-check.sh --hardware --component example-compile",
  "./scripts/ci-check.sh --hardware --component quality-check",
  "./scripts/ci-check.sh --hardware --component quality-faults",
  "./scripts/ci-check.sh --hardware --component quality-run",
  "./scripts/ci-check.sh --hardware --component fractional-native-throughput",
  "./scripts/ci-check.sh --hardware --component virtual-geometry-stress",
  "./scripts/ci-check.sh --hardware --component headless-capture",
  "./scripts/ci-check.sh --hardware --component bgpu-metal-tests",
];

for (const command of workflowCommands) {
  const workflow = command.includes("--hardware") || command.includes("--component quality-contract")
    ? qualityWorkflow
    : testWorkflow;
  if (!workflow.includes(command)) {
    console.error(`FAIL  workflow does not delegate through: ${command}`);
    failures += 1;
  }
}

for (const [name, workflow] of [
  ["test.yml", testWorkflow],
  ["quality.yml", qualityWorkflow],
]) {
  if (/continue-on-error\s*:\s*true/.test(workflow)) {
    console.error(`FAIL  ${name} contains an advisory required step`);
    failures += 1;
  }
}

// A ci-check.sh step must not be able to go green without running the script (Windows' pwsh
// returns 0 for `./scripts/ci-check.sh` and runs nothing). Each workflow runs in bash by
// default, no ci-check.sh step names another shell, and each call is followed by
// tools/ci-ran.js, which fails unless that call wrote a passing summary in this step.
for (const [name, workflow] of [
  ["test.yml", testWorkflow],
  ["quality.yml", qualityWorkflow],
]) {
  if (!/^defaults:\n  run:\n    shell: bash\n/m.test(workflow)) {
    console.error(`FAIL  ${name} must default every step to bash (defaults: run: shell: bash)`);
    failures += 1;
  }
  const lines = workflow.split("\n");
  lines.forEach((line, index) => {
    const call = line.match(/^(\s*)(?:run: )?\.\/scripts\/ci-check\.sh --([a-z]+) --component ([a-z0-9-]+)\s*$/);
    if (!call) return;
    const [, indent, lane, component] = call;
    const proof = `node tools/ci-ran.js --${lane} ${component}`;
    if ((lines[index + 1] || "") !== `${indent}${proof}`) {
      console.error(`FAIL  ${name}:${index + 1}: ci-check.sh --${lane} --component ${component} must be followed by: ${proof}`);
      failures += 1;
    }
    // The step's own lines: back to its "- " and on to the next step.
    let start = index;
    while (start > 0 && !/^\s*- /.test(lines[start])) start -= 1;
    const stepIndent = lines[start].indexOf("-");
    let end = index + 1;
    while (end < lines.length && !(lines[end].trim() !== "" && lines[end].search(/\S/) <= stepIndent)) end += 1;
    for (const stepLine of lines.slice(start, end)) {
      const shell = stepLine.match(/^\s*-?\s*shell:\s*(\S+)/);
      if (shell && shell[1] !== "bash") {
        console.error(`FAIL  ${name}:${index + 1}: a ci-check.sh step runs in ${shell[1]}, not bash`);
        failures += 1;
      }
    }
  });
}

// In test.yml a failed ci-check.sh step must not leave the next one in its job unproven (a red
// fmt kept clippy from running for months): every ci-check.sh step after a job's first runs with
// `if: ${{ !cancelled() }}`, or `if: ${{ !cancelled() && steps.<id>.outcome == 'success' }}` to skip it
// only when a setup step it cannot run without (its packages) failed. quality.yml's hardware jobs are
// pipelines and are left out.
{
  const lines = testWorkflow.split("\n");
  let job = "";
  let seen = 0;
  let step = -1;
  lines.forEach((line, index) => {
    const header = line.match(/^  ([a-z0-9-]+):\s*$/);
    if (header) {
      job = header[1];
      seen = 0;
    }
    if (/^      - /.test(line)) step = index;
    if (!/\.\/scripts\/ci-check\.sh --[a-z]+ --component /.test(line)) return;
    seen += 1;
    if (seen === 1) return;
    let end = step + 1;
    while (end < lines.length && !/^      - /.test(lines[end]) && !/^  \S/.test(lines[end])) end += 1;
    if (!lines.slice(step, end).some((stepLine) => /^\s+if: \$\{\{ !cancelled\(\)( && steps\.[a-z0-9_-]+\.outcome == 'success')? \}\}\s*$/.test(stepLine))) {
      console.error(`FAIL  test.yml:${index + 1}: job ${job}: a ci-check.sh step after the job's first needs if: \${{ !cancelled() }}`);
      failures += 1;
    }
  });
}

// Each check tools/ci/known_red.txt lists must be held to it by ci-check.sh (`known_red <check>`):
// a list nothing reads would let its check go red unseen again.
{
  const script = read("scripts/ci-check.sh");
  const checks = new Set(
    read("tools/ci/known_red.txt")
      .split("\n")
      .filter((line) => line.trim() && !line.startsWith("#"))
      .map((line) => line.split("|")[0].trim()),
  );
  for (const check of checks) {
    if (!new RegExp(`known_red ${check} `).test(script)) {
      console.error(`FAIL  tools/ci/known_red.txt lists ${check}, which scripts/ci-check.sh does not hold to it`);
      failures += 1;
    }
  }
}

for (const evidencePath of [
  "target/ci",
  "native/shared/tests/golden/**/*.actual.png",
  "tools/quality/out",
]) {
  if (!failureAction.includes(evidencePath)) {
    console.error(`FAIL  failure evidence action omits: ${evidencePath}`);
    failures += 1;
  }
}
if ((testWorkflow.match(/uses: \.\/\.github\/actions\/upload-ci-failure/g) || []).length !== 18) {
  console.error("FAIL  every Tests job must upload failure evidence");
  failures += 1;
}
if (!qualityWorkflow.includes("uses: ./.github/actions/upload-ci-failure")) {
  console.error("FAIL  quality contract job must upload failure evidence");
  failures += 1;
}
for (const requiredReleaseText of [
  "resolve-release:",
  "SHA: ${{ needs.resolve-release.outputs.sha }}",
  "ref: ${{ needs.resolve-release.outputs.sha }}",
  'if [ "$type" != "commit" ]',
]) {
  if (!releaseWorkflow.includes(requiredReleaseText)) {
    console.error(`FAIL  release workflow omits exact-ref contract: ${requiredReleaseText}`);
    failures += 1;
  }
}
if (releaseWorkflow.includes("bypassing test gate")) {
  console.error("FAIL  manual releases may not bypass the exact-SHA test gate");
  failures += 1;
}

// macOS runners are the queue's bottleneck (issue 593): test.yml asks for three macOS jobs a run,
// apple, browser and shared-tests' macOS row, and the apple job keeps all its parts.
{
  const jobs = testWorkflow.split(/^(?=  [a-z0-9-]+:\n)/m).filter((text) => /^  [a-z0-9-]+:\n/.test(text));
  const onMac = jobs.filter((text) => /^    runs-on: macos-/m.test(text)).map((text) => text.match(/^  ([a-z0-9-]+):/)[1]);
  if (JSON.stringify(onMac) !== JSON.stringify(["apple", "browser"])) {
    console.error(`FAIL  test.yml: the jobs that run on macOS only must be apple and browser, found: ${onMac.join(" ")}`);
    failures += 1;
  }
  const apple = jobs.find((text) => text.startsWith("  apple:\n")) || "";
  for (const part of ["--quick --component fmt", "--quick --component clippy", "--full --component host-build", "--cross --component target-check"]) {
    if (!apple.includes(`./scripts/ci-check.sh ${part}\n`)) {
      console.error(`FAIL  test.yml: the apple job must run: ci-check.sh ${part}`);
      failures += 1;
    }
  }
  for (const group of ["ios-watchos", "tvos-visionos", "shared-macos", "shared-metal"]) {
    if (!apple.includes(`            group ${group}\n`)) {
      console.error(`FAIL  test.yml: the apple job's target-check lost its group: ${group}`);
      failures += 1;
    }
  }
  const browser = jobs.find((text) => text.startsWith("  browser:\n")) || "";
  for (const part of ["./scripts/ci-check.sh --web --component browser-smoke\n", "tools/ci/web_smoke.py --browser", "tools/web_goldens_kit.sh target/web-goldens-kit", "      - name: Which parts ran\n"]) {
    if (!browser.includes(part)) {
      console.error(`FAIL  test.yml: the browser job must keep: ${part.trim()}`);
      failures += 1;
    }
  }
}

// The Windows row of shared-tests leaves the files in APART to shared-tests-windows-slow: the two lists
// must agree, or a file runs nowhere on Windows.
{
  const names = (text) => (text ? text[1].split(",").map((name) => name.trim().replace(/"/g, "")).sort().join(" ") : "none");
  const apart = names(read("tools/ci/shared_tests.py").match(/^APART = \[(.*)\]$/m));
  const parts = names(testWorkflow.match(/^        part: \[(.*)\]$/m));
  if (apart === "none" || apart !== parts) {
    console.error(`FAIL  test.yml's shared-tests-windows-slow runs ${parts}, tools/ci/shared_tests.py leaves out ${apart}`);
    failures += 1;
  }
}

// A closed pull request's Tests run is cancelled by pr-closed.yml joining its concurrency group:
// the two names must stay the same name.
const closedWorkflow = read(".github/workflows/pr-closed.yml");
for (const [file, text, required] of [
  ["test.yml", testWorkflow, "  group: test-${{ github.ref }}"],
  ["pr-closed.yml", closedWorkflow, "  group: test-refs/pull/${{ github.event.pull_request.number }}/merge\n  cancel-in-progress: true\n"],
  ["pr-closed.yml", closedWorkflow, "    types: [closed]\n"],
]) {
  if (!text.includes(required)) {
    console.error(`FAIL  ${file} must keep the group a closed pull request cancels: ${required.trim()}`);
    failures += 1;
  }
}

// bgpu's own workflow and kit are held to their rules in Bloom-Engine/bgpu (ci/check_workflow.py there).

const duplicatedTestCommands = [
  "node tools/validate-ffi.js",
  "node tools/check-file-lines.js",
  "cargo fmt --check",
  "cargo clippy --release",
  "cargo test --release",
  "cargo check --target wasm32-unknown-unknown",
  "wasm-pack build --release --target web",
];
for (const command of duplicatedTestCommands) {
  if (testWorkflow.includes(command)) {
    console.error(`FAIL  test.yml duplicates ci-check.sh command: ${command}`);
    failures += 1;
  }
}

console.log(`${failures} failures`);
process.exit(failures === 0 ? 0 : 1);
