#!/usr/bin/env node
// Proves that a CI step's ./scripts/ci-check.sh really ran, and passed.
//
// Usage: node tools/ci-ran.js --<lane> <component>
//
// It runs on the line after ci-check.sh in the same step. A step whose shell does not run the
// script (Windows' pwsh hands a .sh to Windows and returns 0 at once) leaves no summary, and
// green CI would then prove nothing; this refuses it. It also refuses a summary that failed, or
// that is missing the component, or that another GitHub run, attempt or job wrote. A checked
// summary is moved to target/ci/checked/, so a later step of the same job cannot pass on it.
//
// Exits 0 when the summary proves the run, 1 when it does not, 2 on bad arguments.

const fs = require("fs");
const path = require("path");

const [laneArg, component] = process.argv.slice(2);
if (!laneArg || !laneArg.startsWith("--") || !component || process.argv.length !== 4) {
  console.error("usage: node tools/ci-ran.js --<lane> <component>");
  process.exit(2);
}
const lane = laneArg.slice(2);

const root = path.resolve(__dirname, "..");
const summaryPath = path.join(root, "target", "ci", `${lane}-${component}.json`);
const refuse = (why) => {
  console.error(`CI PROVED NOTHING: ${lane}/${component}: ${why}`);
  process.exit(1);
};

let summary;
try {
  summary = JSON.parse(fs.readFileSync(summaryPath, "utf8"));
} catch (error) {
  refuse(`no summary at ${path.relative(root, summaryPath)} (did ci-check.sh run in this step's shell?): ${error.message}`);
}

if (summary.schema !== "bloom-ci-summary-v1") refuse(`unknown summary schema ${summary.schema}`);
if (summary.lane !== lane) refuse(`summary is for lane ${summary.lane}`);
if (summary.status !== "pass" || summary.exit_code !== 0) {
  refuse(`ci-check.sh reported ${summary.status} (exit ${summary.exit_code})`);
}
if (!Array.isArray(summary.completed_components) || !summary.completed_components.includes(component)) {
  refuse(`${component} is not among the completed components (${(summary.completed_components || []).join(", ")})`);
}
for (const [field, variable] of [
  ["github_run_id", "GITHUB_RUN_ID"],
  ["github_run_attempt", "GITHUB_RUN_ATTEMPT"],
  ["github_job", "GITHUB_JOB"],
]) {
  const expected = process.env[variable] || null;
  if ((summary[field] || null) !== expected) {
    refuse(`summary has ${field} ${summary[field]}, this step has ${variable}=${expected} (a stale summary?)`);
  }
}

const checkedDir = path.join(root, "target", "ci", "checked");
fs.mkdirSync(checkedDir, { recursive: true });
let n = 1;
let checkedPath;
do {
  checkedPath = path.join(checkedDir, `${lane}-${component}-${n}.json`);
  n += 1;
} while (fs.existsSync(checkedPath));
fs.renameSync(summaryPath, checkedPath);
console.log(`ci-check.sh ran: ${lane}/${component} passed in ${summary.duration_seconds} s on ${summary.host_os}`);
