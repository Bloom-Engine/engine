#!/usr/bin/env node
// Holds a run of a check that is red on main to tools/ci/known_red.txt: "red as listed" passes,
// anything else fails. scripts/ci-check.sh calls it after each check the list names:
//
//   node tools/ci-known-red.js <check> <log of the check's output> <the check's exit code>
//
// Exit 0: the check passed and the list has no lines for it, or it failed exactly as listed.
// Exit 1: a new failure, one past its ceiling, a listed one that is gone, or a pass while listed.
// Exit 2: bad arguments or an unreadable list.

const fs = require("fs");
const path = require("path");

const root = path.resolve(__dirname, "..");
const LIST = path.join(root, "tools/ci/known_red.txt");
const [check, logPath, codeText] = process.argv.slice(2);
const code = Number(codeText);
if (!check || !logPath || !Number.isInteger(code)) {
  console.error("usage: ci-known-red.js <check> <log> <exit code>");
  process.exit(2);
}

let listed;
try {
  listed = fs
    .readFileSync(LIST, "utf8")
    .replace(/\r\n/g, "\n")
    .split("\n")
    .filter((line) => line.trim() && !line.startsWith("#"))
    .map((line) => line.split("|").map((field) => field.trim()))
    .filter(([name]) => name === check)
    .map(([, what, ceiling]) => ({ what, ceiling: ceiling === "-" ? null : Number(ceiling) }));
} catch (error) {
  console.error(`ci-known-red: cannot read ${LIST}: ${error.message}`);
  process.exit(2);
}

const say = (line) => {
  console.log(line);
  if (process.env.GITHUB_STEP_SUMMARY) fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, `${line}\n`);
};
const fail = (problems) => {
  for (const problem of problems) console.error(`KNOWN-RED ${check}: ${problem}`);
  say(`**${check}: not red as listed** (${problems.length} problem(s), tools/ci/known_red.txt)`);
  process.exit(1);
};

if (listed.length === 0) process.exit(code);
if (code === 0) {
  fail([`passed, but tools/ci/known_red.txt still lists ${listed.length} failure(s) for it: take its lines out`]);
}

const log = fs.readFileSync(logPath, "utf8").replace(/\r\n/g, "\n");
// rustfmt names files by their absolute path in the checkout.
const relative = (file) => path.relative(root, path.resolve(root, file)).replace(/\\/g, "/");

// What the run failed: a key, and the number its ceiling is held to.
const found = new Map();
if (check === "file-ratchet") {
  for (const [, file, lines] of log.matchAll(/^FAIL {2}([^:]+): (\d+) lines/gm)) found.set(file, Number(lines));
} else if (check === "fmt") {
  for (const [, file] of log.matchAll(/^Diff in (.+?):\d+:\s*$/gm)) {
    const key = relative(file);
    found.set(key, (found.get(key) || 0) + 1);
  }
} else if (check === "shared-tests-windows" || check === "shared-tests-windows-d3d12") {
  for (const [, test] of log.matchAll(/^test (\S+) \.\.\. FAILED\s*$/gm)) found.set(`FAILED ${test}`, null);
  for (const [, crash] of log.matchAll(/exit code: (0x[0-9a-fA-F]+)/g)) found.set(`crash ${crash.toLowerCase()}`, null);
  found.set("ok", (log.match(/^test \S+ \.\.\. ok\s*$/gm) || []).length);
} else {
  console.error(`ci-known-red: no reader for check "${check}"`);
  process.exit(2);
}

const problems = [];
for (const { what, ceiling } of listed) {
  if (!found.has(what)) {
    problems.push(`"${what}" is listed and did not fail: take its line out`);
  } else if (what === "ok" && found.get(what) < ceiling) {
    problems.push(`${found.get(what)} tests passed, the list wants at least ${ceiling}`);
  } else if (what !== "ok" && ceiling !== null && found.get(what) > ceiling) {
    problems.push(`"${what}": ${found.get(what)}, past its ceiling of ${ceiling}`);
  }
}
const known = new Set(listed.map(({ what }) => what));
for (const [what, count] of found) {
  if (!known.has(what) && what !== "ok") problems.push(`new: "${what}"${count === null ? "" : ` (${count})`}`);
}
if (found.size === 0 || (check.startsWith("shared-tests-windows") && found.size === 1)) {
  problems.push(`failed (exit ${code}) without any of the output the list is about: the check broke another way`);
}

if (problems.length) fail(problems);
say(`${check}: red as listed (${listed.length} line(s) of tools/ci/known_red.txt; exit ${code} taken as a pass)`);
process.exit(0);
