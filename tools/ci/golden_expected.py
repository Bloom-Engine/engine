#!/usr/bin/env python3
"""Whether a golden run failed exactly the tests a list says it may, with the numbers the list recorded.

    golden_expected.py <log of cargo test ... golden_render> <list>            checks; exit 1 if they differ
    golden_expected.py <log> <list> --write "<reason>"                         writes the list from the log

For a computer whose pictures are known to differ (a software rasterizer in CI). A line of the list:

    <test's name> | <reason> | <numbers of its failure message, if the reason is a measurement> | <text>

<text>, if there is one, must be in the log: how a test that fails without numbers must fail (a crash's own
words, printed by a child process), so it cannot start failing another way unseen.

A test that fails and is not listed, or is listed and passes, fails the check: a fix takes its line out in the
same change. A listed test with numbers must fail with those numbers within MARGIN, so a real regression cannot
hide behind a test that was failing anyway."""
import re, sys

MARGIN_ABSOLUTE, MARGIN_RELATIVE = 0.02, 0.05
NUMBER = re.compile(r"(?<![\w.])-?\d+\.\d+(?:e-?\d+)?")


def failures(log):
    """Each failing test and the first line of its message."""
    text = open(log, encoding="utf-8", errors="replace").read()
    failed = set(re.findall(r"^test (\S+) \.\.\. FAILED$", text, re.M))
    # With --nocapture a test's own output can come between its name and its verdict, so the names may be only
    # in cargo's closing list: "failures:", then one indented name a line, before the result line.
    for block in re.findall(r"^failures:\n((?:    \S+\n)+)\ntest result:", text, re.M):
        failed |= set(block.split())
    said = {name: message for name, message in re.findall(r"^thread '([^']+)' \(\d+\) panicked at [^\n]*\n([^\n]*)", text, re.M)}
    if not re.search(r"^test result: \w+\. \d+ passed", text, re.M):
        sys.exit("KIT PROVED NOTHING: the log has no result line of the golden tests")
    return {name: said.get(name, "") for name in failed}


def main():
    log, path = sys.argv[1], sys.argv[2]
    got = failures(log)
    if "--write" in sys.argv:
        reason = sys.argv[sys.argv.index("--write") + 1]
        with open(path, "w", encoding="utf-8") as out:
            for name in sorted(got):
                numbers = NUMBER.findall(got[name])
                if numbers:
                    out.write(f"{name} | {reason} | {' '.join(numbers[:4])}\n")
                else:
                    out.write(f"{name} | {got[name].strip() or reason}\n")
        return
    wanted, texts = {}, {}
    for line in open(path, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            parts = [part.strip() for part in line.split("|")]
            wanted[parts[0]] = [float(n) for n in parts[2].split()] if len(parts) > 2 else []
            if len(parts) > 3 and parts[3]:
                texts[parts[0]] = parts[3]
    text = open(log, encoding="utf-8", errors="replace").read()
    wrong = [f"fails and is not on the list: {name}: {got[name][:160]}" for name in sorted(set(got) - set(wanted))]
    wrong += [f"is on the list and passes (take its line out): {name}" for name in sorted(set(wanted) - set(got))]
    for name in sorted(set(got) & set(wanted)):
        if name in texts and texts[name] not in text:
            wrong.append(f"fails without the recorded words in the log ({texts[name]!r}): {name}: {got[name][:160]}")
            continue
        now = [float(n) for n in NUMBER.findall(got[name])][:len(wanted[name])]
        if len(now) < len(wanted[name]):
            wrong.append(f"fails with another message than recorded: {name}: {got[name][:160]}")
            continue
        for recorded, value in zip(wanted[name], now):
            if abs(value - recorded) > max(MARGIN_ABSOLUTE, MARGIN_RELATIVE * abs(recorded)):
                wrong.append(f"fails with other numbers than recorded ({value} against {recorded}): {name}")
                break
    print(f"{len(got)} tests fail, {len(wanted)} are on the list, {len(wrong)} differences")
    print("\n".join("  " + line for line in wrong))
    sys.exit(1 if wrong else 0)


main()
