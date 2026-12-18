# SPDX-License-Identifier: Apache-2.0
"""Independent validation for resident TP4 and DP2 x TP4 experiments."""

import ast
import json
import sys
from pathlib import Path

import regex as re

root = Path(sys.argv[1])


def sample(tag):
    rows = [s.replace("/", " / ").split() for s in (root / f"{tag}.txt").read_text().splitlines() if "0000:" in s]
    out = {int(row[2]): int(row[-4]) for row in rows}
    assert len(out) == len(rows) and len(out) in (4, 8)
    assert all(k ^ 1 in out for k in out)
    return out


def diff(before, after):
    assert before.keys() == after.keys()
    return {k // 2: sum(max(0, after[i] - before[i]) for i in (k, k + 1)) for k in sorted(before) if k % 2 == 0}


lines = (root / "test.log").read_text().splitlines()
server = (root / "server.log").read_text()
baseline = sample("idle2")
width = len(baseline)
completed_only = sys.argv[2:] == ["--completed-only"]
print("baseline", [sample(f"idle{i}") for i in range(3)])
if (root / "post.txt").exists():
    print("post", sample("post"), "delta", diff(baseline, sample("post")))
print("active", sample("active"))
pids = ast.literal_eval(next(s[15:] for s in lines if s.startswith("worker initial ")))
assert len(pids) == width
print("pids/start", pids)
sleeps = [s for s in lines if s.startswith("/sleep?")]
wakes = [s for s in lines if s.startswith("/wake_up")]
print("sleep", sleeps, "wake", wakes)
assert sleeps
if completed_only:
    ncomplete = lines.count("equal True")
    assert 0 < ncomplete < len(sleeps)
    print(
        "INCOMPLETE RUN. Checking first",
        ncomplete,
        "completed cycles only. Client exit",
        (root / "test.status").read_text().strip(),
    )
    sleeps = sleeps[:ncomplete]
    lines = lines[: [i for i, s in enumerate(lines) if s == "equal True"][ncomplete - 1] + 1]
if width == 8:
    for j, tag in enumerate(["active", *[f"awake{i}" for i in range(len(sleeps))]]):
        path = root / f"{tag}.metrics"
        if not path.exists():
            print("No independent engine counter sample for", tag)
            continue
        counts = re.findall(
            r'^vllm:request_success_total\{engine="([01])",finished_reason="length",model_name="dsv4"\} ([0-9.]+)$',
            path.read_text(),
            re.MULTILINE,
        )
        assert len(counts) == 2
        assert {int(k): float(v) for k, v in counts} == {dp: 8 * (j + 1) for dp in (0, 1)}
        print("per-engine completions", tag, counts)
for i, s in enumerate(sleeps):
    for label in [f"release{i}", *[f"sleep{i}-{t}" for t in (0, 3, 10)]]:
        delta = diff(baseline, sample(label))
        print(label, delta)
        assert max(delta.values()) <= 10
    records = []
    for act in ("mark", "check") if "level=1" in s else ("baseline", "reloaded"):
        rows = [json.loads(p.read_text()) for p in sorted(root.glob(f"proof-{i}-{act}-*.json"))]
        assert len(rows) == width
        assert {r["identity"][0]: r["identity"][1] for r in rows} == pids
        assert all(
            r["size"] > ((30 if width == 4 else 18) << 30) and r["count"] > 0 and len(r["sha256"]) == 64 for r in rows
        )
        assert {r["dp"] for r in rows} == set(range(width // 4))
        assert len({(r["dp"], r["rank"]) for r in rows}) == width
        records.append(rows)
    assert records[0] == records[1]
    if width == 8:
        assignments = set(re.findall(r"Worker_DP(\d+)_TP(\d+)_EP(\d+) pid=(\d+)", server))
        assert len(assignments) == 8 and {int(a[2]) for a in assignments} == set(range(8))
        assert {(int(a[0]), int(a[3])) for a in assignments} == {(r["dp"], r["identity"][0]) for r in rows}
    print("verified weight bytes", [r["size"] for r in rows])
    print("awake", sample(f"awake{i}"))
for op in ("backup", "release", "restore", "unlock"):
    records = re.findall(
        r"resident \((\d+), '(\d+)'\) device=(\d+) ckpt_" + op + r" rc=0 state=\d seconds=([\d.]+)",
        server,
    )
    if completed_only:
        records = records[: width * len(sleeps)]
    assert len(records) == width * len(sleeps)
    assert {int(pid): start for pid, start, _, _ in records} == pids
    for pid in pids:
        assert sum(int(row[0]) == pid for row in records) == len(sleeps)
    print(op, "max seconds", max(float(row[-1]) for row in records))
pred = [s for s in lines if s.startswith("prediction ")]
n = width
assert len(pred) == n * 2 * (1 + len(sleeps))
assert all(pred[i : i + n] == pred[:n] for i in range(n, len(pred), n))
for dp in range(width // 4):
    assert sum(s.startswith(f"prediction {dp} ") for s in pred[:n]) == 4
if not completed_only:
    assert lines[-1] == "PASS" and (root / "test.status").read_text().strip() == "0"
print(
    "INCOMPLETE" if completed_only else "PASS",
    len(pred),
    "requests with matching token IDs and logprobs",
)
