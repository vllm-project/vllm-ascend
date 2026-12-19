# SPDX-License-Identifier: Apache-2.0
"""Recompute the comparison independently from raw npu-smi, HTTP and worker logs."""

import csv
import hashlib
import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import regex as re

ROOT = Path.cwd() / "results"


def parse(path):
    data = {}
    for line in path.read_text().splitlines():
        if "0000:" not in line:
            continue
        first, bus, stats = line.strip(" |").split("|")
        chip, phy = map(int, first.split())
        assert chip == phy % 2 and phy not in data
        assert re.fullmatch(r"0000:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", bus.strip())
        used, total = stats.replace("/", " / ").split()[-3::2]
        assert total == "65536"
        data[phy] = int(used)
    assert list(data) == [4, 5, 6, 7]
    return list(data.values())


def delta(idle, sample):
    return [sum(max(0, sample[i] - idle[i]) for i in (k, k + 1)) for k in (0, 2)]


def analyze(name, minimum=10):
    """Join samples, process lifetimes, runtime settings and requests by cycle before comparing the methods."""
    root = ROOT / name
    assert (root / "test.status").read_text().strip() == "0"
    env = dict(x.split("=", 1) for x in (root / "env").read_text().splitlines())
    method = env["CKPT_METHOD"]
    assert method in ("driver", "native", "rebuild")
    assert env.get("TASK_QUEUE_ENABLE") == "1" and "ACLNN_CACHE_LIMIT" not in env
    lines = [json.loads(line) for line in (root / "samples.jsonl").read_text().splitlines()]
    assert lines[-1]["event"] == "PASS"
    n = lines[-1]["i"]
    assert n >= minimum

    def entries(event):
        return [r for r in lines if r["event"] == event]

    samples = {s["tag"]: s for s in entries("sample")}
    assert len(samples) == 4 * n + 1 == len(entries("sample"))
    idle = [parse(root / f"idle{i}.txt") for i in range(3)]
    baseline = idle[-1]
    for tag, s in samples.items():
        data = parse(root / (tag + ".txt"))
        assert data == list(s["usage"].values()) and delta(baseline, data) == s["delta"]
    server = (root / "server.log").read_text()
    assert server.count('POST /sleep?level=1 HTTP/1.1" 200') == n
    assert server.count('POST /wake_up HTTP/1.1" 200') == n
    assert server.count('POST /v1/completions HTTP/1.1" 200') == 2 * n + 2
    args = next(x.split("non-default args: ", 1)[1] for x in server.splitlines() if "non-default args: " in x)
    args = re.sub(r"'distributed_executor_backend': '[^']*', ", "", args)
    assert "'sleep_mode_extra_cleanup': True" in args and "'enable_sleep_mode': True" in args
    pred = entries("predict")
    assert [(s["i"], s["index"]) for s in pred] == [(i, j) for i in range(n + 1) for j in (0, 1)]
    expected = pred[0]["result"]
    assert all(p["result"] == expected and p["seconds"] > 0 and p["tps"] == 24 / p["seconds"] for p in pred)
    text, ids, probs = expected[0]
    assert text and len(ids) == len(probs) == 24 and all(math.isfinite(p) for p in probs)
    prev = samples["active"]["workers"]
    assert len(prev) == 4

    def check_runtime(row, workers):
        settings = row["values"]["results"]
        assert len(settings) == 4
        assert {str(r["pid"]) for r in settings} == set(workers)
        assert all(
            r["queue"] == 1 and r["task_queue_env"] == "1" and r["cache_env"] is None and r["limit"] == 10000
            for r in settings
        )

    runtime = entries("runtime")
    assert len(runtime) == n + 1
    check_runtime(runtime[0], prev)
    sleeps = entries("sleep")
    wakes = entries("wake")
    assert len(sleeps) == len(wakes) == n
    rows = []
    for i in range(1, n + 1):
        sleep, wake = sleeps[i - 1], wakes[i - 1]
        assert (
            sleep["i"] == wake["i"] == i
            and sleep["response"]["status"] == "sleeping"
            and wake["response"]["status"] == "awake"
        )
        row = {
            "method": method,
            "cycle": i,
            "sleep_s": sleep["seconds"],
            "wake_s": wake["seconds"],
            "first_s": pred[2 * i]["seconds"],
            "repeat_s": pred[2 * i + 1]["seconds"],
            "tps": pred[2 * i + 1]["tps"],
        }
        for t in (0, 3, 10):
            r = samples[f"sleep{i}-{t}"]
            assert t <= r["offset"] < t + 0.5
            assert r["workers"] == ({} if method == "rebuild" else prev)
            row[f"card2_{t}"], row[f"card3_{t}"] = r["delta"]
        curr = samples[f"awake{i}"]["workers"]
        assert len(curr) == 4
        if method == "rebuild":
            assert not set(prev.items()).intersection(curr.items())
        else:
            assert prev == curr
        check_runtime(runtime[i], curr)
        prev = curr
        row["peak_mib"] = max(row[f"card{k}_{t}"] for k in (2, 3) for t in (0, 3, 10))
        if method in ("driver", "rebuild"):
            assert row["peak_mib"] <= 10, (method, i, row["peak_mib"])
        if method == "driver":
            internal = delta(baseline, parse(root / f"release{i - 1}.txt"))
            assert max(internal) <= 10
        row["awake_card2_mib"], row["awake_card3_mib"] = samples[f"awake{i}"]["delta"]
        rows.append(row)
    if method == "driver":
        for op in ("backup", "release", "restore", "unlock"):
            assert server.count(f"ckpt_{op} rc=0") == 4 * n
        assert server.count("ckpt tls phase=attach") == 8 * n
        assert server.count("ckpt tls phase=detach") == 8 * n
        attached = Counter(re.findall(r"ckpt tls phase=attach tid=(\d+) cube=24 vector=48 rc=0", server))
        detached = Counter(re.findall(r"ckpt tls phase=detach tid=(\d+) cube=0 vector=0 rc=0", server))
        assert len(attached) == 8 and set(attached.values()) == {n} and detached == attached
        assert set(prev).issubset(attached)
        print("internal gate retries", len(list(root.glob("pending*.txt"))))
    if method == "rebuild":
        for phase in ("saved", "restored"):
            ranks = Counter(re.findall(r"Rank (\d+) " + phase + r" \d+ bytes of model state", server))
            assert ranks == Counter({str(i): n for i in range(4)})
        assert server.count("Released NPU workers in ") == n
        assert server.count("Restored NPU workers for ") == n
    for tag, entry in samples.items():
        raw = (root / (tag + ".txt")).read_text()
        if tag.startswith("sleep") and method == "native":
            continue
        if tag.startswith("sleep"):
            assert raw.count("No running processes found") == 2
            continue
        listed = re.findall(r"\|\s+(\d+)\s*\|\s*VLLM.*?Worker", raw)
        assert set(listed) == set(entry["workers"])
    print(
        "active card deltas",
        samples["active"]["delta"],
        "mean awake",
        *[round(st.mean(r[f"awake_card{k}_mib"] for r in rows), 1) for k in (2, 3)],
    )
    hashes = {f: h for h, f in (line.split() for line in (root / "sources.txt").read_text().splitlines())}
    for filename, sha in hashes.items():
        src = ROOT.parent / Path(filename).name
        if filename.startswith("/tmp/") and not filename.endswith(".so"):
            assert hashlib.sha256(src.read_bytes()).hexdigest() == sha
    print(
        name,
        n,
        "baseline",
        idle,
        "settled",
        parse(root / "settled.txt"),
        "runtime samples",
        len(runtime),
    )
    return rows, args, expected, hashes


def summary(rows):
    for key in ("sleep_s", "wake_s", "first_s", "repeat_s", "tps", "peak_mib"):
        a = [r[key] for r in rows]
        print(
            key,
            "mean / p50 / p95 / max",
            *(
                round(x, 3)
                for x in (
                    st.mean(a),
                    st.median(a),
                    st.quantiles(a, n=100, method="inclusive")[94],
                    max(a),
                )
            ),
        )
    for t in (0, 3, 10):
        data = [r[f"card{k}_{t}"] for r in rows for k in (2, 3)]
        print(
            t,
            "s HBM mean, max, >10 MiB",
            st.mean(data),
            max(data),
            sum(d > 10 for d in data),
        )


if __name__ == "__main__":
    allrows = []
    common = []
    stock = []
    for name in sys.argv[1:]:
        rows, args, expected, hashes = analyze(name)
        common.append((args, expected, {k: v for k, v in hashes.items() if k.startswith("/tmp/")}))
        if rows[0]["method"] != "driver":
            stock.append({k: v for k, v in hashes.items() if not k.startswith("/tmp/")})
        summary(rows)
        allrows.extend(rows)
    assert len(stock) == 2 and stock[0] == stock[1] and len(stock[0]) == 2
    assert len(common) == 3 and common[0] == common[1] == common[2]
    assert {r["method"] for r in allrows} == {"native", "driver", "rebuild"}
    with (ROOT / "cycles.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    print("PASS", len(allrows), "cycles")
