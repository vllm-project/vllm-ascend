# SPDX-License-Identifier: Apache-2.0
"""Fixed workload and raw evidence for all three Level 1 methods."""

import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import card

out = Path(sys.argv[1])
rounds = int(sys.argv[2])
method = next(s.split("=")[1] for s in (out / "env").read_text().splitlines() if s.startswith("CKPT_METHOD="))
baseline = card.usage((out / "idle2.txt").read_text())
assert list(baseline) == [4, 5, 6, 7]
base = "http://127.0.0.1:38612"
pid = int((out / "pid").read_text())
log = (out / "samples.jsonl").open("x", buffering=1)


def emit(event, **kw):
    row = dict(event=event, t=time.time(), **kw)
    print(json.dumps(row), file=log)
    print(
        event,
        row.get("i", ""),
        row.get("delta", ""),
        row.get("seconds", ""),
        flush=True,
    )


def request(url, data=None, timeout=420):
    req = urllib.request.Request(
        base + url,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    stop = time.monotonic()
    return stop - start, json.loads(raw or b"{}"), stop


def workers():
    ids = {}
    for p in Path("/proc").glob("[0-9]*/comm"):
        try:
            if not p.read_text().startswith(("VLLM::Worker", "VLLMWorker")):
                continue
            stat = (p.parent / "stat").read_text().split()
            if stat[2] != "Z":
                ids[p.parent.name] = stat[21]
        except FileNotFoundError:
            pass
    return ids


def sample(tag, i, origin=None):
    start = time.monotonic()
    raw = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
    end = time.monotonic()
    (out / (tag + ".txt")).write_text(raw)
    usage = card.usage(raw)
    ids = workers()
    delta = [card.delta(baseline, usage, k) for k in (0, 2)]
    emit(
        "sample",
        tag=tag,
        i=i,
        usage=usage,
        delta=delta,
        workers=ids,
        offset=None if origin is None else start - origin,
        duration=end - start,
    )
    return ids


def infer(i, index):
    prompt = "The capital of France is"
    data = dict(
        model="dsv4",
        prompt=prompt,
        temperature=0,
        seed=42,
        logprobs=1,
        max_tokens=24,
        ignore_eos=True,
        return_token_ids=True,
    )
    elapsed, resp, _ = request("/v1/completions", data)
    choices = sorted(resp["choices"], key=lambda c: c["index"])
    assert [c["index"] for c in choices] == list(range(1))
    result = [(c["text"], c["token_ids"], c["logprobs"]["token_logprobs"]) for c in choices]
    assert all(len(ids) == len(prob) == 24 and all(math.isfinite(p) for p in prob) for _, ids, prob in result)
    assert resp["usage"]["completion_tokens"] == 24
    emit("predict", i=i, index=index, seconds=elapsed, tps=24 / elapsed, result=result)
    return result


for _ in range(720):
    if not Path("/proc", str(pid)).exists():
        raise RuntimeError("server exited")
    try:
        request("/health", timeout=5)
        break
    except OSError:
        time.sleep(2)
else:
    raise TimeoutError("health")
initial = sample("active", 0)
assert len(initial) == 4


def runtime(i):
    emit(
        "runtime",
        i=i,
        values=request("/collective_rpc", dict(method="runtime_settings"))[1],
    )


runtime(0)
ref = infer(0, 0)
assert infer(0, 1) == ref
for i in range(1, rounds + 1):
    elapsed, response, end = request("/sleep?level=1", {})
    asleep = sample(f"sleep{i}-0", i, end)
    emit("sleep", i=i, seconds=elapsed, response=response)
    assert response["status"] == "sleeping"
    for at in (0, 3, 10):
        if at:
            time.sleep(max(0, end + at - time.monotonic()))
            assert sample(f"sleep{i}-{at}", i, end) == asleep
        assert asleep == ({} if method == "rebuild" else initial)
        assert request("/is_sleeping")[1]["is_sleeping"]
    elapsed, response, end = request("/wake_up", {})
    emit("wake", i=i, seconds=elapsed, response=response)
    assert response["status"] == "awake"
    assert infer(i, 0) == ref
    assert infer(i, 1) == ref
    assert not request("/is_sleeping")[1]["is_sleeping"]
    ids = sample(f"awake{i}", i)
    assert len(ids) == 4
    runtime(i)
    if method == "rebuild":
        assert not set(ids.items()).intersection(initial.items())
        initial = ids
    else:
        assert ids == initial
emit("PASS", i=rounds)
