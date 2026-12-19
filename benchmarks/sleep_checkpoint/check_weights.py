# SPDX-License-Identifier: Apache-2.0
"""Exercise the local vLLM service and keep raw npu-smi samples."""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import card

base = "http://127.0.0.1:38612"
out = Path(sys.argv[1])
width = len(card.usage((out / "idle2.txt").read_text()))
assert width in (4, 8)
dp_size = width // 4


def request(path, data=None, dp=None):
    start = time.monotonic()
    req = urllib.request.Request(
        base + path,
        data=None if data is None else json.dumps(data).encode(),
        headers={
            "Content-Type": "application/json",
            **({} if dp is None else {"X-data-parallel-rank": str(dp)}),
        },
    )
    with urllib.request.urlopen(req, timeout=1200) as response:
        result = json.loads(response.read() or b"{}")
    print(
        path,
        round(time.monotonic() - start, 3),
        result if "choices" not in result and "checksums" not in result else "ok",
        flush=True,
    )
    return result


def sample(label):
    raw = subprocess.check_output(["npu-smi", "info"], text=True)
    (out / (label + ".txt")).write_text(raw)
    if dp_size == 2 and label.startswith(("active", "awake")):
        with urllib.request.urlopen(base + "/metrics", timeout=10) as response:
            (out / (label + ".metrics")).write_bytes(response.read())
    print(
        label,
        [line for line in raw.splitlines() if "0000:" in line or "VLLM" in line or "No running" in line],
    )


def predict_one(prompt, dp):
    result = request(
        "/v1/completions",
        {
            "model": "dsv4",
            "prompt": prompt,
            "temperature": 0,
            "seed": 42,
            "logprobs": 3,
            "max_tokens": 12,
            "return_token_ids": True,
        },
        dp if dp_size > 1 else None,
    )
    assert len(result["choices"][0]["logprobs"]["token_logprobs"]) == 12
    answers = [(c["text"], c.get("token_ids")) for c in result["choices"]]
    print("prediction", dp, answers, result["choices"][0]["logprobs"]["token_logprobs"])
    assert len(answers) == 1 and all(x[0] and x[1] for x in answers)
    return answers, result["choices"][0]["logprobs"]["token_logprobs"]


def predict():
    return [
        predict_one(p, dp)
        for dp in range(dp_size)
        for p in (
            "The capital of France is",
            "1, 2, 3, 4, 5, 6,",
            "中国的首都是",
            "The first five prime numbers are",
        )
    ]


def fingerprint(action, sequence):
    request("/collective_rpc", {"method": "fingerprint_weights", "args": [action, sequence]})
    records = [json.loads(p.read_text()) for p in sorted(out.glob(f"proof-{sequence}-{action}-*.json"))]
    assert len(records) == width
    assert {r["identity"][0]: r["identity"][1] for r in records} == initial
    for dp in range(dp_size):
        assert len({r["rank"] for r in records if r["dp"] == dp}) == 4
    print("proof", sequence, action, len(records))
    return records


def workers():
    pids = {}
    for p in Path("/proc").glob("[0-9]*/comm"):
        try:
            if (p.parent / "stat").read_text().split()[2] != "Z" and p.read_text().startswith(
                ("VLLM::Worker", "VLLMWorker")
            ):
                pids[int(p.parent.name)] = (p.parent / "stat").read_text().split()[21]
        except FileNotFoundError:
            continue
    assert len(pids) == width, pids
    return pids


pid = (out / "pid").read_text().strip()
for _ in range(800):
    if not Path("/proc", pid).exists():
        raise RuntimeError("server exited")
    try:
        request("/health")
        break
    except OSError:
        time.sleep(2)
else:
    raise TimeoutError("server did not start")

print("worker initial", initial := workers())
expected = predict()
for step in range(1):
    assert predict() == expected
matches = []
sample("active")
for i, spec in enumerate(sys.argv[2:]):
    level = int(spec[0])
    assert spec in ("1", "1s", "2s")
    old = fingerprint("mark" if level == 1 else "baseline", i)
    request("/sleep?level=" + str(level), {})
    start = time.monotonic()
    for t in (0, 3, 10):
        if t:
            time.sleep(max(0, start + t - time.monotonic()))
        sample(f"sleep{i}-{t}")
        assert workers() == initial
        assert request("/is_sleeping")["is_sleeping"]
        request("/health")
    if spec.endswith("s"):
        request("/wake_up?tags=weights", {})
        assert request("/is_sleeping")["is_sleeping"]
        if level == 2:
            request("/collective_rpc", {"method": "reload_checkpoint_weights", "args": []})
            assert request("/is_sleeping")["is_sleeping"]
            # Refill and verify parameter storage before recapturing any graphs.
            new = fingerprint("reloaded", i)
            print("weight match", new == old)
            assert new == old
        request("/wake_up?tags=kv_cache", {})
    else:
        request("/wake_up", {})
    assert not request("/is_sleeping")["is_sleeping"]
    print("worker restored", workers())
    assert initial == workers()
    if level == 1:
        new = fingerprint("check", i)
        print("weight match", new == old)
        matches.append(new == old)
        assert new == old
    actual = predict()
    assert predict() == actual
    sample(f"awake{i}")
    matches.append(actual == expected)
    print("equal", matches[-1])
assert all(matches), matches
print("PASS")
