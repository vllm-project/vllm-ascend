# SPDX-License-Identifier: Apache-2.0
"""Prepare TP16 GLM decode runs or compare two sets of cold starts offline.

Print the commands for an isolated server and a client in a fresh directory:
    python benchmark_glm_sp_decode.py commands --model /models/GLM-5.1-w4a8
Save one directory per cold start. Compare like-for-like runs with:
    python benchmark_glm_sp_decode.py compare --base a1 a2 --candidate b1 b2
Use the same host, weights, software stack and workload for both sets.
"""

import argparse
import hashlib
import json
import math
import shlex
import statistics
import sys
from fractions import Fraction
from functools import cache
from pathlib import Path

SETTINGS = dict(HCCL_BUFFSIZE="200", HCCL_OP_EXPANSION_MODE="AIV", PYTORCH_NPU_ALLOC_CONF="expandable_segments:True")
METRICS = ("mean_tpot_ms", "p99_tpot_ms", "mean_itl_ms", "p99_itl_ms", "mean_ttft_ms", "output_throughput")


def commands(model, name="glm-5.1", k=1, batch=1, length=131072, output=1024, count=3):
    """Keep the documented K=1 workload as default. Other shapes are independent runs."""
    if not 1 <= batch <= min(count, 16) or k < 0 or length < 1 or output < 2:
        raise ValueError("Invalid batch size, prompt count, speculation width or sequence length")
    cli = [sys.executable, "-m", "vllm.entrypoints.cli.main"]
    serve = cli + ["serve", str(model), "--host", "0.0.0.0", "--port", "8000"]
    serve += ["--data-parallel-size", "1", "--tensor-parallel-size", "16", "--enable-expert-parallel", "--seed", "1024"]
    serve += ["--served-model-name", name, "--max-num-seqs", "16", "--max-model-len", "200000"]
    serve += ["--max-num-batched-tokens", "4096", "--trust-remote-code", "--gpu-memory-utilization", "0.95"]
    serve += ["--quantization", "ascend", "--enable-chunked-prefill", "--enable-prefix-caching"]
    serve += ["--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}']
    serve += ["--hf-overrides", '{"use_index_cache":true,"index_topk_freq":4}']
    if k:
        spec = dict(num_speculative_tokens=k, method="deepseek_mtp", enforce_eager=True)
        serve += ["--speculative-config", json.dumps(spec, separators=(",", ":"))]
    extra = dict(multistream_overlap_shared_expert=True, enable_balance_scheduling=True, enable_flashcomm1=True)
    serve += ["--additional-config", json.dumps(extra, separators=(",", ":"))]
    bench = cli + ["bench", "serve", "--backend", "openai-chat", "--base-url", "http://127.0.0.1:8000"]
    bench += [
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        name,
        "--served-model-name",
        name,
        "--tokenizer",
        str(model),
    ]
    bench += ["--dataset-name", "random", "--random-input-len", str(length), "--random-output-len", str(output)]
    bench += ["--random-range-ratio", "0", "--seed", "0", "--num-warmups", "1"]
    bench += ["--num-prompts", str(count), "--max-concurrency", str(batch), "--request-rate", "inf"]
    bench += ["--ignore-eos", "--temperature", "0", "--save-result", "--save-detailed", "--result-dir", "./bench_once"]
    bench += ["--result-filename", "bench.json"]
    return dict(serve=serve, bench=bench, explicit_env=SETTINGS)


def prefix_hits(path):
    counter = "vllm:prefix_cache_hits_total"
    values = [
        line.rsplit(maxsplit=1)[-1]
        for line in path.read_text().splitlines()
        if line.startswith((counter + "{", counter + " "))
    ]
    if not values:
        raise ValueError(f"Missing prefix cache counters in {path}")
    return sum(Fraction(v) for v in values)


def read_group(root):
    args = json.loads((root / "commands.json").read_text())
    result = json.loads((root / "bench_once/bench.json").read_text())
    serve, bench = args["serve"], args["bench"]
    k = 0
    if "--speculative-config" in serve:
        k = json.loads(serve[serve.index("--speculative-config") + 1])["num_speculative_tokens"]
    count = int(bench[bench.index("--num-prompts") + 1])
    length = int(bench[bench.index("--random-output-len") + 1])
    if (
        result["completed"] != count
        or result["num_prompts"] != count
        or result["failed"]
        or any(result["errors"])
        or result["model_id"] != bench[bench.index("--model") + 1]
        or result["max_concurrency"] != int(bench[bench.index("--max-concurrency") + 1])
        or result["output_lens"] != [length] * count
        or any(len(result[key]) != count for key in ("latencies", "ttfts", "input_lens", "generated_texts"))
        or min(result["input_lens"]) < int(bench[bench.index("--random-input-len") + 1])
        or not all(result["generated_texts"])
        or not all(math.isfinite(result[key]) and result[key] > 0 for key in METRICS)
    ):
        raise ValueError(f"Incomplete or invalid benchmark in {root}")
    decode = [t - first for t, first in zip(result["latencies"], result["ttfts"])]
    if not math.isclose(count * length / result["duration"], result["output_throughput"], abs_tol=0.01):
        raise ValueError(f"Inconsistent throughput in {root}")
    if not math.isclose(1000 * statistics.mean(decode) / (length - 1), result["mean_tpot_ms"], abs_tol=0.02):
        raise ValueError(f"Inconsistent TPOT in {root}")
    rate = None
    if k:
        # Use verification-token counts, not draft rounds or the rounded headline.
        a, d = result["spec_decode_accepted_tokens"], result["spec_decode_draft_tokens"]
        rounds = result["spec_decode_num_drafts"]
        if not (0 <= a <= d and 0 < rounds <= d <= k * rounds and int(a) == a and int(d) == d):
            raise ValueError(f"Invalid acceptance counters in {root}")
        rate = Fraction(100 * int(a), int(d))
        if not math.isclose(float(rate), result["spec_decode_acceptance_rate"], abs_tol=0.001):
            raise ValueError(f"Inconsistent acceptance in {root}")
    elif result.get("spec_decode_draft_tokens"):
        raise ValueError(f"Unexpected speculation in {root}")
    hits = prefix_hits(root / "after.prom") - prefix_hits(root / "before.prom")
    if hits < 0:
        raise ValueError(f"Prefix cache counters reset in {root}")
    key = [args, result["tokenizer_id"], result["input_lens"], result["backend"], result["request_rate"]]
    return dict(
        path=str(root),
        rate=rate,
        counts=[int(a), int(d)] if k else None,
        hits=hits,
        key=key,
        metrics={k: result[k] for k in METRICS},
        hashes=[hashlib.sha256(t.encode()).hexdigest() for t in result["generated_texts"]],
    )


def compare(base, candidate):
    """Maximize disjoint pairs, then minimize total acceptance gap. Never select by timing."""
    runs = base + candidate
    if len({Path(x["path"]).resolve() for x in runs}) != len(runs) or any(x["key"] != runs[0]["key"] for x in runs):
        raise ValueError("Repeated run or mismatched commands, environment or inputs")
    left, right = (sorted(group, key=lambda x: (x["hits"], x["rate"] or 0)) for group in (base, candidate))

    @cache
    def match(i, j):
        if i == len(left) or j == len(right):
            return 0, Fraction(), ()
        options = [match(i + 1, j), match(i, j + 1)]
        a, b = left[i], right[j]
        gap = abs((a["rate"] or 0) - (b["rate"] or 0))
        if a["hits"] == b["hits"] and gap <= Fraction(3, 2):
            n, delta, pairs = match(i + 1, j + 1)
            options.append((n - 1, delta + gap, ((i, j), *pairs)))
        return min(options)

    matched = []
    used = set()
    for i, j in match(0, 0)[2]:
        a, b = left[i], right[j]
        used.update((a["path"], b["path"]))
        gain = {
            m: 100 * (b["metrics"][m] / a["metrics"][m] - 1) * (1 if m == "output_throughput" else -1) for m in METRICS
        }
        matched.append(
            dict(
                base=a["path"],
                candidate=b["path"],
                improvement_pct=gain,
                gap_pp=None if a["rate"] is None else float(abs(a["rate"] - b["rate"])),
                different_texts=[n for n, (x, y) in enumerate(zip(a["hashes"], b["hashes"])) if x != y],
            )
        )
    details = [
        dict(path=x["path"], accepted_drafted=x["counts"], prefix_hits=int(x["hits"]), metrics=x["metrics"])
        for x in runs
    ]
    return dict(runs=details, pairs=matched, unmatched=[x["path"] for x in runs if x["path"] not in used])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("commands")
    plan.add_argument("--model", required=True)
    plan.add_argument("--name", default="glm-5.1")
    for key, default in dict(k=1, batch=1, length=131072, output=1024, count=3).items():
        plan.add_argument("--" + key, type=int, default=default)
    score = sub.add_parser("compare")
    score.add_argument("--base", type=Path, nargs="+", required=True)
    score.add_argument("--candidate", type=Path, nargs="+", required=True)
    args = vars(parser.parse_args())
    if args.pop("action") == "commands":
        cmd = commands(**args)
        print("# Server")
        for key, value in SETTINGS.items():
            print(f"export {key}={shlex.quote(value)}")
        print(shlex.join(cmd["serve"]))
        print("# Client in a fresh directory after server readiness\nset -euo pipefail")
        print("printf '%s\\n' " + shlex.quote(json.dumps(cmd)) + " > commands.json")
        print("curl -fsS http://127.0.0.1:8000/metrics > before.prom")
        print(shlex.join(cmd["bench"]) + " 2>&1 | tee bench.log")
        print("curl -fsS http://127.0.0.1:8000/metrics > after.prom")
    else:
        report = compare(*[[read_group(p) for p in args[k]] for k in ("base", "candidate")])
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
