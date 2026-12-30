# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run a closed-loop GLM MegaTree GSM8K sweep on a dedicated vLLM server.

The input JSON must contain i, input_ids and ref for each original test item
in question order. Pass --per-request-spec-decode-metrics summary to the server.
Set --budget to tree_spec_config.budget and --draft-depth to the server's
num_speculative_tokens when it differs from min(budget, 15).
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import statistics
import threading
import time
from collections import deque
from decimal import Decimal
from pathlib import Path

import regex as re
import requests

COUNTERS = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
# Keep the HTTP client runnable without a local vLLM Ascend installation.
GLM_TREE_BUDGETS = (3, 7, 15, 31, 63)
GLM_CANDIDATE_SIZE = 16


def client():
    session = requests.Session()
    session.trust_env = False
    return session


def get_number(text: str) -> str | None:
    """Use the final numeric answer, taking care of signs and thousands separators."""
    values = re.findall(r"[-+]?\d+(?:\.\d+)?", text.replace(",", "").replace("−", "-"))
    return str(Decimal(values[-1])) if values else None


def check_metrics(spec, *, budget=15, draft_depth=15):
    if not spec:
        raise RuntimeError("Missing speculative metrics. Check --per-request-spec-decode-metrics and MegaTree routing.")
    hist = spec["acceptance_histogram"]
    steps = spec["num_spec_steps"]
    accepted = spec["num_accepted_draft_tokens"]
    drafts = spec["num_draft_tokens"]
    if (
        spec["num_spec_tokens"] != draft_depth
        or len(hist) != draft_depth + 1
        or steps <= 0
        or sum(hist) != steps
        or sum(i * n for i, n in enumerate(hist)) != accepted
        or not 0 <= accepted <= drafts <= budget * steps
        or not math.isclose(spec["mean_acceptance_length"], 1 + accepted / steps, rel_tol=1e-5)
    ):
        raise ValueError(f"Inconsistent MegaTree metrics for budget={budget}, draft_depth={draft_depth}: {spec}")


def request(
    session,
    url,
    model,
    question,
    bs,
    *,
    cap=8192,
    warm=False,
    expect_tree=True,
    temperature=None,
    budget=15,
    draft_depth=15,
):
    """Time one completion stream and validate token counts and optional tree metrics before scoring."""
    i = question["i"]
    ids = question["input_ids"]
    if temperature is None:
        temperature = 0.5 if i % 2 else 0.0
    payload = dict(
        model=model,
        prompt=ids,
        temperature=temperature,
        top_k=-1,
        top_p=1.0,
        min_p=0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        repetition_penalty=1.0,
        seed=42 + i,
        max_tokens=cap,
        ignore_eos=warm,
        add_special_tokens=False,
        stream=True,
        return_token_ids=True,
        stream_options={"include_usage": True},
    )
    start = time.perf_counter()
    first = last = end = finish = usage = spec = None
    prompt_checked = done = False
    tokens, text, chunks = [], [], 0
    with session.post(url + "/v1/completions", json=payload, stream=True, timeout=(10, 360)) as response:
        if not response.ok:
            raise RuntimeError(f"q={i} HTTP {response.status_code} {response.text[:1000]}")
        for line in response.iter_lines(chunk_size=512):
            if not line.startswith(b"data:"):
                continue
            stamp = time.perf_counter()
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            item = json.loads(data)
            if "error" in item:
                raise RuntimeError(f"q={i} API error {str(item)[:1000]}")
            end = stamp
            if item.get("usage"):
                usage = item["usage"]
            if item.get("metrics"):
                spec = item["metrics"].get("speculative_decoding", spec)
            for delta in item.get("choices", []):
                if delta.get("prompt_token_ids") is not None:
                    if delta["prompt_token_ids"] != ids:
                        raise ValueError(f"Tokenizer changed the prompt at q={i}")
                    prompt_checked = True
                new = delta.get("token_ids") or []
                if new:
                    first = first or stamp
                    last = stamp
                    chunks += 1
                    tokens.extend(new)
                text.append(delta.get("text") or "")
                if delta.get("finish_reason"):
                    finish = delta["finish_reason"]
    if not done or first is None or not usage or finish not in ("stop", "length"):
        raise RuntimeError(f"Incomplete stream for q={i}: finish={finish} usage={usage}")
    if usage["completion_tokens"] != len(tokens) or usage["prompt_tokens"] != len(ids):
        raise ValueError(f"Token count mismatch at q={i}, got {len(ids)}+{len(tokens)} vs {usage}")
    if expect_tree:
        check_metrics(spec, budget=budget, draft_depth=draft_depth)
    answer = "".join(text)
    pred = get_number(answer)
    ref = get_number(str(question["ref"]))
    if ref is None:
        raise ValueError(f"Missing numeric reference at q={i}")
    return dict(
        idx=i,
        bs=bs,
        budget=budget,
        draft_depth=draft_depth,
        temperature=temperature,
        seed=42 + i,
        n_in=len(ids),
        n_out=len(tokens),
        finish_reason=finish,
        start=start,
        first=first,
        last=last,
        end=end,
        ttft_ms=(first - start) * 1000,
        e2e_ms=(end - start) * 1000,
        tpot_ms=(end - first) * 1000 / (len(tokens) - 1) if len(tokens) > 1 else None,
        chunks=chunks,
        input_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        prompt_checked=prompt_checked,
        output_ids=tokens,
        text=answer,
        pred=pred,
        ref=ref,
        correct=bool(pred and Decimal(pred) == Decimal(ref)),
        spec=spec,
    )


def quantile(xs, q):
    xs = sorted(xs)
    idx = q * (len(xs) - 1)
    left, right = math.floor(idx), math.ceil(idx)
    return xs[left] + (xs[right] - xs[left]) * (idx - left)


def summarize(rows):
    wall = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    tokens = sum(r["n_out"] for r in rows)
    steps = sum(r["spec"]["num_spec_steps"] for r in rows)
    accepted = sum(r["spec"]["num_accepted_draft_tokens"] for r in rows)
    drafted = sum(r["spec"]["num_draft_tokens"] for r in rows)
    tpots = [r["tpot_ms"] for r in rows if r["tpot_ms"] is not None]
    if not tpots or not steps or not drafted:
        raise ValueError("Expected active tree verification and multi-token completions")
    events = [(r["start"], 1) for r in rows] + [(r["end"], -1) for r in rows]
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(peak, active)
    return dict(
        peak_inflight=peak,
        bs=rows[0]["bs"],
        n=len(rows),
        correct=sum(r["correct"] for r in rows),
        capped=sum(r["finish_reason"] == "length" for r in rows),
        mean_input=statistics.mean(r["n_in"] for r in rows),
        mean_output=tokens / len(rows),
        total_out=tokens,
        wall_s=wall,
        output_tps=tokens / wall,
        mean_ttft_ms=statistics.mean(r["ttft_ms"] for r in rows),
        mean_e2e_ms=statistics.mean(r["e2e_ms"] for r in rows),
        mean_tpot_ms=statistics.mean(tpots),
        weighted_tpot_ms=sum(r["end"] - r["first"] for r in rows if r["n_out"] > 1) * 1000 / (tokens - len(rows)),
        p50_tpot_ms=quantile(tpots, 0.5),
        p99_tpot_ms=quantile(tpots, 0.99),
        verify_steps=steps,
        draft_tokens=drafted,
        accepted=accepted,
        accept_length=1 + accepted / steps,
        out_per_verify=tokens / steps,
        acceptance_rate=accepted / drafted,
        verified_prompts=sum(r["prompt_checked"] for r in rows),
    )


def run_batch(args, questions, bs, *, warm=False):
    """Each lane refills with the same temperature until that stratum drains."""
    items = questions[: max(2, bs)] if warm else questions
    pools = [deque(items)] if bs == 1 else [deque(items[i::2]) for i in range(2)]
    lock, cancel, barrier = threading.Lock(), threading.Event(), threading.Barrier(bs)
    rows = []
    stem = ("warm" if warm else "bs") + str(bs)
    path = args.output / f"{stem}.jsonl"

    def run_lane(lane, stream):
        pool = pools[lane % len(pools)]
        try:
            with client() as session:
                barrier.wait(timeout=20)
                while not cancel.is_set():
                    with lock:
                        if not pool:
                            return
                        q = pool.popleft()
                    row = request(
                        session,
                        args.url,
                        args.model,
                        q,
                        bs,
                        cap=48 if warm else args.cap,
                        warm=warm,
                        budget=args.budget,
                        draft_depth=args.draft_depth,
                    )
                    row["lane"] = lane
                    with lock:
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        stream.flush()
                        rows.append(row)
                        if len(rows) == 1 or len(rows) % 10 == 0:
                            print(stem, len(rows), "/", len(items), "last tokens", row["n_out"], flush=True)
        except BaseException:
            cancel.set()
            raise

    with path.open("x") as stream, concurrent.futures.ThreadPoolExecutor(max_workers=bs) as executor:
        futures = [executor.submit(run_lane, lane, stream) for lane in range(bs)]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    if sorted(r["idx"] for r in rows) != [q["i"] for q in items]:
        raise RuntimeError("Duplicate or missing GSM8K item")
    result = summarize(rows)
    result.update(budget=args.budget, draft_depth=args.draft_depth)
    if result["verified_prompts"] != len(items) or result["peak_inflight"] != bs:
        raise RuntimeError(f"Could not verify the workload: {result}")
    for temp in (0.0, 0.5):
        group = [r for r in rows if r["temperature"] == temp]
        if group:
            result[f"T{temp}"] = summarize(group)
    print(stem, json.dumps({k: v for k, v in result.items() if not isinstance(v, dict)}), flush=True)
    return result


def counters(url):
    with client() as session:
        response = session.get(url + "/metrics", timeout=10)
        response.raise_for_status()
    counts = {}
    for key in COUNTERS:
        pattern = rf"^vllm:spec_decode_{key}_total(?:\{{[^}}]*\}})?\s+([\d.+eE-]+)"
        counts[key] = sum(int(float(v)) for v in re.findall(pattern, response.text, re.MULTILINE))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="glm53-tree")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", choices=[1, 2, 4, 8], default=[1, 2, 4, 8])
    parser.add_argument(
        "--budget", type=int, choices=GLM_TREE_BUDGETS, default=15, help="Server tree budget (default 15)"
    )
    parser.add_argument("--draft-depth", type=int, help="Server draft depth (default min(budget, 15))")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--cap", type=int, default=8192)
    args = parser.parse_args()
    if args.draft_depth is None:
        args.draft_depth = min(args.budget, 15)
    if not 1 <= args.draft_depth <= args.budget:
        parser.error("--draft-depth must be between 1 and --budget")
    if args.draft_depth == 1 and args.budget > GLM_CANDIDATE_SIZE:
        parser.error(f"--draft-depth must be at least 2 when --budget is above {GLM_CANDIDATE_SIZE}")
    args.output.mkdir(exist_ok=True, parents=True)
    questions = json.loads(args.inputs.read_bytes())[: args.limit]
    if [q["i"] for q in questions] != list(range(args.limit)) or args.limit < max(2, max(args.concurrency)):
        raise ValueError("Expected a contiguous prefix of the GSM8K test set")
    for bs in args.concurrency:
        run_batch(args, questions, bs, warm=True)
        before = counters(args.url)
        result = run_batch(args, questions, bs)
        after = counters(args.url)
        result["server_delta"] = {k: after[k] - before[k] for k in COUNTERS}
        expected = dict(
            num_drafts=result["verify_steps"],
            num_draft_tokens=result["draft_tokens"],
            num_accepted_tokens=result["accepted"],
        )
        result["counters_match"] = result["server_delta"] == expected
        result["input_sha256"] = hashlib.sha256(args.inputs.read_bytes()).hexdigest()
        (args.output / f"bs{bs}.json").write_text(json.dumps(result, indent=2) + "\n")
        if not result["counters_match"]:
            raise RuntimeError(f"Expected {expected}, server counters changed by {result['server_delta']}")


if __name__ == "__main__":
    main()
