# SPDX-License-Identifier: Apache-2.0
r"""Manual Ascend test for vllm-project/vllm-ascend#13746. No model downloads.

    python tests/e2e/common/qwen3_5_dcp.py --cards 8 --tp 4 8
    python tests/e2e/common/qwen3_5_dcp.py --run --cards 8 --tp 4 8 --dense /models/Qwen3.5-0.8B \
        --moe /models/Qwen3.5-35B-A3B --out results

Use a Linux host with matching vLLM and vLLM Ascend builds, CANN, and local
snapshots. Set device visibility before launch. --with-mtp adds a second sweep.
Each launch runs at concurrency 1 with chunked prefill. TP must divide the
query-head count, and DCP must divide TP. By default, check a complete
DCP 1 baseline and the specific rejection expected for every DCP probe.
Use --require-generation only when testing a backend with GQA support:
eligible candidates must then match the baseline, while invalid layouts
must still fail at the topology check. A sampled mismatch only measures
reproducibility. Expected rejections never provide accuracy data.
"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import traceback
from contextlib import suppress
from importlib.metadata import version
from itertools import zip_longest
from pathlib import Path

MODELS = {
    "dense": ("Qwen/Qwen3.5-0.8B", "Qwen3_5ForConditionalGeneration", 8, 1024, 24),
    "moe": ("Qwen/Qwen3.5-35B-A3B", "Qwen3_5MoeForConditionalGeneration", 16, 2048, 40),
}
PROMPTS = {
    "en": "The capital of France is",
    "zh": "请用一句话解释什么是深度学习。",
    "code": "def add(a: int, b: int) -> int:\n    return",
}
TEMPERATURES = {"greedy": 0.0, "sample": 0.7}
REJECTION = "Decode Context Parallelism (DCP) is not supported for GQA/MQA models with this attention backend."
KV_HEADS = 2
SEED = 42


def plan(models, cards, tps, dcps, with_mtp, require_generation=False):
    for model in models:
        for tp in sorted(set(tps)):
            targets = [d for d in sorted(set(dcps)) if tp % d == 0]
            if tp > cards or MODELS[model][2] % tp or not targets:
                continue
            for mtp in [False, True] if with_mtp else [False]:
                for dcp in [1, *targets]:
                    # PCP is 1. Neither model opts into vLLM's multi-KV-head DCP.
                    if dcp == 1:
                        probe, expected = "baseline", "GENERATED"
                    elif dcp > tp // KV_HEADS:
                        probe, expected = "topology", "TOPOLOGY_REJECTED"
                    else:
                        probe = "candidate"
                        expected = "GENERATED" if require_generation else "PLATFORM_REJECTED"
                    yield dict(model=model, tp=tp, dcp=dcp, mtp=mtp, probe=probe, expected_status=expected)


def topology_error(tp, dcp):
    # Match verify_with_parallel_config for these head counts and PCP 1.
    if tp <= KV_HEADS:
        return (
            f"Decode context parallelism for GQA/MQA requires `--tensor-parallel-size` ({tp}) to be "
            f"greater than the model's total number of KV heads ({KV_HEADS}) when "
            f"`--decode-context-parallel-size` ({dcp}) > `--prefill-context-parallel-size` (1). "
            "Increase `--tensor-parallel-size` or reduce `--decode-context-parallel-size`."
        )
    return (
        f"`--decode-context-parallel-size` ({dcp}) exceeds the maximum supported value ({tp // KV_HEADS}) "
        f"for `--tensor-parallel-size` ({tp}), `--prefill-context-parallel-size` (1), and {KV_HEADS} model KV heads."
    )


def startup_status(job, exc):
    if job["dcp"] == 1 or not isinstance(exc, ValueError):
        return "ERROR"
    # VllmConfig can wrap a validator's ValueError in a Pydantic ValidationError.
    if hasattr(exc, "errors"):
        errors = exc.errors()
        if len(errors) != 1 or errors[0]["type"] != "value_error":
            return "ERROR"
        exc = errors[0].get("ctx", {}).get("error")
        if not isinstance(exc, ValueError):
            return "ERROR"
    if str(exc) == REJECTION:
        return "PLATFORM_REJECTED"
    if job["probe"] == "topology" and str(exc) == topology_error(job["tp"], job["dcp"]):
        return "TOPOLOGY_REJECTED"
    return "ERROR"


def compare(reference, candidate):
    if not reference or not candidate or reference["prompt_sha256"] != candidate["prompt_sha256"]:
        return {"status": "NOT_COMPARABLE"}
    a, b = reference["generated"], candidate["generated"]
    if not a or not b:
        return {"status": "NOT_COMPARABLE"}
    different = [i for i, (left, right) in enumerate(zip_longest(a, b)) if left != right]
    return {
        "status": "MATCH" if not different else "MISMATCH",
        "first_difference_0based": different[0] if different else None,
        "positional_match_rate": 1 - len(different) / max(len(a), len(b)),
        "lengths": [len(a), len(b)],
    }


def inputs(tokenizer, lengths):
    filler = tokenizer.encode("Record 42. The sample is blue. 样本为蓝色。\n", add_special_tokens=False)
    for name, text in PROMPTS.items():
        tail = tokenizer.encode("\n" + text, add_special_tokens=False)
        yield f"{name}/short", tail
        for size in lengths:
            padding = size - len(tail)
            if padding < 0 or not filler:
                raise ValueError("Input length cannot accommodate the prompt")
            yield f"{name}/{size}", (filler * (padding // len(filler) + 1))[:padding] + tail


def infer(job, result):
    import torch_npu
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform

    tp, dcp = job["tp"], job["dcp"]
    if current_platform.device_type != "npu" or torch_npu.npu.device_count() < tp:
        raise RuntimeError(f"Ascend platform with at least {tp} visible devices required")
    result["versions"] = {p: version(p) for p in ("vllm", "vllm-ascend", "torch", "torch-npu")}
    result["hardware"] = torch_npu.npu.get_device_name(0)
    result["stage"] = "startup"
    llm = LLM(
        model=job["path"],
        dtype="bfloat16",
        # All prompts are text. The 0.8B vision tower has 12 heads, which
        # cannot be split over TP 8 when vLLM constructs the tower.
        language_model_only=True,
        mm_encoder_tp_mode="data",
        generation_config="vllm",
        tensor_parallel_size=tp,
        decode_context_parallel_size=dcp,
        distributed_executor_backend="mp",
        max_model_len=max(job["lengths"]) + job["tokens"],
        max_num_seqs=1,
        max_num_batched_tokens=2048,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        seed=SEED,
        trust_remote_code=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1} if job["mtp"] else None,
    )
    result["stage"] = "effective_config"
    cfg = llm.llm_engine.vllm_config
    parallel = cfg.parallel_config
    result["effective"] = {
        "tp": parallel.tensor_parallel_size,
        "dcp": parallel.decode_context_parallel_size,
        "chunked": cfg.scheduler_config.enable_chunked_prefill,
        "encoder_tp_mode": cfg.model_config.multimodal_config.mm_encoder_tp_mode,
        "speculative_method": getattr(cfg.speculative_config, "method", None),
    }
    if result["effective"] != {
        "tp": tp,
        "dcp": dcp,
        "chunked": True,
        "encoder_tp_mode": "data",
        "speculative_method": "mtp" if job["mtp"] else None,
    }:
        raise RuntimeError("Runtime changed requested settings")
    result["stage"] = "generation"
    for name, ids in inputs(llm.get_tokenizer(), job["lengths"]):
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        for mode, temperature in TEMPERATURES.items():
            key = f"{name}/{mode}"
            result["current"] = key
            params = SamplingParams(temperature=temperature, seed=SEED, max_tokens=job["tokens"], min_tokens=1)
            (request,) = llm.generate([{"prompt_token_ids": ids}], sampling_params=params, use_tqdm=False)
            (output,) = request.outputs
            if output.finish_reason not in ("stop", "length"):
                raise RuntimeError(f"{key}: unexpected finish reason {output.finish_reason!r}")
            if not request.finished or list(request.prompt_token_ids) != ids or not output.token_ids:
                raise RuntimeError(f"{key}: unfinished, altered input, or no generated tokens")
            result["cases"][key] = {
                "input_count": len(ids),
                "prompt_sha256": digest,
                "generated": list(output.token_ids),
                "finish_reason": output.finish_reason,
            }
    result.pop("current")
    result.update(stage="done", status="GENERATED")


def worker(job, output):
    result = {"status": "ERROR", "stage": "environment", "cases": {}}
    try:
        infer(job, result)
    except Exception as exc:
        traceback.print_exc()
        result["error"] = f"{type(exc).__name__}: {exc}"
        if result["stage"] == "startup":
            result["status"] = startup_status(job, exc)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


def launch(job, root):
    tag = "{model}-tp{tp}-dcp{dcp}-mtp{mtp}".format(**job)
    output = root / f"{tag}.json"
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        VLLM_NO_USAGE_STATS="1",
    )
    with (root / f"{tag}.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--run", "--worker", str(output)],
            env=env,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            process.communicate(json.dumps(job).encode(), timeout=job["timeout"])
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            return {"status": "TIMEOUT", "cases": {}}
    if process.returncode or not output.is_file():
        return {"status": "PROCESS_ERROR", "returncode": process.returncode, "cases": {}}
    return json.loads(output.read_text(encoding="utf-8"))


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="store_true", help="launch on real NPUs instead of printing the plan")
    p.add_argument("--cards", type=int, help="maximum visible cards (plan defaults to 8)")
    p.add_argument("--tp", type=int, nargs="+", choices=(2, 4, 8, 16))
    p.add_argument("--dcp", type=int, nargs="+", choices=(2, 4, 8), default=[2, 4, 8])
    p.add_argument("--lengths", type=int, nargs="+", choices=(4096, 16384, 65536), default=[4096, 16384, 65536])
    p.add_argument("--with-mtp", action="store_true")
    p.add_argument("--require-generation", action="store_true", help="require token matches on eligible DCP layouts")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--timeout", type=int, default=1800, help="seconds per engine launch including generation")
    p.add_argument("--out", type=Path, default=Path("results"), help="new directory, must not already exist")
    for name, (model, *_) in MODELS.items():
        p.add_argument(f"--{name}", type=Path, help=f"local snapshot of {model}")
    args = p.parse_args()
    selected = {m: getattr(args, m) for m in MODELS if getattr(args, m)}
    if args.run and (not selected or args.cards is None or not sys.platform.startswith("linux")):
        p.error("--run requires Linux, --cards, and at least one local snapshot (--dense or --moe)")
    args.cards = 8 if args.cards is None else args.cards
    if args.cards < 2 or min(args.timeout, args.tokens) < 1 or (args.tp and max(args.tp) > args.cards):
        p.error("Require 2 <= TP <= cards and positive --timeout and --tokens")
    args.lengths = sorted(set(args.lengths))
    tps = args.tp or ([2] if args.cards < 4 else [4, 8])
    jobs = list(plan(selected or MODELS, args.cards, tps, args.dcp, args.with_mtp, args.require_generation))
    if not jobs or set(selected or MODELS) != {j["model"] for j in jobs}:
        p.error("No valid multi-card TP/DCP combination for at least one selected model")
    if args.require_generation and not any(j["probe"] == "candidate" for j in jobs):
        p.error("--require-generation needs at least one eligible DCP candidate")
    if args.run:
        for name, path in selected.items():
            model, arch, heads, hidden, layers = MODELS[name]
            if not (path / "config.json").is_file() or not any(path.glob("*.safetensors")):
                p.error(f"Missing local config or safetensors for {model}")
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            text = config.get("text_config", {})
            keys = ("num_attention_heads", "num_key_value_heads", "hidden_size", "num_hidden_layers")
            if arch not in config.get("architectures", []) or tuple(text.get(k) for k in keys) != (
                heads,
                KV_HEADS,
                hidden,
                layers,
            ):
                p.error(f"Unexpected architecture or model dimensions for {model}")
        for job in jobs:
            path = selected[job["model"]].resolve()
            job.update(path=str(path), config_sha256=hashlib.sha256((path / "config.json").read_bytes()).hexdigest())
    for job in jobs:
        job.update(lengths=args.lengths, tokens=args.tokens, timeout=args.timeout)
    return args, jobs


def main():
    args, jobs = parse()
    case_keys = [
        f"{name}/{length}/{mode}" for name in PROMPTS for length in ["short", *args.lengths] for mode in TEMPERATURES
    ]
    report = {
        "mode": "generation" if args.require_generation else "regression",
        "passed": None,
        "models": {j["model"]: MODELS[j["model"]][0] for j in jobs},
        "cards": args.cards,
        "unplanned_dcp": sorted(set(args.dcp) - {j["dcp"] for j in jobs}),
        "seed": SEED,
        "temperatures": TEMPERATURES,
        "case_keys": case_keys,
        "planned": jobs,
        "results": [],
    }
    if not args.run:
        print(json.dumps(report, indent=2))
        return 0
    args.out.mkdir(parents=True, exist_ok=False)
    summary = args.out / "summary.json"
    summary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    passed = not report["unplanned_dcp"]
    baselines = {}
    for job in jobs:
        print("Starting", job["model"], "TP", job["tp"], "DCP", job["dcp"], "MTP", job["mtp"], flush=True)
        result = launch(job, args.out)
        current = result.pop("cases")
        complete = (
            result["status"] == "GENERATED"
            and set(current) == set(case_keys)
            and all(case["generated"] for case in current.values())
        )
        if not complete:
            current = {}
        group = (job["model"], job["tp"], job["mtp"])
        if job["probe"] == "baseline":
            baselines[group] = current
            ok = complete
        else:
            baseline = baselines.get(group, {})
            if job["expected_status"] == "GENERATED":
                comparisons = {k: compare(baseline.get(k), current.get(k)) for k in case_keys}
                result["vs_dcp1"] = comparisons
                ok = all(c["status"] == "MATCH" for c in comparisons.values())
            else:
                ok = bool(baseline) and result.get("stage") == "startup" and result["status"] == job["expected_status"]
        passed &= ok
        report["results"].append({**job, **result, "passed": ok})
        if len(report["results"]) == len(jobs):
            report["passed"] = passed
        summary.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(result["status"], summary, flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1:3] == ["--run", "--worker"]:
        worker(json.load(sys.stdin), Path(sys.argv[3]))
    else:
        sys.exit(main())
