# SPDX-License-Identifier: Apache-2.0
"""Run either stock or panel weights on the same fixed, nested ShareGPT batches."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

DEFAULT_SIZES = (128, 256, 384, 512)
SIZES = (64, *DEFAULT_SIZES)


def prompts(path, count):
    selected = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["split"] != "measurement" or row["wave"] != 1:
            continue
        i = row["index_in_wave"]
        if not 0 <= i < count:
            continue
        if i in selected or hashlib.sha256(row["prompt"].encode()).hexdigest() != row["prompt_sha256"]:
            raise ValueError(f"Invalid prompt at {i}")
        selected[i] = row["prompt"]
    if len(set(selected.values())) != count:
        raise ValueError(f"Expected {count} distinct measurement prompts in wave 1")
    return [selected[i] for i in range(count)]


def model_args(panel):
    # Keep the graph pool fixed even when measuring a subset of the batch sizes.
    sizes = sorted({width * c for c in SIZES for width in (7, 8)})
    return dict(
        worker_cls="decode_worker.DecodeWorker",
        tensor_parallel_size=8,
        data_parallel_size=1,
        enable_expert_parallel=True,
        max_model_len=8192,
        kernel_config=dict(enable_jit_warmup=False),
        safetensors_load_strategy="lazy",
        model_loader_extra_config=dict(enable_multithread_load=True, num_threads=32),
        max_num_seqs=512,
        max_num_batched_tokens=8192,
        max_num_scheduled_tokens=5120,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        async_scheduling=True,
        block_size=128,
        quantization="ascend",
        seed=0,
        tokenizer_mode="deepseek_v41",
        limit_mm_per_prompt={"image": 0},
        engram_config={"cpu_offload": True},
        swa_bounded_replay=False,
        disable_log_stats=False,
        speculative_config=dict(
            method="dspark", num_speculative_tokens=7, enforce_eager=False, enable_adaptive_verification=False
        ),
        compilation_config=dict(
            cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=max(sizes)
        ),
        additional_config=dict(
            enable_fused_mc2=1,
            enable_w4a8_weight_prepack=panel,
            enable_cpu_binding=True,
            enable_flashcomm1=True,
            enable_shared_expert_dp=True,
            multistream_dsv4_dsa_overlap=True,
            ascend_compilation_config=dict(enable_npugraph_ex=True, enable_static_kernel=False),
        ),
    )


def verify(directory, size, profile, panel):
    windows = [json.loads((directory / f"rank{r}/window.json").read_text()) for r in range(8)]
    counts = np.zeros((30, 40, 384), dtype=np.int32)
    seen = np.zeros((40, 384), dtype=bool)
    for r, data in enumerate(windows):
        if (data["state"], data["rank"], data["size"], data["profile"], data["panel"]) != (
            "complete",
            r,
            size,
            profile,
            panel,
        ):
            raise RuntimeError(f"Invalid capture at rank {r}")
        if len(data["steps"]) != 30 or data["steps"] != windows[0]["steps"]:
            raise RuntimeError("Unmatched step or graph sequence")
        expected = [["target", 8 * size, "FULL"], ["draft", 7 * size, "FULL"]]
        for step, record in enumerate(data["steps"], start=1):
            if (
                record["graphs"] != expected
                or record["step"] != step
                or record["request_hash"] != data["steps"][0]["request_hash"]
            ):
                raise RuntimeError(f"Invalid graph or request set at rank {r}, step {step}")
        if not profile:
            continue
        part = np.load(directory / f"rank{r}/expert_counts.npy")
        if part.shape != (30, 40, 48) or part.min() < 0 or part.max() > size * 8:
            raise RuntimeError("Invalid local expert counts")
        for layer in range(40):
            ids = data["expert_ids"][str(layer)]
            if len(set(ids)) != 48 or min(ids) < 0 or max(ids) >= 384 or seen[layer, ids].any():
                raise RuntimeError("Duplicate expert placement")
            seen[layer, ids] = True
            counts[:, layer, ids] = part[:, layer, :]
    if profile:
        if not seen.all() or not np.all(counts.sum(axis=2) == 48 * size):
            raise RuntimeError("Expected exactly six valid routes per Target token in every layer")
        np.save(directory / "global_counts.npy", counts)
    cycles = np.array([w["cycle_ms"] for w in windows])
    if cycles.shape != (8, 30) or not (np.isfinite(cycles) & (cycles > 0)).all():
        raise RuntimeError("Invalid device events")
    return dict(rank_mean_ms=cycles.mean(axis=1).tolist(), median_rank_mean_ms=statistics.median(cycles.mean(axis=1)))


def metrics(llm):
    return {m.name: m.value for m in llm.get_metrics() if "spec_decode" in m.name and hasattr(m, "value")}


def run(args, inputs, config):
    from vllm import LLM, SamplingParams

    panel = args.layout == "panel"
    llm = LLM(model=str(args.model), **config)
    params = SamplingParams(temperature=0, seed=42, max_tokens=args.output_tokens, ignore_eos=True, detokenize=False)
    probe = llm.generate(inputs[:4], SamplingParams(temperature=0, seed=42, max_tokens=32, ignore_eos=True))
    (args.out / "probe.json").write_text(json.dumps([list(row.outputs[0].token_ids) for row in probe]))
    warmup = SamplingParams(temperature=0, seed=42, max_tokens=32, ignore_eos=True, detokenize=False)
    for profile in (False, True):
        for size in args.sizes:
            if not profile:
                warm = llm.generate(inputs[:size], warmup, use_tqdm=False)
                if len(warm) != size or any(len(row.outputs[0].token_ids) != warmup.max_tokens for row in warm):
                    raise RuntimeError(f"Incomplete warmup for batch size {size}")
            for trial in range(1 if profile else args.repeat):
                directory = args.out / ("profile" if profile else f"time{trial}") / f"c{size}"
                directory.mkdir(parents=True)
                before = metrics(llm)
                llm.collective_rpc("arm_decode", args=(str(directory), size, profile, panel))
                start = time.monotonic()
                outputs = llm.generate(inputs[:size], params, use_tqdm=False)
                duration = time.monotonic() - start
                state = llm.collective_rpc("finish_decode")
                (directory / "status.json").write_text(json.dumps(state))
                if len(state) != 8 or any(s["state"] != "complete" for s in state):
                    raise RuntimeError(f"Missing full 100+30 steady-state window: {directory}")
                tokens = [list(row.outputs[0].token_ids) for row in outputs]
                if len(tokens) != size or any(len(row) != params.max_tokens for row in tokens):
                    raise RuntimeError("Output workload changed")
                np.save(directory / "output_ids.npy", np.array(tokens, dtype=np.int32))
                result = verify(directory, size, profile, panel)
                result.update(
                    wave_seconds=duration,
                    wave_tokens_per_sec=size * params.max_tokens / duration,
                    spec_delta={k: v - before.get(k, 0) for k, v in metrics(llm).items()},
                )
                (directory / "summary.json").write_text(json.dumps(result, indent=2))
                print(directory, result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--layout", choices=("stock", "panel"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=DEFAULT_SIZES)
    parser.add_argument(
        "--output-tokens", type=int, default=1536, help="Fixed length including headroom for late arrivals"
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.model = args.model.resolve()
    if args.repeat < 1 or args.output_tokens < 1048 or not (args.model / "config.json").is_file():
        parser.error("Check --model, --repeat and --output-tokens (at least 131 rounds of 8)")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("--sizes must contain distinct batch sizes")
    inputs = prompts(args.pool, max(args.sizes))
    config = model_args(args.layout == "panel")
    manifest = dict(
        model=str(args.model),
        config=config,
        repeat=args.repeat,
        sizes=args.sizes,
        output_tokens=args.output_tokens,
        prompts=[hashlib.sha256(t.encode()).hexdigest() for t in inputs],
    )
    if not args.execute:
        plan = dict(manifest, prompts=len(inputs), first_hash=manifest["prompts"][0])
        print(json.dumps(plan, indent=2))
        return
    args.out.mkdir(parents=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    run(args, inputs, config)


if __name__ == "__main__":
    main()
