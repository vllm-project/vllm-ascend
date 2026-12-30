# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare fused categorical sampling with and without the A2 greedy-row shortcut."""

import argparse
import json
import statistics
import time
from dataclasses import replace
from functools import partial
from unittest.mock import patch

import torch
import torch_npu
from vllm.triton_utils import triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.sample import categorical_sample as sampling_module


def _capture(call, profile, repeats):
    graph = torch.npu.NPUGraph()
    with patch.object(sampling_module, "get_current_hardware_profile", lambda: profile):  # noqa: SIM117
        with torch.npu.graph(graph):
            for _ in range(repeats):
                output = call()
    return graph, output


def _paired_samples(calls, profiles, mode, pairs, repeats):
    graphs = [_capture(call, profile, repeats) for call, profile in zip(calls, profiles)] if mode == "graph" else []
    samples = [[], []]
    for pair in range(pairs):
        for index in (0, 1) if pair % 2 == 0 else (1, 0):
            with patch.object(sampling_module, "get_current_hardware_profile", lambda index=index: profiles[index]):
                start = time.perf_counter_ns()
                if graphs:
                    graphs[index][0].replay()
                else:
                    for _ in range(repeats):
                        calls[index]()
                torch.npu.synchronize()
                samples[index].append((time.perf_counter_ns() - start) / (1000 * repeats))
    if graphs:
        torch.testing.assert_close(graphs[0][1], graphs[1][1], rtol=0, atol=0)
    return samples


def _summary(samples):
    ordered = sorted(samples)
    return {
        "median_us": statistics.median(samples),
        "mean_us": statistics.mean(samples),
        "p95_us": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=35)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(34568)
    profile = get_current_hardware_profile()
    vector_cores = sampling_module._get_vectorcore_num()
    capability = HardwareCapability.FUSED_CATEGORICAL_SKIP_GREEDY_MASS
    assert profile.supports(capability)
    original_profile = replace(profile, capabilities=profile.capabilities - {capability})
    profiles = original_profile, profile
    shapes = (
        (1, 151936, "greedy", torch.float32, False),
        (4, 151936, "greedy", torch.float32, False),
        (16, 102400, "greedy", torch.float32, False),
        (64, 151936, "greedy", torch.float32, False),
        (16, 151936, "greedy", torch.float32, True),
        (64, 102400, "greedy", torch.float32, True),
        (4, 151936, "mixed", torch.float32, False),
        (32, 151936, "mixed", torch.float32, False),
        (64, 32000, "mixed", torch.float32, True),
        (16, 102400, "random", torch.float32, False),
        (96, 102400, "random", torch.float32, False),
    )
    results = []
    for rows, vocab_size, kind, dtype, cache_enabled in shapes:
        logits = torch.randn(rows, vocab_size, device="npu", dtype=dtype)
        mapping = torch.arange(rows, device="npu", dtype=torch.int32)
        temp = torch.full((rows,), 0.0 if kind == "greedy" else 0.85, device="npu")
        if kind == "mixed":
            temp[::2] = 0.0
        seed = torch.arange(rows, device="npu", dtype=torch.int64) + 9871223
        pos = torch.arange(rows, device="npu", dtype=torch.int64) + 75
        caches = tuple(
            torch.empty(rows, 1, vocab_size, device="npu", dtype=dtype) if cache_enabled else None for _ in profiles
        )
        columns = torch.zeros(rows, dtype=torch.int32, device="npu") if cache_enabled else None
        calls = tuple(
            partial(
                sampling_module.categorical_sample,
                logits,
                mapping,
                temp,
                seed,
                pos,
                True,
                True,
                logits_cache=cache,
                logits_cache_col=columns,
            )
            for cache in caches
        )
        for call, setting in zip(calls, profiles):
            with patch.object(sampling_module, "get_current_hardware_profile", lambda setting=setting: setting):
                for _ in range(5):
                    call()
        torch.npu.synchronize()
        for mode in ("eager", "graph"):
            for round_idx in range(args.rounds):
                pos.add_(1)
                outputs = []
                for call, setting in zip(calls, profiles):
                    with patch.object(sampling_module, "get_current_hardware_profile", lambda setting=setting: setting):
                        outputs.append(call())
                torch.testing.assert_close(*outputs, rtol=0, atol=0)
                for cache in caches:
                    if cache is not None:
                        torch.testing.assert_close(cache[:, 0], logits, rtol=0, atol=0)
                before, after = _paired_samples(calls, profiles, mode, args.pairs, args.repeats)
                base, candidate = _summary(before), _summary(after)
                record = {
                    "rows": rows,
                    "vocab_size": vocab_size,
                    "kind": kind,
                    "dtype": str(dtype),
                    "draft_cache": cache_enabled,
                    "fast_path": rows <= vector_cores,
                    "mode": mode,
                    "round": round_idx + 1,
                    "baseline": base,
                    "candidate": candidate,
                    "median_reduction_pct": 100 * (1 - candidate["median_us"] / base["median_us"]),
                }
                results.append(record)
                print(json.dumps(record), flush=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "settings": vars(args),
                "environment": {
                    "torch": torch.__version__,
                    "torch_npu": torch_npu.__version__,
                    "triton": triton.__version__,
                    "device": torch.npu.get_device_name(0),
                },
                "records": results,
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()
