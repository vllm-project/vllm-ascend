# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare tile and row reductions for request-major sampling masks on Atlas A2."""

import argparse
import json
import statistics
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch_npu
from vllm.triton_utils import triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.sample import sampling_mask


def _inputs(requests, slots, vocab, dtype):
    logits = torch.randn(requests * slots, vocab, dtype=dtype, device="npu")
    logits[:, ::7] = -torch.inf
    logits[:, 1] = torch.nan
    logits[:, 2] = torch.inf
    offsets = torch.arange(requests + 1, dtype=torch.int32, device="npu") * slots
    sampled = torch.arange(requests, dtype=torch.int32, device="npu") % slots + 1
    return logits, offsets, sampled, 512, slots


def _check(output, inputs):
    logits, _, sampled, _, slots = inputs
    keep = torch.isfinite(logits).cpu().numpy()
    active = np.arange(slots) < sampled.cpu().numpy()[:, None]
    keep[~active.ravel()] = False
    np.testing.assert_array_equal(output.counts.cpu().numpy(), keep.sum(axis=1))
    np.testing.assert_array_equal(output.packed_mask.cpu().numpy(), np.packbits(keep, axis=1, bitorder="little"))
    assert output.token_ids.shape == (len(keep), 0)


def _measure(inputs, profiles, mode, pairs, repeats):
    graphs = []
    outputs = []
    startup = []
    for profile in profiles:
        with patch.object(sampling_mask, "get_current_hardware_profile", lambda profile=profile: profile):
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            output = sampling_mask.sampling_mask_from_logits_npu(*inputs)
            torch.npu.synchronize()
            startup.append((time.perf_counter_ns() - start) / 1000)
            _check(output, inputs)
            for _ in range(5):
                sampling_mask.sampling_mask_from_logits_npu(*inputs)
            torch.npu.synchronize()
            if mode == "graph":
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    for _ in range(repeats):
                        output = sampling_mask.sampling_mask_from_logits_npu(*inputs)
                graphs.append(graph)
            outputs.append(output)

    samples = [[], []]
    for pair in range(pairs):
        for index in (0, 1) if pair % 2 == 0 else (1, 0):
            with patch.object(sampling_mask, "get_current_hardware_profile", lambda index=index: profiles[index]):
                start = time.perf_counter_ns()
                if graphs:
                    graphs[index].replay()
                else:
                    for _ in range(repeats):
                        outputs[index] = sampling_mask.sampling_mask_from_logits_npu(*inputs)
                torch.npu.synchronize()
                samples[index].append((time.perf_counter_ns() - start) / (1000 * repeats))
    for output in outputs:
        _check(output, inputs)
    return {
        name: {
            "first_call_us": first,
            "median_us": statistics.median(values),
            "mean_us": statistics.mean(values),
            "p95_us": float(np.percentile(values, 95)),
            "samples_us": values,
        }
        for name, first, values in zip(("baseline", "candidate"), startup, samples)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(20261225)
    profile = get_current_hardware_profile()
    capability = HardwareCapability.SAMPLING_MASK_VECTOR_COUNT
    assert profile.supports(capability)
    profiles = replace(profile, capabilities=profile.capabilities - {capability}), profile
    records = []
    for requests, slots, vocab, dtype in (
        (1, 1, 4097, torch.float32),
        (1, 1, 151936, torch.float32),
        (4, 1, 151936, torch.float32),
        (32, 1, 102400, torch.float32),
        (64, 1, 248320, torch.float32),
        (8, 4, 151937, torch.float32),
        (32, 4, 102400, torch.float32),
        (16, 4, 151936, torch.bfloat16),
        (16, 4, 151936, torch.float16),
    ):
        inputs = _inputs(requests, slots, vocab, dtype)
        for mode in ("eager", "graph"):
            for round_id in range(1, args.rounds + 1):
                result = _measure(inputs, profiles, mode, args.pairs, args.repeats)
                records.append(
                    dict(
                        requests=requests,
                        slots=slots,
                        vocab=vocab,
                        dtype=str(dtype),
                        mode=mode,
                        round=round_id,
                        **result,
                    )
                )
    data = {
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "triton": triton.__version__,
        "pairs": args.pairs,
        "repeats": args.repeats,
        "records": records,
    }
    args.output.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
