# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired one-card benchmark of the DeepSeek V4.1 packed vision aligner."""

import argparse
import json
import math
import statistics
import time
from functools import partial
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from vllm.models.deepseek_v4.common.vision import build_packed_merge_metadata

from vllm_ascend.models.deepseek_v41.vision import DeepseekV41Aligner, _merge_packed_patches


def baseline_merge(x, indices, mask):
    rows = indices.size(0)
    return (x[indices] * mask).view(rows, 9, -1).permute(0, 2, 1).reshape(rows, -1)


def paired_samples(baseline, candidate, pairs, iterations):
    functions = (baseline, candidate)
    for fn in functions:
        for _ in range(16):
            fn()
    values = ([], [])
    for pair in range(pairs):
        for index in (pair % 2, 1 - pair % 2):
            fn = functions[index]
            torch.npu.synchronize()
            begin = time.perf_counter_ns()
            for _ in range(iterations):
                fn()
            torch.npu.synchronize()
            values[index].append((time.perf_counter_ns() - begin) / (1000 * iterations))
    return values


def graph_call(fn):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = fn()

    def replay():
        graph.replay()
        return out

    return replay


def describe(samples):
    return {
        "mean_us": statistics.mean(samples),
        "median_us": statistics.median(samples),
        "p95_us": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
        "samples_us": samples,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=60)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    torch.manual_seed(1121)
    dtype = torch.bfloat16
    device = torch.device("npu")
    config = SimpleNamespace(vision_downsample_ratio=3, vision_dim=1024, hidden_size=5120)
    aligner = DeepseekV41Aligner(config).to(device=device, dtype=dtype)
    cases = [[(24, 24)], [(24, 48)], [(32, 35), (21, 39)], [(57, 59)] * 2, [(57, 59)] * 4]
    records = []
    for grids in cases:
        x = torch.randn((sum(h * w for h, w in grids), 1024), device=device, dtype=dtype)
        meta = build_packed_merge_metadata(grids, 3, device=device, dtype=dtype)
        idx, mask = meta["merge_idx"], meta["merge_mask"]

        old_merge = partial(baseline_merge, x, idx, mask)
        new_merge = partial(_merge_packed_patches, x, idx, mask)
        new_aligner = partial(aligner.forward_packed, x, **meta)

        def old_aligner(old_merge=old_merge):
            return aligner.w2(F.gelu(aligner.w1(old_merge())))

        for stage, old, new in (("merge", old_merge, new_merge), ("aligner", old_aligner, new_aligner)):
            old_result, new_result = old(), new()
            assert torch.equal(old_result.cpu().view(torch.int16), new_result.cpu().view(torch.int16))
            for mode in ("eager", "aclgraph"):
                old_fn, new_fn = (graph_call(old), graph_call(new)) if mode == "aclgraph" else (old, new)
                assert torch.equal(old_fn().cpu().view(torch.int16), new_fn().cpu().view(torch.int16))
                iterations = 12 if stage == "merge" else 6
                for run in range(1, args.rounds + 1):
                    baseline, candidate = paired_samples(old_fn, new_fn, args.pairs, iterations)
                    records.append(
                        dict(
                            grids=grids,
                            patches=x.size(0),
                            rows=idx.size(0),
                            stage=stage,
                            mode=mode,
                            round=run,
                            iterations=iterations,
                            baseline=describe(baseline),
                            candidate=describe(candidate),
                        )
                    )
    print(json.dumps(dict(device=torch.npu.get_device_name(0), torch=torch.__version__, seed=1121, records=records)))


if __name__ == "__main__":
    main()
