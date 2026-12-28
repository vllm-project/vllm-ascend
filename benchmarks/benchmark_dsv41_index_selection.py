# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare V4.1 index publication with fixed QLI results on a single NPU.

Run from the candidate checkout with --baseline pointing to the previous
attention/dsa_v41.py. Both variants use the installed postprocessing kernel.
"""

import argparse
import json
import runpy
import time
from statistics import mean, median
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.dsa_v41 import AscendDSAV41Impl
from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def make_step(impl_type, selected, positions, ratio, output):
    impl = impl_type.__new__(impl_type)
    impl.role = SimpleNamespace(
        has_long_context=True, is_index_source=True, is_candidate_source=False, uses_candidate_filter=False
    )
    impl.use_deepselect_indexer = False
    impl.topology = SimpleNamespace(candidate_topk_blocks=8, candidate_block_size=8)
    impl._read_index_cache = lambda attn, cache: (None, cache)
    shared = SimpleNamespace(
        topk_indices=output,
        candidates=torch.empty((selected.shape[0], 1, 8), dtype=torch.int32, device=selected.device),
        candidate_lengths=None,
        topk_lengths=None,
    )

    def select_projected(*args, indices_output, **kwargs):
        return prepare_indexer_indices(selected, positions, ratio, indices_output=indices_output), None

    attn = SimpleNamespace(shared_state=shared, indexer=SimpleNamespace(select_projected=select_projected))
    prepared = SimpleNamespace(query=None, weights=None, quantized_query=None, query_scale=None, quantize_done=None)
    metadata = SimpleNamespace(indexer=SimpleNamespace(cache=None))

    def step():
        return impl._select_sparse_indices(attn, positions, metadata, prepared_indexer=prepared)

    return step


def capture(step):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = step()

    def replay():
        graph.replay()
        return output

    return replay


def measure(step, iterations):
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(iterations):
        step()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / (iterations * 1000)


def summarize(samples):
    return {"median": median(samples), "mean": mean(samples), "p95": sorted(samples)[(95 * len(samples) - 1) // 100]}


def benchmark(baseline, tokens, ratio, mode, args):
    selected = torch.randint(-1, 4096, (tokens, 512), dtype=torch.int32, device="npu")
    positions = torch.full((tokens,), 8191, dtype=torch.int64, device="npu")
    # Keep the output address identical across both captures. Clear it before
    # each correctness check so a stale result cannot satisfy the assertion.
    output = torch.empty_like(selected)
    steps = [make_step(impl, selected, positions, ratio, output) for impl in (baseline, AscendDSAV41Impl)]
    for step in steps:
        for _ in range(10):
            step()
    torch.npu.synchronize()
    if mode == "graph":
        steps = [capture(step) for step in steps]
    for offset in (8191, 511):
        positions.fill_(offset)
        selected[:, 0].fill_(offset // ratio)
        valid = (selected.cpu() >= 0) & (selected.cpu() < (offset + 1) // ratio)
        expected = selected.cpu().masked_fill(~valid, torch.iinfo(torch.int32).max).sort(dim=1).values
        expected.masked_fill_(expected == torch.iinfo(torch.int32).max, -1)
        for step in steps:
            output.fill_(-2)
            torch.testing.assert_close(step().cpu(), expected, atol=0, rtol=0)
    for iteration in range(args.rounds):
        samples = [[], []]
        for pair in range(args.pairs):
            first = pair % 2
            for index in (first, 1 - first):
                samples[index].append(measure(steps[index], args.iterations))
        before, after = map(summarize, samples)
        print(
            json.dumps(
                dict(
                    tokens=tokens,
                    topk=512,
                    ratio=ratio,
                    mode=mode,
                    round=iteration + 1,
                    pairs=args.pairs,
                    iterations=args.iterations,
                    baseline_us=before,
                    candidate_us=after,
                    reduction_pct=100 * (1 - after["median"] / before["median"]),
                )
            ),
            flush=True,
        )
    for step in steps:
        torch.testing.assert_close(step().cpu(), expected, atol=0, rtol=0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=60)
    parser.add_argument("--iterations", type=int, default=16)
    args = parser.parse_args()
    baseline = runpy.run_path(args.baseline)["AscendDSAV41Impl"]
    torch.manual_seed(41)
    torch.npu.set_device(0)
    init_device_properties_triton()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for ratio in (1, 2):
            for tokens in (1, 32, 128, 512, 2048):
                for mode in ("eager", "graph"):
                    benchmark(baseline, tokens, ratio, mode, args)


if __name__ == "__main__":
    main()
