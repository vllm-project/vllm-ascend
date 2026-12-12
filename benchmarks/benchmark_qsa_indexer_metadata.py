# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Compare Torch and fused Triton construction of the two QSA side caches.

Eager event timings include gaps between operator submissions. Graph timings
cover replay after warmup and capture. Both exclude runner orchestration, input
allocation, correctness checks, and JIT compilation.
"""

import argparse
import json
import statistics
from collections.abc import Callable
from dataclasses import replace

import torch
import torch_npu  # noqa: F401
from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch
from vllm.v1.attention.backend import CommonAttentionMetadata

from vllm_ascend.ops.triton.qwen4_exp.qsa_indexer_metadata import (
    QSAIndexerCacheOutput,
    build_qsa_indexer_metadata,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def case_shape(value: str) -> tuple[int, int]:
    try:
        requests, query_tokens = value.lower().split("x")
        return positive_int(requests), positive_int(query_tokens)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        raise argparse.ArgumentTypeError("expected REQUESTSxQUERY_TOKENS, e.g. 32x4") from exc


def make_cache(
    common: CommonAttentionMetadata, *, ring_size: int, ratio: int, storage_block_size: int
) -> QSAIndexerCacheOutput:
    rows = common.num_actual_tokens
    slots = common.slot_mapping
    return QSAIndexerCacheOutput(
        block_table=common.block_table_tensor,
        common_slots=slots,
        token_to_req=torch.empty(rows, dtype=torch.int32, device=slots.device),
        logical_positions=torch.empty_like(slots),
        slot_mapping=torch.empty_like(slots),
        ring_size=ring_size,
        compress_ratio=ratio,
        storage_block_size=storage_block_size,
    )


def make_benchmark(
    requests: int,
    query_tokens: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[Callable, Callable]:
    live = requests * query_tokens
    total_requests = requests + args.pad_requests
    rows = total_requests * query_tokens
    ratio = args.compress_ratio
    storage_size = args.storage_block_size
    starts = (torch.arange(total_requests + 1, dtype=torch.int32) * query_tokens).clamp_max_(live)
    seq_lens = args.context_tokens + query_tokens + torch.arange(requests, dtype=torch.int32) % ratio
    max_seq_len = args.context_tokens + query_tokens + min(requests, ratio) - 1
    seq_lens = torch.cat((seq_lens, seq_lens.new_zeros(args.pad_requests))).to(device)
    slots = torch.arange(rows, dtype=torch.int64, device=device)
    slots[live:] = -1
    raw_table = torch.arange(1, total_requests + 1, dtype=torch.int32, device=device).view(-1, 1)
    raw_table[requests:] = 0
    columns = (max_seq_len + ratio * storage_size - 1) // (ratio * storage_size)
    compressed_table = torch.arange(1, total_requests * columns + 1, dtype=torch.int32, device=device).view(
        total_requests, columns
    )
    compressed_table[requests:] = -1

    raw_common = CommonAttentionMetadata(
        query_start_loc=starts.to(device),
        query_start_loc_cpu=starts[: requests + 1],
        seq_lens=seq_lens,
        num_reqs=total_requests,
        num_actual_tokens=rows,
        max_query_len=query_tokens,
        max_seq_len=max_seq_len,
        block_table_tensor=raw_table,
        slot_mapping=slots,
    )
    compressed_common = replace(raw_common, block_table_tensor=compressed_table)
    raw = make_cache(raw_common, ring_size=args.ring_size, ratio=1, storage_block_size=args.ring_size)
    compressed = make_cache(compressed_common, ring_size=0, ratio=ratio, storage_block_size=storage_size)

    owners = []
    for common, output in ((raw_common, raw), (compressed_common, compressed)):
        reference = make_cache(
            common,
            ring_size=output.ring_size,
            ratio=output.compress_ratio,
            storage_block_size=output.storage_block_size,
        )
        visible = torch.empty_like(reference.token_to_req)
        # Same work-buffer size as the original QSAIndexerMetadataBuilder.
        work_rows = (rows + (ratio - 1) * total_requests) // ratio
        work = None if output.ring_size else torch.empty((work_rows, 2), dtype=torch.int32, device=device)
        owners.append((common, reference, visible, work))

    def torch_pair():
        for common, output, visible, work in owners:
            # A real step gets fresh common metadata for each cache group.
            common._token_to_req_indices_cache = None
            _build_qsa_metadata_torch(
                common,
                output.token_to_req,
                output.logical_positions,
                visible,
                output.slot_mapping,
                storage_block_size=output.storage_block_size,
                compress_ratio=output.compress_ratio,
                circular_buffer_size=output.ring_size,
                k_work_metadata_buffer=work,
                request_capacity=total_requests if work is not None else None,
            )

    def fused_pair():
        build_qsa_indexer_metadata(raw_common, live, raw, compressed)

    torch_pair()
    fused_pair()
    for actual, (_, expected, _, _) in zip((raw, compressed), owners):
        for field in ("token_to_req", "logical_positions", "slot_mapping"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
    return torch_pair, fused_pair


def capture(fn: Callable, count: int) -> torch.npu.NPUGraph:
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        for _ in range(count):
            fn()
    return graph


def time_pair(torch_pair: Callable, fused_pair: Callable, args: argparse.Namespace) -> tuple[float, float]:
    for _ in range(args.warmup):
        torch_pair()
        fused_pair()
    torch.npu.synchronize()

    calls = (torch_pair, fused_pair)
    ops_per_call = 1
    if args.mode == "graph":
        # Amplify small kernels per replay and exclude graph construction.
        graphs = tuple(capture(fn, args.graph_batch) for fn in calls)
        calls = tuple(graph.replay for graph in graphs)
        ops_per_call = args.graph_batch
        for _ in range(args.warmup):
            for fn in calls:
                fn()
        torch.npu.synchronize()

    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    samples = ([], [])
    for sample in range(args.samples):
        # Alternate order to reduce bias from clock drift.
        for index in (sample % 2, 1 - sample % 2):
            start.record()
            for _ in range(args.iterations):
                calls[index]()
            end.record()
            end.synchronize()
            samples[index].append(start.elapsed_time(end) * 1000 / (args.iterations * ops_per_call))
    return statistics.median(samples[0]), statistics.median(samples[1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        type=case_shape,
        nargs="+",
        default=[(1, 1), (32, 1), (128, 1), (32, 4), (4, 1024), (1, 4096)],
        help="live REQUESTSxQUERY_TOKENS per request",
    )
    parser.add_argument("--context-tokens", type=int, default=32768, help="cached prefix tokens before each query")
    parser.add_argument("--pad-requests", type=int, default=0, help="extra request and output padding")
    parser.add_argument("--ring-size", type=positive_int, default=768)
    parser.add_argument("--compress-ratio", type=positive_int, default=4)
    parser.add_argument("--storage-block-size", type=positive_int, default=32, help="compressed keys per kernel page")
    parser.add_argument("--mode", choices=("eager", "graph"), default="eager")
    parser.add_argument("--graph-batch", type=positive_int, default=8, help="metadata builds recorded per graph")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=positive_int, default=10)
    parser.add_argument("--iterations", type=positive_int, default=20, help="calls or graph replays per sample")
    parser.add_argument("--samples", type=positive_int, default=10)
    parser.add_argument("--json", action="store_true", help="emit one JSON record per case")
    args = parser.parse_args()
    if min(args.context_tokens, args.pad_requests, args.device) < 0:
        parser.error("--context-tokens, --pad-requests and --device must be nonnegative")
    if args.compress_ratio == 1:
        parser.error("--compress-ratio must be greater than one for this two-cache benchmark")
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    torch.npu.set_device(args.device)
    init_device_properties_triton()
    device = torch.device(f"npu:{args.device}")
    setup = {
        "device": torch.npu.get_device_name(args.device),
        "mode": args.mode,
        "context_tokens": args.context_tokens,
        "pad_requests": args.pad_requests,
        "ring_size": args.ring_size,
        "compress_ratio": args.compress_ratio,
        "keys_per_page": args.storage_block_size,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "samples": args.samples,
    }
    if args.mode == "graph":
        setup["graph_batch"] = args.graph_batch
    if not args.json:
        print("Setup", json.dumps(setup))
        print("| Requests | Query tokens/request | Output rows | Torch (µs) | Triton (µs) | Speedup |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for requests, query_tokens in args.cases:
        torch_pair, fused_pair = make_benchmark(requests, query_tokens, args, device)
        torch_us, triton_us = time_pair(torch_pair, fused_pair, args)
        rows = (requests + args.pad_requests) * query_tokens
        speedup = torch_us / triton_us
        if args.json:
            print(
                json.dumps(
                    {
                        **setup,
                        "requests": requests,
                        "query_tokens_per_request": query_tokens,
                        "output_rows": rows,
                        "torch_us": torch_us,
                        "triton_us": triton_us,
                        "speedup": speedup,
                    }
                ),
                flush=True,
            )
        else:
            print(
                f"| {requests} | {query_tokens} | {rows} | {torch_us:.3f} | {triton_us:.3f} | {speedup:.2f}× |",
                flush=True,
            )


if __name__ == "__main__":
    main()
