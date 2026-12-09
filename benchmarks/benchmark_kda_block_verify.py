# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare recurrent and block-form KDA verification on one Ascend NPU."""

import argparse
import json
from dataclasses import dataclass
from statistics import median

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.kda.block_verify import (
    BLOCK_VERIFY_MAX_WINDOW,
    BLOCK_VERIFY_MIN_WINDOW,
    KDABlockVerifyWorkspace,
)
from vllm_ascend.ops.triton.kda.recoverssm import allocate_kda_verify_caches, kda_recoverssm_verify

WINDOW = BLOCK_VERIFY_MAX_WINDOW
HEADS = 64
DIM = 128


@dataclass
class Layer:
    activations: tuple[torch.Tensor, ...]
    beta: torch.Tensor
    a_log: torch.Tensor
    bias: torch.Tensor
    checkpoint: torch.Tensor
    correction: torch.Tensor
    records: torch.Tensor
    out: torch.Tensor
    decay_cache: torch.Tensor
    normalized_key_cache: torch.Tensor


def _make_layer(batch: int, device: torch.device, *, window: int = WINDOW) -> Layer:
    shape = (1, batch * window, HEADS, DIM)
    dtype = torch.bfloat16
    qkv = torch.randn((1, batch * window, 3 * HEADS, DIM), dtype=dtype, device=device)
    q, k, v = qkv.split(HEADS, dim=2)
    gate = torch.randn(shape, dtype=dtype, device=device)
    records = torch.empty((batch, HEADS, window, 2 * DIM), dtype=dtype, device=device)
    decay_cache, normalized_key_cache = allocate_kda_verify_caches(records)
    return Layer(
        (q, k, v, gate),
        torch.randn(shape[:-1], dtype=dtype, device=device),
        torch.randn(HEADS, device=device),
        torch.randn(HEADS * DIM, device=device) * 0.1,
        torch.randn((batch + 1, HEADS, DIM, DIM), dtype=dtype, device=device) * 0.15,
        torch.empty((batch, HEADS, window, DIM), dtype=torch.float32, device=device),
        records,
        torch.empty(shape, dtype=dtype, device=device),
        decay_cache,
        normalized_key_cache,
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=7, help="Number of requests per worker")
    parser.add_argument(
        "--mtp",
        type=int,
        choices=range(BLOCK_VERIFY_MIN_WINDOW - 1, BLOCK_VERIFY_MAX_WINDOW),
        default=WINDOW - 1,
    )
    parser.add_argument("--layers", type=int, default=34)
    parser.add_argument("--replays", type=int, default=18)
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if not torch.npu.is_available():
        parser.error("an Ascend NPU is required")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.manual_seed(52000)
    window = args.mtp + 1
    layers = [_make_layer(args.batch, device, window=window) for _ in range(args.layers)]
    offsets = torch.arange(0, (args.batch + 1) * window, window, dtype=torch.int32, device=device)
    pages = torch.arange(args.batch, 0, -1, dtype=torch.int32, device=device)
    scratch = KDABlockVerifyWorkspace.allocate(args.batch, HEADS, device)

    def forward(workspace):
        for layer in layers:
            kda_recoverssm_verify(
                *layer.activations,
                layer.beta,
                layer.a_log,
                layer.bias,
                -5.0,
                layer.checkpoint,
                layer.correction,
                layer.records,
                offsets,
                pages,
                window,
                out=layer.out,
                decay_cache=layer.decay_cache,
                normalized_key_cache=layer.normalized_key_cache,
                block_workspace=workspace,
            )

    graphs = {}
    for name, workspace in (("recurrent", None), ("block", scratch)):
        forward(workspace)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            forward(workspace)
        for _ in range(3):
            graph.replay()
        torch.npu.synchronize()
        graphs[name] = graph

    latencies = {name: [] for name in graphs}
    names = tuple(graphs)
    for round_index in range(args.rounds):
        for name in names if round_index % 2 == 0 else names[::-1]:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(args.replays):
                graphs[name].replay()
            end.record()
            end.synchronize()
            latencies[name].append(start.elapsed_time(end) * 1000 / (args.replays * args.layers))
    print(
        json.dumps(
            {
                "device": torch.npu.get_device_name(device),
                "shape": [args.batch, HEADS, window, DIM],
                "layers": args.layers,
                "median_us_per_layer": {name: median(samples) for name, samples in latencies.items()},
                "samples_us_per_layer": latencies,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
