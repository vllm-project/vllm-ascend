# SPDX-License-Identifier: Apache-2.0
"""Compare the two embedding paths before ReduceScatter on one NPU (pytest -s)."""

import json
import statistics

import pytest
import torch
import torch_npu  # noqa: F401

ROWS, WIDTH, SHARD = 4 * 8192, 6144, 12504
REPLAYS = 20


def _baseline(weight, ids, mask):
    output = torch.nn.functional.embedding(ids, weight)
    output.masked_fill_(mask.unsqueeze(-1), 0)
    return output


def _where(weight, ids, mask):
    output = torch.nn.functional.embedding(ids, weight)
    torch.where(mask.unsqueeze(-1), output.new_zeros(()), output, out=output)
    return output


def _capture(fn, *inputs):
    # AOT functionalizes the original in-place fill. Timing eager masked_fill_
    # alone would miss the copy that occurs during compiled model execution.
    compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
    for _ in range(5):
        compiled(*inputs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = compiled(*inputs)
    for _ in range(5):
        graph.replay()
    torch.npu.synchronize()
    return graph, output


def _latency_us(graph):
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(REPLAYS):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / REPLAYS


@pytest.mark.parametrize("case", ["uniform", "padding_local", "padding_remote"])
@torch.inference_mode()
def test_embedding_mask_performance(case):
    # Reproduce the gathered IDs of 4 DP peers. In decode only a few rows
    # per peer are live, and only the shard owning token 0 owns the padding.
    generator = torch.Generator().manual_seed(42)
    ids = torch.randint(16 * SHARD, (4, ROWS // 4), generator=generator)
    if case != "uniform":
        ids[:, 56:] = 0
    start = SHARD if case == "padding_remote" else 0
    ids[:, :3] = torch.tensor([start, start + SHARD - 1, start + SHARD])
    ids = ids.flatten()
    mask = (ids < start) | (ids >= start + SHARD)
    local_ids = (ids - start).masked_fill(mask, 0).npu()
    weight = torch.randn(SHARD, WIDTH, dtype=torch.bfloat16, device="npu")
    inputs = (weight, local_ids, mask.npu())
    old_graph, old = _capture(_baseline, *inputs)
    new_graph, new = _capture(_where, *inputs)
    assert torch.equal(old, new)
    assert torch.equal(new[0], weight[0]) and torch.equal(new[2], torch.zeros_like(weight[0]))

    graphs = {"baseline": old_graph, "where": new_graph}
    samples: dict[str, list[float]] = {name: [] for name in graphs}
    for i in range(12):
        for name in reversed(graphs) if i % 2 else graphs:
            samples[name].append(_latency_us(graphs[name]))
    medians = {name: statistics.median(times) for name, times in samples.items()}
    saving = medians["baseline"] - medians["where"]
    print(
        json.dumps(
            {
                "case": case,
                "masked_rows": int(mask.sum()),
                "median_us": medians,
                "saved_us": saving,
                "reduction_pct": 100 * saving / medians["baseline"],
                "samples_us": samples,
            }
        ),
        flush=True,
    )
