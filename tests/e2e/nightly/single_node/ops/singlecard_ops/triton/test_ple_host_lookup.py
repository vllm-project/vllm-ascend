# SPDX-License-Identifier: Apache-2.0
"""Real NPU regression for PLE host-UVA lookup and embedding lifecycle."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.deepseek_v41.engram.npu import HostUvaBuffer
from vllm_ascend.models.qwen4_exp.ple_embedding import AscendPLEHostEmbedding
from vllm_ascend.ops.triton.qwen4_exp.ple_lookup import lookup


@pytest.mark.parametrize("graph", [False, True])
def test_host_lookup(graph):
    torch.npu.set_device(0)
    table = HostUvaBuffer((513, 160), torch.bfloat16, "npu:0", "_host_table", torch.nn.Module())
    try:
        values = torch.arange(513 * 160).reshape(513, 160).remainder(127).bfloat16()
        assert table.tensor is not None
        table.tensor.copy_(values)
        # Exercise pointer boundaries without allocating a multi-GiB table.
        assert table.ptrs is not None
        base = table.ptrs[0].item()
        pointers = torch.tensor([base + i * 160 * 2 for i in range(0, 513, 128)], device="npu", dtype=torch.int64)
        host_pattern = torch.tensor([[9, 10, 137, 138, 521, 522, 523, -1] * 17])
        ids = host_pattern.npu()
        output = torch.empty((*ids.shape, 160), dtype=torch.bfloat16, device="npu")

        def run():
            lookup(pointers, ids, output, 10, 523, 128)

        for _ in range(3):
            run()
        torch.npu.synchronize()
        capture = torch.npu.NPUGraph() if graph else None
        if graph:
            with torch.npu.graph(capture):
                run()
        for shift in (0, 1, -4, 17):
            host_ids = host_pattern + shift
            ids.copy_(host_ids)
            output.fill_(float("nan"))
            capture.replay() if graph else run()
            owned = (host_ids >= 10) & (host_ids < 523)
            expected = values[(host_ids - 10).clamp(0, 512)]
            expected = torch.where(owned.unsqueeze(-1), expected, 0)
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        if capture:
            capture.reset()
    finally:
        table.close()
        table.close()


@pytest.mark.parametrize("graph", [False, True])
def test_host_lookup_global_rows(graph):
    torch.npu.set_device(0)
    rows, width, start = 512, 160, 37
    table = HostUvaBuffer((rows, width), torch.bfloat16, "npu:0", "_host_table", torch.nn.Module())
    try:
        values = torch.arange(rows * width).reshape(rows, width).remainder(127).bfloat16()
        assert table.tensor is not None
        assert table.ptrs is not None
        table.tensor.copy_(values)
        ids = torch.tensor([[start - 1, start, 200, rows - 1, rows, -1]], device="npu")
        output = torch.empty((1, 6, width), dtype=torch.bfloat16, device="npu")

        def run():
            lookup(table.ptrs, ids, output, start, rows, 1 << 22, global_rows=True)

        for _ in range(3):
            run()
        torch.npu.synchronize()
        capture = torch.npu.NPUGraph() if graph else None
        if graph:
            with torch.npu.graph(capture):
                run()
        for shift in (0, 3, -2):
            host_ids = torch.tensor([[start - 1, start, 200, rows - 1, rows, -1]]) + shift
            ids.copy_(host_ids)
            output.fill_(float("nan"))
            capture.replay() if graph else run()
            owned = (host_ids >= start) & (host_ids < rows)
            expected = torch.where(owned.unsqueeze(-1), values[host_ids.clamp(0, rows - 1)], 0)
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        if capture:
            capture.reset()
    finally:
        table.close()


@pytest.mark.parametrize("prefetch", [False, True])
def test_embedding_close_after_graph_releases_host_owner(prefetch):
    torch.npu.set_device(0)
    embedding = object.__new__(AscendPLEHostEmbedding)
    torch.nn.Module.__init__(embedding)
    table = HostUvaBuffer((32, 160), torch.bfloat16, "npu:0", "_host_table", torch.nn.Module())
    embedding._host_table = table
    embedding._host_scale = None
    embedding._quantized = False
    embedding.weight = torch.nn.Parameter(table.tensor, requires_grad=False)
    embedding.embedding_dim = 160
    embedding.etp_data_parallel_size = embedding.tp_size = 1
    embedding.reduce_results = True
    embedding.shard_indices = SimpleNamespace(org_vocab_start_index=10, org_vocab_end_index=42)
    graph = torch.npu.NPUGraph()
    try:
        assert table.tensor is not None
        table.tensor.copy_(torch.arange(32).unsqueeze(1).expand(32, 160))
        ids = torch.tensor([[10, 41, 42]], device="npu")

        def run():
            if prefetch:
                embedding.start_prefetch(ids)
            return embedding(ids)

        for _ in range(3):
            run()
        torch.npu.synchronize()
        with torch.npu.graph(graph):
            output = run()
        for start in (10, 11, 20):
            ids[0, 0] = start
            graph.replay()
            expected = torch.tensor([start - 10, 31, 0]).bfloat16().view(1, 3, 1).expand(1, 3, 160)
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        torch.npu.synchronize()
    finally:
        graph.reset()
        embedding.close_host_offload()
        embedding.close_host_offload()
    assert embedding.weight is None and embedding._host_table is None
    assert table.tensor is None and table.ptrs is None and not table.pointer.value


def test_empty_and_noncontiguous_ids():
    torch.npu.set_device(0)
    table = HostUvaBuffer((32, 160), torch.bfloat16, "npu:0", "_host_table", torch.nn.Module())
    try:
        assert table.tensor is not None
        table.tensor.fill_(7)
        ids = torch.tensor([[0, 99, 31, 99, -1, 99]], device="npu")[:, ::2]
        output = torch.empty((1, 3, 160), dtype=torch.bfloat16, device="npu")
        lookup(table.ptrs, ids, output, 0, 32, 1 << 22)
        expected = torch.tensor([7, 7, 0], dtype=torch.bfloat16).view(1, 3, 1).expand(1, 3, 160)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        lookup(table.ptrs, ids[:, :0], output[:, :0], 0, 32, 1 << 22)
    finally:
        table.close()
