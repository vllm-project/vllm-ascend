# SPDX-License-Identifier: Apache-2.0
"""Real NPU regression for PLE host-UVA lookup and embedding lifecycle."""

from types import SimpleNamespace

import pytest
import torch
from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEFp8EmbeddingMethod

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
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
        ids = torch.tensor([[9, 10, 137, 138, 521, 522, 523, -1] * 2], device="npu")
        output = torch.empty((1, 16, 160), dtype=torch.bfloat16, device="npu")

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
            host_ids = torch.tensor([[9, 10, 137, 138, 521, 522, 523, -1] * 2]) + shift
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


def test_embedding_close_after_graph_releases_host_owner():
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
        table.tensor.fill_(3)
        ids = torch.tensor([[10, 41, 42]], device="npu")
        for _ in range(3):
            embedding(ids)
        torch.npu.synchronize()
        with torch.npu.graph(graph):
            output = embedding(ids)
        graph.replay()
        torch.testing.assert_close(output.cpu(), torch.tensor([[[3] * 160, [3] * 160, [0] * 160]]).bfloat16())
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


def _finite_e4m3fn_table(rows: int, width: int) -> torch.Tensor:
    # Cycle all 254 finite OCP FP8 E4M3FN encodings (subnormals, fractionals,
    # negatives, +/-0.0, and the largest finite magnitudes +/-448.0).
    finite_bytes = torch.tensor([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=torch.uint8)
    return finite_bytes[torch.arange(rows * width) % len(finite_bytes)].reshape(rows, width).view(torch.float8_e4m3fn)


@pytest.mark.parametrize("graph", [False, True])
def test_host_lookup_global_fp8(graph):
    if not get_current_hardware_profile().supports_weight_format(WeightFormat.FP8):
        pytest.skip("FP8 PLE host lookup requires Atlas A5")
    torch.npu.set_device(0)
    rows, width, start, chunk = 513, 160, 10, 128
    table = HostUvaBuffer((rows, width), torch.float8_e4m3fn, "npu:0", "_host_table", torch.nn.Module())
    capture = None
    try:
        raw = _finite_e4m3fn_table(rows, width)
        assert table.tensor is not None
        assert table.ptrs is not None
        table.tensor.view(torch.uint8).copy_(raw.view(torch.uint8))
        base = table.ptrs[0].item()
        pointers = torch.tensor([base + i * width for i in range(0, rows, chunk)], device="npu", dtype=torch.int64)
        ids = torch.tensor([[9, 10, 137, 138, 521, 522, 523, -1] * 2], device="npu")
        output = torch.empty((1, 16, width), dtype=torch.bfloat16, device="npu")

        def run():
            lookup(pointers, ids, output, start, start + rows, chunk, is_fp8=True)

        for _ in range(3):
            run()
        torch.npu.synchronize()
        capture = torch.npu.NPUGraph() if graph else None
        if capture is not None:
            with torch.npu.graph(capture):
                run()
        for shift in (0, 1, -4, 17):
            host_ids = torch.tensor([[9, 10, 137, 138, 521, 522, 523, -1] * 2]) + shift
            ids.copy_(host_ids)
            output.fill_(float("nan"))
            capture.replay() if capture is not None else run()
            owned = (host_ids >= start) & (host_ids < start + rows)
            expected = raw[(host_ids - start).clamp(0, rows - 1)].to(torch.bfloat16)
            expected = torch.where(owned.unsqueeze(-1), expected, 0)
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        if capture is not None:
            capture.reset()
        table.close()


@pytest.mark.parametrize("graph", [False, True])
def test_host_embedding_global_fp8_dequantize(graph):
    if not get_current_hardware_profile().supports_weight_format(WeightFormat.FP8):
        pytest.skip("FP8 PLE host lookup requires Atlas A5")
    torch.npu.set_device(0)
    rows, width, start = 32, 160, 10
    scale_val = 1.375
    table = HostUvaBuffer((rows, width), torch.float8_e4m3fn, "npu:0", "_host_table", torch.nn.Module())
    embedding = object.__new__(AscendPLEHostEmbedding)
    torch.nn.Module.__init__(embedding)
    embedding._host_table = table
    embedding._quantized = False
    embedding._fp8_global = True
    embedding._shared = None
    embedding._shared_client = None
    embedding._shared_ptrs = None
    embedding._closing = False
    embedding.embedding_method = Qwen4ExpPLEFp8EmbeddingMethod()
    embedding.weight = torch.nn.Parameter(table.tensor, requires_grad=False)
    embedding.weight_scale = torch.nn.Parameter(
        torch.tensor([scale_val], dtype=torch.float32, device="npu:0"), requires_grad=False
    )
    embedding.embedding_dim = width
    embedding.etp_data_parallel_size = embedding.tp_size = 1
    embedding.reduce_results = True
    embedding.shard_indices = SimpleNamespace(org_vocab_start_index=start, org_vocab_end_index=start + rows)
    capture = None
    try:
        raw = _finite_e4m3fn_table(rows, width)
        assert table.tensor is not None
        table.tensor.view(torch.uint8).copy_(raw.view(torch.uint8))
        # Rows 10 and 11 together span all 254 finite E4M3FN encodings.
        host_ids = torch.tensor([[9, 10, 11, 41, 42, -1]])
        ids = host_ids.to("npu")

        def run():
            return embedding.dequantize(embedding(ids), torch.bfloat16)

        for _ in range(3):
            scaled = run()
        torch.npu.synchronize()
        capture = torch.npu.NPUGraph() if graph else None
        if capture is not None:
            with torch.npu.graph(capture):
                scaled = run()
            scaled.fill_(float("nan"))
            capture.replay()
        else:
            scaled = run()
        owned = (host_ids >= start) & (host_ids < start + rows)
        expected = (raw[(host_ids - start).clamp(0, rows - 1)].float() * scale_val).to(torch.bfloat16)
        expected = torch.where(owned.unsqueeze(-1), expected, 0)
        torch.testing.assert_close(scaled.cpu(), expected, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        if capture is not None:
            capture.reset()
        embedding.close_host_offload()
    assert embedding.weight is None and embedding.weight_scale is None and embedding._host_table is None
