# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.triton_test_utils import assert_same_kernel
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.deepseek_v41.engram import offload
from vllm_ascend.models.deepseek_v41.engram.npu import dequantize_fetched_engram_mxfp8
from vllm_ascend.ops.triton import engram_lookup


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("tokens", [1, 17])
def test_native_engram_encode_and_decode(monkeypatch, dtype, tokens):
    if dtype == torch.float8_e4m3fn and not get_current_hardware_profile().supports(HardwareCapability.ENGRAM_MXFP8):
        pytest.skip("Native MXFP8 Engram decoding requires hardware support")

    device = torch.device("npu:0")
    width, group, rows, chunk_rows = 256, 32, 17, 7
    owner_ranks = [2, 0, 4]
    tables, slot_rows = offload.make_offload_tables([13, rows], len(owner_ranks))
    table = tables[1]
    weight_bytes = width * dtype.itemsize
    scale_dtype = torch.uint8 if dtype == torch.float8_e4m3fn else torch.float32
    row_bytes = weight_bytes + (0 if dtype == torch.bfloat16 else width // group * scale_dtype.itemsize)
    storage = torch.full((5, slot_rows, row_bytes), 90, dtype=torch.uint8, device=device)
    storage[:, 0].zero_()
    if dtype == torch.float8_e4m3fn:
        codes = torch.arange(width, dtype=torch.uint8).repeat(rows, 1).view(dtype)
    else:
        codes = ((torch.arange(rows * width).reshape(rows, width) % 23 - 11) / 2).to(dtype)
    packed = torch.zeros((rows, row_bytes), dtype=torch.uint8)
    packed[:, :weight_bytes].copy_(codes.view(torch.uint8))
    reference = codes.float()
    if dtype != torch.bfloat16:
        exponents = torch.arange(rows * (width // group)).reshape(rows, -1) % 7 - 3
        scales = (exponents + 127).to(torch.uint8) if dtype == torch.float8_e4m3fn else torch.exp2(exponents.float())
        packed[:, weight_bytes:].copy_(scales.view(torch.uint8))
        reference *= torch.exp2(exponents.float()).repeat_interleave(group, dim=-1)
    reference = reference.to(torch.bfloat16)

    row_addresses = torch.empty(rows, dtype=torch.int64)
    for index, rank in enumerate(owner_ranks):
        begin, end = table.owner_range(index)
        storage[rank, table.offset : table.offset + end - begin].copy_(packed[begin:end].to(device))
        row_addresses[begin:end] = torch.arange(end - begin) + rank * slot_rows + table.offset

    observed = []

    def gather(dst, encoded, count, device):
        size = dst.shape[0]
        if not torch.npu.is_current_stream_capturing():
            observed.append((encoded[:size].clone(), count.clone()))
        dst.copy_(storage.flatten(0, 1).index_select(0, encoded[:size]))
        return 0

    pool = object.__new__(offload.EngramOffloadPool)
    pool.device, pool.dim, pool.dtype, pool.scale_dtype = device, width, dtype, scale_dtype
    pool.tables, pool.rows_per_slot, pool.weight_bytes = tables, slot_rows, weight_bytes
    pool.owners = torch.tensor(owner_ranks, dtype=torch.int64, device=device)
    pool.stream = torch.npu.Stream(device=device)
    buffers = (
        torch.empty(chunk_rows, dtype=torch.int64, device=device),
        torch.zeros(1, dtype=torch.int32, device=device),
        torch.empty((chunk_rows, row_bytes), dtype=torch.uint8, device=device),
    )
    pool.buffers = [buffers, buffers]
    pool.pool = SimpleNamespace(entry_gather=gather)
    monkeypatch.setattr(offload, "_MAX_GATHER_ROWS", chunk_rows)

    probes = torch.tensor([-1, 3, 6, 11, 12, 16, 17, 2, 0, 1 << 32], dtype=torch.int64)
    selected = probes[torch.arange(tokens * 3) % probes.numel()].reshape(tokens, 3)
    ids_cpu = torch.full((tokens, 2, 5), -1, dtype=torch.int64)
    ids_cpu[:, 1, 1:4] = selected
    ids = ids_cpu.to(device)[:, 1]
    out = torch.full((tokens, 4, width), 7, dtype=torch.bfloat16, device=device)
    pool._lookup_native(1, ids, out, 1, 3, 3, rows)
    torch.npu.synchronize()

    valid = (selected >= 3) & (selected < rows)
    safe = selected.clamp(0, rows - 1)
    expected_entries = torch.where(valid, row_addresses[safe], owner_ranks[0] * slot_rows)
    actual_entries = torch.cat([encoded.cpu() for encoded, _ in observed])
    torch.testing.assert_close(actual_entries, expected_entries.flatten(), rtol=0, atol=0)
    assert all(count.item() == encoded.numel() for encoded, count in observed)
    expected = reference[safe].clone()
    expected[~valid] = 0
    torch.testing.assert_close(out[:, :3].cpu(), expected, rtol=0, atol=0, equal_nan=True)
    assert torch.all(out[:, 3].cpu() == 7)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        pool._lookup_native(1, ids, out, 1, 3, 3, rows)
    for shift in (1, 2):
        replay_ids = selected.roll(shift, dims=1)
        ids[:, 1:4].copy_(replay_ids)
        out.fill_(7)
        graph.replay()
        torch.npu.synchronize()
        expected = reference[replay_ids.clamp(0, rows - 1)].clone()
        expected[(replay_ids < 3) | (replay_ids >= rows)] = 0
        torch.testing.assert_close(out[:, :3].cpu(), expected, rtol=0, atol=0, equal_nan=True)
        assert torch.all(out[:, 3].cpu() == 7)


def test_fetched_mxfp8_dequantization():
    if not get_current_hardware_profile().supports(HardwareCapability.ENGRAM_MXFP8):
        pytest.skip("Native MXFP8 Engram decoding requires hardware support")

    heads, width = 16, 256
    with assert_same_kernel(engram_lookup._engram_fetched_mxfp8_dequant_kernel, 3):
        for tokens in (1, 16, 17):
            values = torch.arange(tokens * heads * width).remainder(17).float().to(torch.float8_e4m3fn)
            # Each packed E8M0 pair scales consecutive groups of 32 by 1 and 2.
            scales = torch.tensor([127, 128], dtype=torch.uint8).repeat(tokens, heads * width // 64).view(torch.int16)
            ids = torch.arange(tokens * heads, dtype=torch.int32).reshape(tokens, heads)
            ids[:, 0] = -1
            rows = values.view(torch.uint8).npu().view(torch.float8_e4m3fn).reshape(tokens, -1)
            actual = dequantize_fetched_engram_mxfp8(rows, scales.npu(), ids.npu(), width)
            expected = values.float().reshape(tokens, heads, width)
            expected.view(-1, 64)[:, 32:] *= 2
            expected[:, 0] = 0
            torch.testing.assert_close(actual.cpu(), expected.bfloat16(), atol=0, rtol=0)
