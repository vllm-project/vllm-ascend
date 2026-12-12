# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from contextlib import ExitStack

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash.cache import gather_c8_rows
from vllm_ascend.ops.triton.hy_v4_flash.engram_kernels import gather_flash_engram_rows, try_gather_decode_engram_rows


@pytest.mark.parametrize("tokens", [1, 48])
def test_hy4_mapped_bf16_engram_writes_decode_graph_buffer(tokens):
    if not is_950():
        pytest.skip("HY4 mapped Decode lookup requires Ascend 950")

    # Import the mapping implementation after the operator registry initializes.
    from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, HostUvaBuffer

    device = torch.device("npu", torch.npu.current_device())
    rows, width = 128, 96
    vocab_start, head_start, head_end = 23, 1, 17
    weight = torch.randn((rows, width), generator=torch.Generator().manual_seed(42)).bfloat16()
    ids = torch.arange(18, dtype=torch.int32).repeat(tokens, 1) + vocab_start
    ids[:, 1] = -1
    ids[:, 2] = vocab_start - 1
    ids[:, 3] = vocab_start + rows
    selected = ids[:, head_start:head_end]
    expected = weight[(selected.long() - vocab_start).clamp(0, rows - 1)].float()
    expected.masked_fill_(selected.unsqueeze(-1) < 0, 0)

    graph_buffer = torch.empty((tokens + 1, head_end - head_start, width), device=device, dtype=torch.float32)
    graph_buffer.fill_(float("nan"))
    output = graph_buffer[:tokens]
    owner = torch.nn.Module()
    with ExitStack() as stack:
        mapped = HostUvaBuffer(weight.shape, weight.dtype, device, "test_weight", owner)
        stack.callback(mapped.close)
        mapped.tensor.copy_(weight)
        actual = gather_flash_engram_rows(
            ids.to(device),
            mapped.ptrs,
            None,
            head_start,
            head_end,
            vocab_start,
            vocab_start + rows,
            width=width,
            chunk_rows=CHUNK_ROWS,
            contiguous_bf16=True,
            out=output,
        )
        assert actual is output
        assert torch.equal(output.cpu().view(torch.int32), expected.view(torch.int32))
        assert torch.isnan(graph_buffer[-1].cpu()).all()


@pytest.mark.parametrize("tokens", [0, 1, 6, 36, 42, 48, 96, 192, 512])
def test_hy4_four_layer_decode_matches_bf16_lookup(tokens):
    if not is_950():
        pytest.skip("HY4 mapped Decode lookup requires Ascend 950")
    from vllm_ascend.models.hy_v4_flash.engram import ReadOnlyHostUvaBuffer

    device = torch.device("npu", torch.npu.current_device())
    heads, width = 16, 96
    ends = (113, 127, 137, 149)
    # Each layer keeps its full stride even when the replay uses a small prefix.
    capacity = 513
    ids = torch.arange(len(ends) * capacity * heads, dtype=torch.int32).reshape(len(ends), capacity, heads)
    ids = ids.remainder(max(ends) + 1)
    ids[:, :, :3] = torch.tensor([-1, 0, max(ends)])
    hashes = ids.to(device)[:, :tokens]
    storage = tuple(torch.full((capacity, heads, width), float("nan"), device=device) for _ in ends)
    outputs = tuple(t[:tokens] for t in storage)
    owner = torch.nn.Module()
    generator = torch.Generator().manual_seed(42)
    with ExitStack() as stack:
        ptrs, weights = [], []
        for layer, end in enumerate(ends):
            weight = torch.randn((end, width), generator=generator).bfloat16()
            mapped = ReadOnlyHostUvaBuffer(weight.shape, weight.dtype, device, f"weight{layer}", owner)
            stack.callback(mapped.close)
            mapped.tensor.copy_(weight)
            ptrs.append(mapped.ptrs)
            weights.append(weight)
        assert try_gather_decode_engram_rows(hashes, ptrs, ends, outputs)
        for layer, (weight, buffer) in enumerate(zip(weights, storage, strict=True)):
            index = ids[layer, :tokens]
            expected = weight[index.long().clamp(0, len(weight) - 1)].float()
            expected.masked_fill_(index.unsqueeze(-1) < 0, 0)
            assert torch.equal(buffer[:tokens].cpu().view(torch.int32), expected.view(torch.int32))
            assert torch.isnan(buffer[tokens].cpu()).all()


@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("candidates", [1, 2048])
@torch.inference_mode()
def test_native_gather_preserves_pages_fp8_scales_rope_and_padding(block_size, candidates):
    if not is_950():
        pytest.skip("HY4 C8 gather requires Ascend 950")
    torch.manual_seed(1024)
    count, queries = block_size * 4, 6
    latent = torch.randn(count, 1, 512, device="npu", dtype=torch.bfloat16)
    rope = torch.randn(count, 64, device="npu", dtype=torch.bfloat16)
    payload, scales = torch_npu.npu_dynamic_block_quant(
        latent, dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=128
    )
    packed = pack_c8_components(payload, rope, scales)
    cache = torch.zeros(count, 688, device="npu", dtype=torch.uint8)
    cache[:, :656] = packed
    table = torch.tensor([3, 1, 0, 2], device="npu", dtype=torch.int32)
    positions = torch.randint(count, (queries, candidates), device="npu", dtype=torch.int64)
    positions[0] = -1
    positions[:, ::7] = -1
    actual = gather_c8_rows(cache, table, block_size, positions).cpu()
    p = payload.cpu().float().reshape(count, 4, 128)
    dequantized = (p * scales.cpu().reshape(count, 4, 1)).flatten(1)
    rows = torch.cat((dequantized, rope.cpu().float()), dim=-1)
    pos = positions.cpu().clamp_min(0)
    physical = table.cpu()[pos // block_size].long() * block_size + pos % block_size
    expected = rows[physical].masked_fill((positions.cpu() < 0)[..., None], 0)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
