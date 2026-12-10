# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import ExitStack

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.hy_v4_flash.engram import FlashEmbedding
from vllm_ascend.models.hy_v4_flash.engram_kernels import gather_decode_int8_rows, gather_four_decode_int8_rows


@pytest.mark.parametrize(
    ("tokens", "width", "group", "repeated", "vocab_start", "head_stride"),
    [
        (8192, 96, 16, True, 0, 1),
        (2048, 96, 16, False, 0, 1),
        (2176, 40, 5, True, 2**31 + 13, 2),
        (137, 120, 12, False, 23, 2),
    ],
)
def test_hy4_int8_engram_prefetch_fallback(tokens, width, group, repeated, vocab_start, head_stride):
    if not is_950():
        pytest.skip("This HY4 Engram test targets Ascend A5")

    device = torch.device("npu", torch.npu.current_device())
    rows, heads = 8192, 16
    head_start, head_end = 1, heads + 1
    vocab_end = vocab_start + rows
    generator = torch.Generator().manual_seed(42)
    codes = torch.randint(-128, 128, (rows, width), dtype=torch.int8, generator=generator)
    scales = torch.rand((rows, width // group), generator=generator) + 0.125
    dtype = torch.int64 if vocab_start >= 2**31 else torch.int32
    sample_count = 17 if repeated else tokens
    ids = torch.randint(vocab_start, vocab_end, (sample_count, heads + 2), dtype=dtype, generator=generator)
    if repeated:
        ids[:, head_end - 1] = torch.arange(vocab_start, vocab_start + sample_count, dtype=dtype)
    else:
        # The planner must compare every local head when one hash collides.
        ids[:, head_end - 1] = vocab_start + 2
    ids[::4, head_start] = -1
    ids[1::4, head_start + 1] = vocab_end
    ids[2::4, head_start + 2] = vocab_start - 1
    ids = ids.repeat(((tokens + sample_count - 1) // sample_count, 1))[:tokens]
    padded = torch.empty((tokens, ids.size(1) * head_stride), dtype=dtype)
    padded[:, ::head_stride] = ids
    hashes = padded.to(device)[:, ::head_stride]

    selected = ids[:, head_start:head_end].long()
    local = (selected - vocab_start).clamp(0, rows - 1)
    expected = (codes[local].float().unflatten(-1, (width // group, group)) * scales[local].unsqueeze(-1)).flatten(-2)
    expected.masked_fill_(~((selected >= vocab_start) & (selected < vocab_end)).unsqueeze(-1), 0)

    embedding = FlashEmbedding.__new__(FlashEmbedding)
    torch.nn.Module.__init__(embedding)
    embedding.embedding = torch.nn.Module()
    embedding.embedding.weight = torch.nn.Parameter(codes, requires_grad=False)
    embedding.embedding.scale = torch.nn.Parameter(scales, requires_grad=False)
    embedding.int8 = True
    embedding.dim = width
    embedding.scale_group = group
    embedding.head_start, embedding.head_end = head_start, head_end
    embedding.vocab_start, embedding.vocab_end = vocab_start, vocab_end

    actual = embedding.prefetch_rows(hashes)
    assert actual.dtype == torch.float32
    assert actual.device == hashes.device
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", [0, 1, 47, 48])
@pytest.mark.parametrize("fused", [False, True], ids=["per_layer", "four_layers"])
def test_decode_int8_uva_matches_groupwise_dequantization(tokens, fused):
    if not is_950():
        pytest.skip("HY4 mapped Decode lookup requires Ascend 950")
    from vllm_ascend.models.deepseek_v41.engram.npu import HostUvaBuffer

    device = torch.device("npu", torch.npu.current_device())
    heads, width, capacity = 16, 96, 49
    ends = (113, 127, 137, 149)
    ids = torch.arange(4 * capacity * heads, dtype=torch.int32).reshape(4, capacity, heads) % max(ends)
    ids[:, :, :3] = torch.tensor([-1, 0, max(ends)])
    hashes = ids.to(device)[:, :tokens]
    storage = tuple(torch.full((capacity, heads, width), float("nan"), device=device) for _ in ends)
    outputs = tuple(buffer[:tokens] for buffer in storage)
    owner = torch.nn.Module()
    generator = torch.Generator().manual_seed(42)
    with ExitStack() as stack:
        weights, scales, expected = [], [], []
        for layer, end in enumerate(ends):
            codes = torch.randint(-128, 128, (end, width), dtype=torch.int8, generator=generator)
            factors = torch.rand(end, width // 16, generator=generator)
            for name, tensor, ptrs in (("codes", codes, weights), ("scales", factors, scales)):
                mapped = HostUvaBuffer(tensor.shape, tensor.dtype, device, f"{name}{layer}", owner, read_only=True)
                stack.callback(mapped.close)
                mapped.tensor.copy_(tensor)
                ptrs.append(mapped.ptrs)
            index = ids[layer, :tokens].long().clamp(0, end - 1)
            expected.append(codes[index].float() * factors[index].repeat_interleave(16, dim=-1))
        if fused:
            gather_four_decode_int8_rows(hashes, weights, scales, outputs, ends)
        else:
            for layer, end in enumerate(ends):
                gather_decode_int8_rows(hashes[layer], weights[layer], scales[layer], outputs[layer], end)
        for output, reference, buffer in zip(outputs, expected, storage, strict=True):
            assert torch.equal(output.cpu(), reference)
            assert torch.isnan(buffer[tokens:].cpu()).all()
