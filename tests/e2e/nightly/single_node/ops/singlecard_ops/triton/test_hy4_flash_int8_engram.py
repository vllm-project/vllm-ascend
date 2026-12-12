# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402

from contextlib import ExitStack

import pytest

pytest.importorskip(
    "vllm.models.hy_v4_flash.common.model",
    reason="HY4 Flash requires the paired vLLM main revision",
)

import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.hy_v4_flash.engram import FlashEmbedding, ReadOnlyHostUvaBuffer


@pytest.mark.parametrize("mapped", ["none", "both", "weight_only", "scale_only"])
@pytest.mark.parametrize(
    ("tokens", "width", "group", "repeated", "vocab_start", "head_stride"),
    [
        (8192, 96, 16, True, 0, 1),
        (2048, 96, 16, False, 0, 1),
        (2176, 40, 5, True, 2**31 + 13, 2),
        (137, 120, 12, False, 23, 2),
    ],
)
def test_hy4_int8_engram_prefetch(tokens, width, group, repeated, vocab_start, head_stride, mapped, monkeypatch):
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

    embedding._host_buffers = {}
    with ExitStack() as stack:
        if mapped != "none":
            for name, table in (("weight", codes), ("scale", scales)):
                if mapped not in ("both", name + "_only"):
                    continue
                buffer = ReadOnlyHostUvaBuffer(table.shape, table.dtype, device, name, embedding)
                stack.callback(buffer.close)
                buffer.tensor.copy_(table)
                embedding._host_buffers[name] = buffer
                getattr(embedding.embedding, name).data = buffer.tensor

            def reject_cpu_lookup(*args):
                raise AssertionError("Mapped INT8 lookup must not gather or dequantize on CPU")

            if mapped == "both":
                monkeypatch.setattr(embedding, "gather_rows", reject_cpu_lookup)
                monkeypatch.setattr(embedding, "_dequant_int8", reject_cpu_lookup)
        storage = torch.full((tokens + 1, heads, width), float("nan"), device=device)
        output = storage[:tokens]
        actual = embedding.prefetch_rows(hashes, out=output)
        assert actual is output
        assert actual.dtype == torch.float32
        assert actual.device == hashes.device
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
        assert torch.isnan(storage[-1].cpu()).all()


@pytest.mark.parametrize("tokens", [0, 1, 6, 32, 64])
def test_hy4_int8_engram_uva_crosses_pointer_chunks(tokens):
    if not is_950():
        pytest.skip("HY4 mapped lookup requires Ascend 950")
    from vllm_ascend.ops.triton.hy_v4_flash.engram_kernels import gather_flash_engram_rows

    device = torch.device("npu", torch.npu.current_device())
    rows, width, group, chunk = 383, 96, 16, 127
    codes = torch.arange(rows * width).reshape(rows, width).to(torch.int8)
    scales = torch.arange(rows * (width // group)).reshape(rows, -1).float() / 1024 + 0.125
    ids = torch.tensor([[-1, 0, 126, 127, 253, 254, 382, 383]], dtype=torch.int64).repeat(tokens, 1)
    expected = (
        codes[ids.clamp(0, rows - 1)].float().unflatten(-1, (width // group, group))
        * scales[ids.clamp(0, rows - 1)].unsqueeze(-1)
    ).flatten(-2)
    expected.masked_fill_(~((ids >= 0) & (ids < rows)).unsqueeze(-1), 0)
    owner = torch.nn.Module()
    with ExitStack() as stack:
        pointers = []
        for name, table in (("weight", codes), ("scale", scales)):
            buffer = ReadOnlyHostUvaBuffer(table.shape, table.dtype, device, name, owner)
            stack.callback(buffer.close)
            buffer.tensor.copy_(table)
            # Smaller chunks exercise the same address arithmetic without a huge table.
            pointers.append(
                buffer.ptrs[:1] + torch.arange(0, rows, chunk, device=device) * table.stride(0) * table.element_size()
            )
        actual = gather_flash_engram_rows(
            ids.to(device),
            *pointers,
            0,
            ids.shape[1],
            0,
            rows,
            width=width,
            chunk_rows=chunk,
            contiguous_bf16=False,
            int8_group=group,
        )
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
