# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402


from contextlib import ExitStack

import pytest

from vllm_ascend.ops.triton.hy_v4_flash import engram_lookup as engram_lookup_ops

pytest.importorskip(
    "vllm.models.hy_v4_flash.common.model",
    reason="HY4 Flash requires the paired vLLM main revision",
)

import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.hy4_dfly_test_utils import assert_float_close
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.engram_lookup import gather_flash_engram_rows, try_gather_decode_engram_rows

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("tokens", [0, 1, 6, 48, 512])
def test_hy4_four_layer_decode_matches_bf16_lookup(tokens):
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


@pytest.mark.parametrize("tokens,repeated", [(512, False), (4096, True)])
def test_mapped_bf16_row_reuse_checks_every_hash_head(tokens, repeated):
    from vllm_ascend.models.hy_v4_flash.engram import ReadOnlyHostUvaBuffer

    rows, heads, width = 257, 16, 96
    generator = torch.Generator().manual_seed(1024)
    weight = torch.randn(rows, width, generator=generator).bfloat16()
    hashes = torch.randint(rows, (1 if repeated else tokens, heads), generator=generator).repeat(
        tokens if repeated else 1, 1
    )
    hashes[:, -1] = 3  # A shared last hash alone must not alias different rows.
    hashes[::7, 0] = -1
    expected = weight[hashes.clamp_min(0)].float().masked_fill((hashes < 0)[..., None], 0)
    owner = torch.nn.Module()
    mapped = ReadOnlyHostUvaBuffer(weight.shape, weight.dtype, torch.device("npu"), "reuse", owner)
    try:
        mapped.tensor.copy_(weight)
        actual = gather_flash_engram_rows(
            hashes.to("npu"),
            mapped.ptrs,
            None,
            0,
            heads,
            0,
            rows,
            width=width,
            chunk_rows=rows,
            contiguous_bf16=True,
        )
        assert torch.equal(actual.cpu(), expected)
    finally:
        mapped.close()


@pytest.mark.parametrize(
    "tokens,width,group,repeated,vocab_start,head_stride,mapped",
    [
        (8192, 96, 16, True, 0, 1, "both"),
        (2048, 96, 16, False, 0, 1, "both"),
        (2176, 40, 5, True, 2**31 + 13, 2, "both"),
        (137, 120, 12, False, 23, 2, "none"),
        (137, 120, 12, False, 23, 2, "weight_only"),
        (137, 120, 12, False, 23, 2, "scale_only"),
    ],
)
def test_hy4_int8_engram_prefetch(tokens, width, group, repeated, vocab_start, head_stride, mapped, monkeypatch):
    from vllm_ascend.models.hy_v4_flash.engram import FlashEmbedding, ReadOnlyHostUvaBuffer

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


@pytest.mark.parametrize(
    "tokens,kind", [(0, "int8"), (1, "bf16"), (1, "fp8"), (6, "int8"), (48, "bf16"), (48, "fp8"), (64, "int8")]
)
def test_mapped_rows_preserve_chunks_dtype_padding_and_output(tokens, kind):
    from vllm_ascend.models.hy_v4_flash.engram import ReadOnlyHostUvaBuffer

    device = torch.device("npu", torch.npu.current_device())
    rows, width, group, chunk = 383, 96, 16, 127
    owner = torch.nn.Module()
    weight = torch.arange(rows * width).reshape(rows, width).remainder(127) - 63
    weight = weight.to({"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn, "int8": torch.int8}[kind])
    scales = None
    if kind == "int8":
        scales = torch.arange(rows * (width // group)).reshape(rows, -1).float() / 1024 + 0.125
    elif kind == "fp8":
        scales = torch.full((rows,), 0.5, dtype=torch.bfloat16)
    # Nonzero TP offset, head slicing, pointer boundaries and invalid IDs in every case.
    vocab_start, head_start, head_end = 23, 1, 9
    ids = torch.tensor([[0, -1, 23, 149, 150, 276, 277, 405, 406, 0]], dtype=torch.int64).repeat(tokens, 1)
    selected = ids[:, head_start:head_end]
    local = (selected - vocab_start).clamp(0, rows - 1)
    expected = weight.float()[local]
    if kind == "int8":
        assert scales is not None
        expected = (expected.unflatten(-1, (width // group, group)) * scales[local].unsqueeze(-1)).flatten(-2)
    elif kind == "fp8":
        assert scales is not None
        expected *= scales[local, None].float()
    invalid = (selected < vocab_start) | (selected >= vocab_start + rows) if kind == "int8" else selected < 0
    expected.masked_fill_(invalid.unsqueeze(-1), 0)
    storage = torch.full((tokens + 1, head_end - head_start, width), float("nan"), device=device)
    output = storage[:tokens]
    with ExitStack() as stack:
        pointers: list[torch.Tensor | None] = []
        for name, table in (("weight", weight), ("scale", scales)):
            if table is None:
                pointers.append(None)
                continue
            table = table.view(torch.uint8) if table.dtype == torch.float8_e4m3fn else table
            mapped = ReadOnlyHostUvaBuffer(table.shape, table.dtype, device, name, owner)
            stack.callback(mapped.close)
            mapped.tensor.copy_(table)
            pointers.append(
                mapped.ptrs[:1] + torch.arange(0, rows, chunk, device=device) * table.stride(0) * table.element_size()
            )
        actual = gather_flash_engram_rows(
            ids.to(device),
            pointers[0],
            pointers[1],
            head_start,
            head_end,
            vocab_start,
            vocab_start + rows,
            width=width,
            chunk_rows=chunk,
            contiguous_bf16=kind == "bf16",
            int8_group=group if kind == "int8" else 0,
            out=output,
        )
        assert actual is output
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
        assert torch.isnan(storage[-1].cpu()).all()


@pytest.mark.parametrize(
    "kind,tokens",
    [
        ("decode", 0),
        ("decode", 1),
        ("decode", 32),
        ("decode", 512),
        ("prefill", 512),
        ("prefill", 4096),
        ("inverse", 512),
        ("inverse", 4096),
    ],
)
@torch.inference_mode()
def test_lookup_norm_matches_reference(kind, tokens):
    generator = torch.Generator().manual_seed(1024)
    heads, head_dim = 16, 96
    source = torch.randn(tokens, heads, head_dim, generator=generator)
    hashes = torch.arange(tokens * heads).reshape(tokens, heads).int()
    hashes[:, ::7] = -1
    gamma = torch.rand(heads, head_dim, generator=generator) + 0.5
    eps = torch.finfo(torch.float32).eps
    expected_lookup = ((source * (source.square().mean(-1, keepdim=True) + eps).rsqrt()) * gamma).bfloat16()
    expected_lookup.masked_fill_((hashes < 0)[..., None], 0)
    rows, ids, weights = source.to("npu"), hashes.to("npu"), gamma.to("npu")
    if kind == "decode":
        # TP-local head columns need not be contiguous.
        strided = torch.empty(tokens, heads * 2, dtype=ids.dtype, device="npu")
        strided[:, ::2] = ids
        actual_lookup = engram_lookup_ops.fused_lookup_norm(rows, strided[:, ::2], weights, eps, torch.bfloat16)
    else:
        rows.masked_fill_(ids[..., None] < 0, 0)
        inverse = (rows.square().mean(-1, keepdim=True) + eps).rsqrt() if kind == "inverse" else None
        actual_lookup = engram_lookup_ops.apply_lookup_norm(rows, weights, torch.bfloat16, eps, inverse=inverse)
    assert_float_close(actual_lookup, expected_lookup)


@pytest.mark.parametrize("mode,precomputed", [("rsqrt", False), ("corrected_reciprocal", False), ("rsqrt", True)])
@torch.inference_mode()
def test_grouped_rms_mask_and_optional_inverse(mode, precomputed):
    torch.manual_seed(1024)
    tokens, groups, width = 67, 3, 96
    x = torch.randn(tokens, groups, width, device="npu")
    gamma = torch.rand(groups, width, device="npu") + 0.5
    hashes = torch.ones(tokens, groups, dtype=torch.int32, device="npu")
    hashes[:, ::2] = -1
    clean = x.masked_fill(hashes[..., None] < 0, 0)
    eps = torch.finfo(torch.float32).eps
    inverse = (clean.square().mean(-1) + eps).rsqrt()
    expected = ((clean * inverse[..., None]) * gamma).bfloat16()
    out = torch.empty_like(x, dtype=torch.bfloat16)
    actual, mean, rstd = engram_lookup_ops.layer_norm_fwd_npu(
        x.flatten(1),
        gamma.flatten(),
        None,
        eps,
        out=out.flatten(1),
        group_size=width,
        is_rms_norm=True,
        row_mask=hashes,
        inverse=inverse if precomputed else None,
        rstd_mode=mode,
        return_rstd=False,
    )
    assert mean is None and rstd is None
    assert actual.data_ptr() == out.data_ptr()
    assert_float_close(out, expected.cpu())
    assert torch.count_nonzero(out[:, ::2]) == 0


@pytest.mark.parametrize("tokens", [0, 1, 6, 12, 48, 97])
def test_four_layer_int8_group16_lookup(tokens):
    device = torch.device("npu", torch.npu.current_device())
    heads, width, rows, chunk = 16, 96, 127, 64
    hashes = torch.randint(-1, rows + 1, (4, 128, heads), dtype=torch.int32)
    hashes[:, 0, :6] = torch.tensor([-1, 0, chunk - 1, chunk, rows - 1, rows])
    codes = [torch.randint(-128, 128, (rows, width), dtype=torch.int8) for _ in range(4)]
    scales = [torch.rand(rows, width // 16) for _ in range(4)]
    weights = [w.to(device) for w in codes]
    factors = [s.to(device) for s in scales]
    outputs = [torch.empty(tokens, heads, width, device=device, dtype=torch.float32) for _ in range(4)]

    def pointers(buffers):
        return tuple(torch.tensor([b.data_ptr()], device=device, dtype=torch.int64) for b in buffers)

    ids_device = hashes.to(device)[:, :tokens]
    if tokens == 12:
        ids_device = ids_device.contiguous()
    assert try_gather_decode_engram_rows(
        ids_device, pointers(weights), (rows,) * 4, outputs, scale_ptrs=pointers(factors)
    )
    for layer, result in enumerate(outputs):
        ids = hashes[layer, :tokens].long()
        table = codes[layer].float() * scales[layer].repeat_interleave(16, dim=-1)
        expected = table[ids.clamp(0, rows - 1)]
        expected[(ids < 0) | (ids >= rows)] = 0
        torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    _check_packed128_lookup(ids_device, codes, scales, outputs, chunk)


def _check_packed128_lookup(hashes, codes, scales, reference, chunk):
    from vllm_ascend.models.hy_v4_flash.engram import ReadOnlyHostUvaBuffer

    device = hashes.device
    _, tokens, heads = hashes.shape
    rows, width = codes[0].shape
    storage = torch.full((4, tokens + 1, heads, width), float("nan"), device=device, dtype=torch.float32)
    outputs = tuple(layer[:tokens] for layer in storage)
    owner = torch.nn.Module()
    with ExitStack() as stack:
        ptrs = []
        for layer, (weight, scale) in enumerate(zip(codes, scales, strict=True)):
            mapped = ReadOnlyHostUvaBuffer((rows + 1, 128), torch.int8, device, f"packed{layer}", owner)
            stack.callback(mapped.close)
            # Leave a gap so a contiguous read cannot pass the chunk-boundary check.
            packed = torch.zeros(rows, 128, dtype=torch.int8)
            packed[:, :96] = weight
            packed[:, 96:120] = scale.view(torch.int8)
            mapped.tensor[:chunk].copy_(packed[:chunk])
            mapped.tensor[chunk + 1 :].copy_(packed[chunk:])
            ptrs.append(mapped.ptrs[:1] + torch.tensor([0, (chunk + 1) * 128], device=device, dtype=torch.int64))

        assert not engram_lookup_ops.try_gather_decode_engram_rows_packed128(
            hashes, [*ptrs[:3], ptrs[3][:1]], (rows,) * 4, outputs, chunk_rows=chunk
        )
        assert torch.isnan(storage.cpu()).all()
        assert engram_lookup_ops.try_gather_decode_engram_rows_packed128(
            hashes, ptrs, (rows,) * 4, outputs, chunk_rows=chunk
        )
        torch.testing.assert_close(storage[:, :tokens].cpu(), torch.stack(reference).cpu(), rtol=0, atol=0)
        assert torch.isnan(storage[:, tokens].cpu()).all()

        out = outputs[0].fill_(float("nan"))
        actual = engram_lookup_ops.gather_engram_rows_packed128(
            hashes[0].long(), ptrs[0], rows, chunk_rows=chunk, out=out
        )
        assert actual is out
        torch.testing.assert_close(actual.cpu(), reference[0].cpu(), rtol=0, atol=0)
        assert torch.isnan(storage[0, tokens].cpu()).all()
