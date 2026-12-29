# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, pack_c8_components
from vllm_ascend.models.hy_v4_flash.attention import AscendHYV4FlashAttention
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import attend_compact_c8
from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import gather_packed_c8_rows
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import _use_hy4_qsfa, c8_sparse_attention
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize(
    ("batch", "query_rows", "kv_rows", "kv_lengths"),
    [
        pytest.param(1, 512, 4096, None, id="prefill"),
        pytest.param(4, 1, 2048, [2048, 769, 65, 1], id="decode"),
    ],
)
@torch.inference_mode()
def test_hy4_qsfa_matches_fp32_reference(batch, query_rows, kv_rows, kv_lengths):
    assert enable_custom_op(), "The A5 custom operator library must be loaded"
    rng = torch.Generator().manual_seed(1024)
    heads, latent_dim, rope_dim, top_k = 32, 512, 64, 2048
    head_dim = latent_dim + rope_dim
    scale = head_dim**-0.5

    query = (torch.randn(batch, query_rows, heads, head_dim, generator=rng) * 0.5).bfloat16()
    payload = (torch.randn(batch, kv_rows, latent_dim, generator=rng) * 0.5).to(torch.float8_e4m3fn)
    rope = (torch.randn(batch, kv_rows, rope_dim, generator=rng) * 0.5).bfloat16()
    scales = torch.tensor([0.125, 0.25, 0.5, 1.0]).expand(batch, kv_rows, 4).contiguous()
    kv = pack_c8_components(payload, rope, scales).reshape(batch, kv_rows, 1, C8_ROW_BYTES)
    sinks = torch.linspace(-3.0, 6.0, heads)

    indices = torch.randint(kv_rows, (batch, query_rows, top_k), generator=rng, dtype=torch.int32)
    # Keep both live and masked entries in the middle of tiles, including a repeated live entry.
    indices[..., :2] = 0
    indices[..., 7::17] = -1
    indices[..., 11::37] = kv_rows
    indices[-1, -1] = -1
    lengths = torch.tensor(kv_lengths, dtype=torch.int32) if kv_lengths is not None else None

    actual = torch.ops._C_ascend.npu_hy4_kv_quant_sparse_flash_attention(
        query.npu(),
        kv.npu().view(torch.float8_e4m3fn),
        indices.unsqueeze(2).npu(),
        sinks.npu(),
        scale,
        lengths.npu() if lengths is not None else None,
    ).cpu()

    visible = lengths[:, None, None] if lengths is not None else kv_rows
    valid = (indices >= 0) & (indices < visible)
    assert actual.dtype == torch.bfloat16
    assert torch.count_nonzero(actual[~valid.any(dim=-1)]).item() == 0
    value = payload.float() * scales.repeat_interleave(128, dim=-1)
    key = torch.cat((value, rope.float()), dim=-1)
    # Limit the FP32 reference's memory on the long Prefill case.
    for start in range(0, query_rows, 32):
        rows = slice(start, start + 32)
        expected = _reference(query[:, rows], key, value, indices[:, rows], valid[:, rows], sinks, scale)
        torch.testing.assert_close(actual[:, rows].float(), expected, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize(
    ("heads", "sidecar_bytes", "block_size", "topk"),
    [
        (32, 0, 64, 2048),
        (32, 280, 64, 2048),
        (32, 344, 64, 2048),
        (16, 280, 512, 2048),
        (8, 280, 512, 2048),
        (4, 280, 512, 2048),
        pytest.param(4, 280, 512, 1024, id="unsupported-history"),
    ],
)
@torch.inference_mode()
def test_dfly_reads_physical_slots(heads, sidecar_bytes, block_size, topk, monkeypatch):
    from vllm_ascend.models.hy_v4_flash import dfly_attention
    from vllm_ascend.worker.v2.spec_decode.dfly.attention_metadata import DFlyAttentionMetadata

    assert enable_custom_op()
    rng = torch.Generator().manual_seed(42)
    batch, width = 3, 6
    query = (torch.randn(batch, width, heads, 576, generator=rng) * 0.5).bfloat16()
    sinks = torch.linspace(-3.0, 6.0, heads)
    scale = query.shape[-1] ** -0.5
    history_rows = topk + block_size
    rows = history_rows + batch * width
    payload = (torch.randn(rows, 512, generator=rng) * 0.5).to(torch.float8_e4m3fn)
    rope = (torch.randn(rows, 64, generator=rng) * 0.5).bfloat16()
    scales = torch.tensor([0.125, 0.25, 0.5, 1.0]).expand(rows, 4).contiguous()
    packed = pack_c8_components(payload, rope, scales)
    history = torch.nn.functional.pad(packed[:history_rows], (0, sidecar_bytes), value=255).npu()
    before = history.clone()
    local = packed[history_rows:].view(batch, width, C8_ROW_BYTES).npu()

    # Reverse pages, repeat a slot, mask a hole, and include an inactive request.
    table = torch.arange(topk // block_size, 0, -1, dtype=torch.int32).repeat(batch, 1)
    logical = torch.arange(topk).repeat(batch, width, 1)
    logical[0, :, 7] = 0
    logical[1, :, 65:] = -1
    logical[1, :, 3] = -1
    logical[2] = -1
    causal = torch.arange(width)[None, :] <= torch.arange(width)[:, None]
    tail = (topk + torch.arange(width)).expand(batch, width, -1).masked_fill(~causal, -1)
    # Keep the same causal set but move a live slot away from its canonical column.
    tail[0, 0] = tail[0, 0].roll(1)
    tail[2] = -1
    shared_history = logical[:, 0].npu()
    selected = torch.cat((logical, tail), -1)
    query_npu = query.flatten(0, 1).npu()
    positions = (topk + torch.arange(width)).expand(batch, -1).npu()
    source = SimpleNamespace(kv_cache=history, cache_width=history.shape[-1], kv_storage_width=C8_ROW_BYTES)

    def reference(*args):
        if topk == 2048:
            pytest.fail("DFly fell back to FP32 attention")
        return dfly_attention.DFlyAttention._forward_reference(attention, *args)

    attention = SimpleNamespace(
        context=DFlyAttentionMetadata(block_size, table.npu(), selected.npu(), positions, shared_history),
        target_attention=lambda: source,
        use_fp8_cache=True,
        local_heads=heads,
        _absorb_query=lambda *_: (query_npu, None),
        _pack_kv=lambda *_: local,
        _forward_reference=reference,
        _gather=dfly_attention.DFlyAttention._gather,
        latent_dim=512,
        learnable_sink_param=sinks.npu(),
        scale=scale,
    )
    monkeypatch.setattr(dfly_attention, "head_bmm", lambda context, _: context)
    warnings = []
    monkeypatch.setattr(dfly_attention.logger, "warning_once", lambda message, *args: warnings.append(message % args))
    out = query_npu.new_empty((batch * width, heads * 512))
    actual = dfly_attention.DFlyAttention._forward_paged(attention, None, None, None, None, out)
    actual = actual.view(batch, width, heads, 512)
    if topk != 2048:
        assert any(f"got {topk}. Using FP32 reference" in warning for warning in warnings)

    # Independent reference in logical order, with one local prefix per request.
    pages = torch.arange(history_rows).view(-1, block_size)[1:].flip(0).flatten()
    order = torch.cat((pages.expand(batch, -1), torch.arange(history_rows, rows).view(batch, width)), -1)
    value = (payload.float() * scales.repeat_interleave(128, dim=-1))[order]
    key = torch.cat((value, rope.float()[order]), dim=-1)
    expected = _reference(query, key, value, selected, selected >= 0, sinks, scale)
    torch.testing.assert_close(actual.cpu().float(), expected, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(history.cpu(), before.cpu(), rtol=0, atol=0)
    if (heads, sidecar_bytes, block_size, topk) == (4, 280, 512, 2048):
        # Preserve the upstream seventh positional argument as well as dfly_kv=.
        local_offsets = (tail - topk).masked_fill(tail < 0, -1).npu()
        slots = dfly_attention.dfly_physical_slots(shared_history, local_offsets, table.npu(), block_size)
        positional = torch.ops._C_ascend.npu_hy4_kv_quant_sparse_flash_attention(
            query_npu.view(batch, width, heads, 576),
            history.view(torch.float8_e4m3fn).view(1, history_rows, 1, -1),
            slots,
            sinks.npu(),
            scale,
            None,
            local.view(torch.float8_e4m3fn),
        )
        torch.testing.assert_close(positional, actual, rtol=0, atol=0)


def test_dfly_rejects_noncontiguous_target_kv():
    assert enable_custom_op()
    query = torch.zeros((1, 1, 4, 576), dtype=torch.bfloat16, device="npu")
    cache = torch.zeros((1, 4, 1, C8_ROW_BYTES), dtype=torch.uint8, device="npu").view(torch.float8_e4m3fn)
    local = cache[:, :1, 0]
    indices = torch.full((1, 1, 1, 2048 + 128), -1, dtype=torch.int32, device="npu")
    sinks = torch.zeros(4, device="npu")

    with pytest.raises(RuntimeError, match="requires contiguous target KV storage"):
        torch.ops._C_ascend.npu_hy4_kv_quant_sparse_flash_attention(
            query, cache[:, ::2], indices, sinks, 576**-0.5, dfly_kv=local
        )


def test_qsfa_rejects_mixed_dfly_and_paged_layouts():
    assert enable_custom_op()
    query = torch.zeros((1, 1, 32, 576), dtype=torch.bfloat16, device="npu")
    kv = torch.zeros((1, 64, 1, C8_ROW_BYTES), dtype=torch.float8_e4m3fn, device="npu")
    ids = torch.zeros((1, 1, 1, 2048), dtype=torch.int32, device="npu")
    sink = torch.zeros(32, device="npu")
    table = torch.zeros((1, 1), dtype=torch.int32, device="npu")
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        torch.ops._C_ascend.npu_hy4_kv_quant_sparse_flash_attention(
            query, kv, ids, sink, 576**-0.5, dfly_kv=kv[:, :1, 0], block_table=table
        )


def _reference(query, key, value, indices, valid, sinks, scale):
    batch, rows, heads, _ = query.shape
    positions = indices.masked_fill(~valid, 0).long()
    positions = positions[:, :, None, :].expand(-1, -1, heads, -1)
    scores = query.flatten(1, 2).float() @ key.transpose(-1, -2)
    scores = scores.view(batch, rows, heads, -1).mul_(scale)
    selected = scores.gather(-1, positions).masked_fill_(~valid[:, :, None, :], -torch.inf)
    sink_logits = sinks.view(1, 1, heads, 1).expand(batch, rows, -1, -1)
    weights = torch.cat((selected, sink_logits), dim=-1).softmax(dim=-1)[..., :-1]
    # Scatter-add preserves the weight of every occurrence of a repeated index.
    dense_weights = torch.zeros_like(scores).scatter_add_(-1, positions, weights)
    return (dense_weights.flatten(1, 2) @ value).view(batch, rows, heads, -1)


@pytest.mark.parametrize("paged", [False, True], ids=["window-64h", "paged-tail"])
@torch.inference_mode()
def test_hy4_decode_routes_and_outputs(paged):
    assert enable_custom_op()
    batch = 6
    heads, width, capacity = (32, 2054, 2112) if paged else (64, 512, 512)
    rng = torch.Generator().manual_seed(1217)
    query = torch.randn(batch, 1, heads, 576, generator=rng).bfloat16()
    payload = (torch.randn(batch, capacity, 512, generator=rng) * 0.25).to(torch.float8_e4m3fn)
    rope = (torch.randn(batch, capacity, 64, generator=rng) * 0.25).bfloat16()
    scales = torch.tensor([0.125, 0.25, 0.5, 1.0]).expand(batch, capacity, 4).contiguous()
    packed = pack_c8_components(payload, rope, scales).view(batch, capacity, 1, C8_ROW_BYTES)
    value = payload.float() * scales.repeat_interleave(128, dim=-1)
    key = torch.cat((value, rope.float()), dim=-1)
    table = None
    if paged:
        # All six queries share the same physical pages in a non-identity order.
        table = torch.randperm(33, generator=rng).int().repeat(batch, 1)
        packed = packed[0].view(33, 64, 1, C8_ROW_BYTES)
        key = key[0].view(33, 64, 576)[table.long()].reshape(batch, capacity, 576)
        value = key[..., :512]
    ids = torch.arange(width, dtype=torch.int32).repeat(batch, 1, 1)
    ids[0, :, :-6] = -1
    ids[1, :, 5::17] = -1
    ids[2, :, 2:4] = 0
    ids[3, :, :] = -1
    lengths = torch.tensor([width, width, 65, width, 64, 1], dtype=torch.int32)
    sinks = torch.linspace(-3.0, 6.0, heads)
    layout = dict(
        layout_query="BSND",
        layout_kv="PA_BSND" if paged else "BSND",
        actual_seq_lengths_kv=lengths.npu(),
        block_table=table.npu() if table is not None else None,
    )
    args = (query.npu(), packed.npu().view(torch.float8_e4m3fn), ids.unsqueeze(2).npu(), sinks.npu())
    assert _use_hy4_qsfa(*args, layout)
    assert not _use_hy4_qsfa(*args, {**layout, "sparse_block_size": 2})
    assert not _use_hy4_qsfa(*args, {**layout, "actual_seq_lengths_kv": None})
    if paged:
        assert not _use_hy4_qsfa(*args, {**layout, "block_table": None})
        assert not _use_hy4_qsfa(*args, {**layout, "block_table": layout["block_table"][:, :-1]})
    scale = 576**-0.5
    actual = c8_sparse_attention(*args, scale, **layout).cpu()
    valid = (ids >= 0) & (ids < lengths[:, None, None])
    expected = _reference(query, key, value, ids, valid, sinks, scale)
    assert torch.count_nonzero(actual[3]).item() == 0
    torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize("slots", [1, 6])
@pytest.mark.parametrize(
    "block,columns", [(64, 37), (64, 16384), (192, 8192), (192, 16383), (320, 33), (4032, 5), (4096, 1)]
)
@torch.inference_mode()
def test_hy4_raw_paged_decode_matches_compact_pipeline(slots, block, columns):
    """Compare direct paged reads against the complete pre-fusion IndexPool path."""
    assert enable_custom_op()
    batch, width = 3, 2048
    # Logical pages can share physical pages. Exercise the last table column without a huge cache.
    physical_pages = batch * min(columns, max(2, 4096 // block))
    rows = physical_pages * block
    rng = torch.Generator().manual_seed(1218)
    query = torch.randn(batch, slots, 32, 576, generator=rng).bfloat16().npu()
    sink = torch.linspace(-3.0, 6.0, 32).npu()
    scale = 576**-0.5
    cache = torch.full((rows, 1000), 255, dtype=torch.uint8)
    cache[:, :C8_ROW_BYTES] = pack_c8_components(
        torch.randn(rows, 512, generator=rng).to(torch.float8_e4m3fn),
        torch.randn(rows, 64, generator=rng).bfloat16(),
        torch.rand(rows, 4, generator=rng),
    )
    cache = cache.npu()
    table = torch.randint(physical_pages, (batch, columns), generator=rng, dtype=torch.int32).npu()
    groups = torch.randint(columns * block // 4, (batch, slots, width // 4), generator=rng)
    positions = (4 * groups[..., None] + torch.arange(4)).flatten(2)
    positions[0, :, 1:4] = 0
    positions[0, :, 5::17] = -1
    positions[1, :, :-1] = -1
    if columns > 1:
        boundary = (columns - 1) * block
        positions[0, :, 6:9] = torch.arange(boundary - 1, boundary + 2)
    positions[1, :, -1] = columns * block - 1
    positions[-1, -1] = -1
    positions = positions.int().npu()
    packed = gather_packed_c8_rows(cache, table, block, positions.flatten(1))
    expected = attend_compact_c8(
        query.flatten(0, 1),
        packed.view(batch * slots, width, C8_ROW_BYTES),
        positions.flatten(0, 1),
        sink,
        scale,
        fuse_metadata=True,
    )
    layer = SimpleNamespace(learnable_sink_param=sink, scale=scale, cache_width=cache.size(1))
    selected = positions.long() if slots == 1 else positions
    actual = AscendHYV4FlashAttention.attend_paged_c8(layer, query.flatten(0, 1), cache, table, block, selected)
    assert actual is not None
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
