# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, pack_c8_components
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
        block_table=table.npu() if paged else None,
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
    actual = torch.ops._C_ascend.npu_hy4_kv_quant_sparse_flash_attention(
        query, cache.view(-1, block, 1, 1000), positions.unsqueeze(2), sink, scale, None, table
    )
    torch.testing.assert_close(actual.flatten(0, 1), expected, rtol=0, atol=0)
