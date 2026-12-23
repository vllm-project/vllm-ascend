# SPDX-License-Identifier: Apache-2.0
"""Check compact Union page allocation and BF16 overlays on A5."""

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.attention_dispatch import (
    build_qsa_request_plan,
    dispatch_qsa_attention,
    prepare_qsa_union_batches,
)
from vllm_ascend.models.qwen4_exp.union_layout import prepare_union_layout
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages, prepare_union_pages
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")

ASCEND_MAX_CORE_DIM = 65535
PAGE_SIZE = 128
TOKENS_PER_GROUP = 4
MX_CHANNELS_PER_SCALE = 32
E8M0_BIAS = 127


def test_sparse_union_marks_last_three_direct_candidates():
    # Only the last three LI slots reference pages 1-3. The open tail needs page 16.
    plan = build_qsa_request_plan(torch.tensor([0, 2]), 2, torch.tensor([True]))
    table = torch.arange(17, dtype=torch.int32, device="npu")[None, :]
    lengths = torch.tensor([2050], dtype=torch.int32, device="npu")
    prepared = prepare_qsa_union_batches(plan, lengths, table, candidate_slots=512)
    indices = torch.full((2, 512), -1, dtype=torch.int32, device="npu")
    indices[:, 0] = 0
    indices[:, -3:] = torch.tensor([32, 64, 96], dtype=torch.int32, device="npu")
    positions = torch.tensor([2048, 2049], device="npu")
    owners = torch.zeros(2, dtype=torch.int32, device="npu")
    layout = prepare_union_layout(17, positions, indices, positions, lengths, owners, table, prepared, None)
    assert layout.pages.tolist() == [0, 1, 2, 3, 16]
    assert layout.current_destinations.tolist() == [512, 513]


@pytest.mark.parametrize("rows", [1, ASCEND_MAX_CORE_DIM + 1])
def test_sparse_union_marks_strided_groups(rows):
    # Keep the sparse path even when the row count exceeds the launch limit.
    request_superset_limit = 4096
    table = torch.full((1, request_superset_limit + 1), -1, dtype=torch.int32)
    table[0, :2] = torch.tensor([2, 0])
    # Two group IDs and three residual positions, interleaved with padding.
    columns = 2 + TOKENS_PER_GROUP - 1
    indices = torch.full((rows, 2 * columns), -1, dtype=torch.int32)
    indices[0, 0], indices[-1, 2] = 0, PAGE_SIZE // TOKENS_PER_GROUP
    length = PAGE_SIZE + TOKENS_PER_GROUP
    pages, destinations, _, _ = prepare_union_pages(
        3,
        torch.full((rows,), 3, device="npu"),
        indices.npu()[:, ::2],
        torch.full((rows,), length - 1, device="npu"),
        torch.tensor([length], device="npu"),
        torch.zeros(rows, dtype=torch.int64, device="npu"),
        table.npu(),
        0,
    )
    assert pages.tolist() == [0, 2]
    assert (destinations == 3).all()


@pytest.mark.parametrize(
    ("table", "history", "queries", "bound", "expected_pages", "expected_restore"),
    [
        # Shared physical page zero, mixed page four and two current-only pages.
        ([[0, 4, 2], [0, 3, -1]], [130, 128], [128, 8], None, [0, 2, 3, 4], [0, 3]),
        ([[4, 0]], [0], [136], 136, [4, 0], []),
        ([[4], [2]], [0, 0], [8, 8], None, [2, 4], []),
        # A loose CPU bound includes padding and overestimates history.
        ([[0, 4, 0]], [2], [130], 300, [0, 4, -1], [0, -1]),
    ],
)
@pytest.mark.parametrize("c4_dim", [None, 192, 256], ids=["c8", "c4-192", "c4-256"])
@torch.inference_mode()
def test_union_history_overlay(table, history, queries, bound, expected_pages, expected_restore, c4_dim):
    num_pages, dim = 6, c4_dim or 256
    lengths = [prefix + count for prefix, count in zip(history, queries)]
    slots = [
        row[pos // PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE
        for row, prefix, length in zip(table, history, lengths)
        for pos in range(prefix, length)
    ]
    starts = torch.tensor([0, *queries]).cumsum(0)
    plan = build_qsa_request_plan(starts, len(slots), torch.ones(len(queries), dtype=torch.bool))
    device = torch.device("npu")
    unused = torch.empty(len(slots), dtype=torch.int32, device=device)
    layout = prepare_union_layout(
        num_pages,
        torch.tensor(slots, device=device),
        unused[:, None].expand(-1, 4),
        unused,
        torch.tensor(lengths, dtype=torch.int32, device=device),
        unused,
        torch.tensor(table, dtype=torch.int32, device=device),
        plan,
        {},
        packed_prefill=True,
        single_seq_len_bound=bound,
        active_table_cols=len(table[0]),
    )
    assert layout.pages.tolist() == expected_pages
    assert layout.restore_indices.tolist() == expected_restore

    # Build the BF16 reference in logical channel order before packing E8M0 scales.
    shape = (num_pages, PAGE_SIZE, 1, dim)
    page = torch.arange(num_pages)
    if c4_dim:
        # E2M1 codes 1..6, with opposite signs in the low and high nibbles.
        levels = torch.tensor([0.5, 1, 1.5, 2, 3, 4]).view(-1, 1, 1, 1)
        key = levels * torch.tensor([1, -1]).repeat(dim // 2)
        magnitude = (page + 1).byte().view(-1, 1, 1, 1)
        codes = (magnitude | (magnitude << 4)).expand(num_pages, PAGE_SIZE, 1, dim // 2)
        low_sign, high_sign = 0x08, 0x80
        packed = torch.stack((codes | high_sign, codes | low_sign), dim=1).to(device)
        packed_k, packed_v = packed[:, 0], packed[:, 1]
    else:
        key = (page + 1).view(-1, 1, 1, 1).float()
        packed_k = key.expand(shape).to(torch.float8_e4m3fn).contiguous().view(torch.uint8).to(device)
        packed_v = (-key).expand(shape).to(torch.float8_e4m3fn).contiguous().view(torch.uint8).to(device)
    value = -key
    k_exp = (
        page[:, None, None] + torch.arange(PAGE_SIZE)[:, None] + torch.arange(dim // MX_CHANNELS_PER_SCALE)
    ) % 11 - 5
    v_exp = (page[:, None] + torch.arange(dim)) % 13 - 6
    ref_k = key * torch.exp2(k_exp.float()).repeat_interleave(MX_CHANNELS_PER_SCALE, dim=-1).unsqueeze(2)
    ref_v = (value * torch.exp2(v_exp.float())[:, None, None, :]).expand(shape)

    def pad_pages(tensor: torch.Tensor, pad_bytes: int) -> torch.Tensor:
        flat = tensor.reshape(num_pages, -1)
        backing = torch.full((num_pages, flat.shape[1] + pad_bytes), 140, dtype=tensor.dtype, device=tensor.device)
        backing[:, : flat.shape[1]] = flat
        return backing[:, : flat.shape[1]].view(tensor.shape)

    cache = (
        packed_k,
        packed_v,
        pad_pages((k_exp + E8M0_BIAS).to(device=device, dtype=torch.uint8), 64),
        pad_pages(
            (v_exp + E8M0_BIAS).repeat_interleave(2, dim=-1).repeat(1, 2).to(device=device, dtype=torch.uint8),
            128,
        ),
    )
    current_k = torch.full((len(slots), 1, dim), 3, dtype=torch.bfloat16, device=device)
    current_v = torch.full_like(current_k, 4)
    out_k, out_v = materialize_prepared_pages(
        cache, (current_k, current_v), layout.pages, layout.current_destinations, restore_indices=layout.restore_indices
    )
    assert out_k.shape == out_v.shape == (len(expected_pages), PAGE_SIZE, 1, dim)
    for output, reference, fresh in ((out_k, ref_k, 3), (out_v, ref_v, 4)):
        restored = output.cpu()
        for source, row, prefix, length in zip(table, layout.block_table.cpu(), history, lengths):
            actual = restored[row.long()].flatten(0, 1)[:length]
            expected = reference[source].flatten(0, 1)[:prefix].bfloat16()
            torch.testing.assert_close(actual[:prefix], expected, rtol=0, atol=0)
            assert (actual[prefix:] == fresh).all()


@torch.inference_mode()
def test_shared_prefix_union_matches_distinct_page_reference():
    enable_custom_op()
    requests, width, dim, pool = 16, 128, 256, 2048
    rows = requests * width
    shared = torch.arange(124, dtype=torch.int32).expand(requests, -1)
    private = torch.arange(124, 188, dtype=torch.int32).reshape(requests, 4)
    reference_table = torch.cat((shared, private), dim=1).npu()
    table = reference_table + 900
    slots = (table[:, -1:].long() * 128 + torch.arange(width).npu()).flatten()
    starts = torch.arange(0, rows + 1, width)
    plan = build_qsa_request_plan(starts, rows, torch.ones(requests, dtype=torch.bool))
    lengths = torch.full((requests,), 16384, dtype=torch.int32).npu()
    positions = torch.arange(16384 - width, 16384, dtype=torch.int32).repeat(requests).npu()
    owners = torch.arange(requests, dtype=torch.int32).repeat_interleave(width).npu()
    indices = torch.full((rows, 515), -1, dtype=torch.int32).npu()
    indices[:, :511] = torch.arange(511, dtype=torch.int32).npu()
    indices[:, 511] = (positions + 1) // 4 - 1
    candidate_slots = indices.shape[1] - 3
    prepared = prepare_qsa_union_batches(plan, lengths, table, candidate_slots=candidate_slots)
    layout = prepare_union_layout(
        pool,
        slots,
        indices,
        positions,
        lengths,
        owners,
        table,
        prepared,
        None,
        step_layouts={},
        active_table_cols=128,
        superset_page_budget_ok=True,
        packed_prefill=True,
    )
    assert layout.pages.numel() == 188
    assert layout.restore_indices.numel() == 172
    torch.testing.assert_close(layout.block_table, reference_table)

    shape = (pool, 128, 1, dim)
    cache = (
        torch.full(shape, 0x38, dtype=torch.uint8, device="npu"),
        torch.full(shape, 0x40, dtype=torch.uint8, device="npu"),
        torch.full((pool, 128, dim // 32), 127, dtype=torch.uint8, device="npu"),
        torch.full((pool, 4 * dim), 127, dtype=torch.uint8, device="npu"),
    )
    current = tuple(torch.randn(rows, 1, dim, dtype=torch.bfloat16).npu() for _ in range(2))
    actual = materialize_prepared_pages(
        cache, current, layout.pages, layout.current_destinations, restore_indices=layout.restore_indices
    )
    reference = tuple(torch.full((188, 128, 1, dim), x, dtype=torch.bfloat16) for x in (1, 2))
    for expected, fresh, restored in zip(reference, current, actual):
        expected[127::4] = fresh.cpu().reshape(requests, width, 1, dim)
        torch.testing.assert_close(restored.cpu(), expected, rtol=0, atol=0)

    query = torch.randn(rows, 12, dim, dtype=torch.bfloat16).npu()
    reference_plan = prepare_qsa_union_batches(plan, lengths, reference_table, candidate_slots=candidate_slots)
    expected_output = dispatch_qsa_attention(
        query,
        reference[0].npu(),
        reference[1].npu(),
        indices,
        reference_table,
        owners,
        positions,
        lengths,
        torch.empty_like(query),
        reference_plan,
    )
    actual_output = dispatch_qsa_attention(
        query,
        *actual,
        indices,
        layout.block_table,
        owners,
        positions,
        lengths,
        torch.empty_like(query),
        layout.request_plan,
    )
    torch.testing.assert_close(actual_output, expected_output, rtol=0, atol=0)


@pytest.mark.parametrize("hnd", [False, True])
def test_union_restores_distinct_kv_heads(hnd):
    def pack(x):
        return (x.transpose(1, 2) if hnd else x).contiguous().npu()

    payload = torch.full((2, 128, 2, 256), 0x38, dtype=torch.uint8)
    ks = torch.tensor([127, 128], dtype=torch.uint8).view(1, 1, 2, 1).expand(2, 128, 2, 8)
    vs = torch.tensor([129, 130], dtype=torch.uint8).view(1, 1, 2, 1).expand(2, 2, 2, 512)
    cache = tuple(map(pack, (payload, payload, ks, vs)))
    fresh = torch.arange(512, dtype=torch.bfloat16, device="npu").view(1, 2, 256)
    restored = materialize_prepared_pages(
        cache, (fresh, -fresh), torch.tensor([1], device="npu"), torch.tensor([17], device="npu")
    )
    for actual, scales, overlay in zip(restored, ([1, 2], [4, 8]), (fresh, -fresh)):
        expected = torch.tensor(scales, dtype=torch.bfloat16).view(1, 1, 2, 1).expand(1, 128, 2, 256).clone()
        expected[:, 17] = overlay.cpu()
        torch.testing.assert_close(actual, pack(expected), rtol=0, atol=0)


@pytest.mark.skipif(not HAS_TRITON, reason="Requires Triton")
@torch.inference_mode()
def test_union_mxfp4_grid_stride_reaches_last_tile_and_current_row():
    # Both paths have 65,536 logical tasks. Only the last page/row is live,
    # so returning on padding would lose the final task of each program.
    heads, dim = 4, 192
    restore_rows_per_tile = 32
    rows = (ASCEND_MAX_CORE_DIM + 1) // heads
    pages = rows // (PAGE_SIZE // restore_rows_per_tile)
    # E2M1 pairs 0x22 and 0x44 decode to unit-scale K=1 and V=2.
    key = torch.full((1, PAGE_SIZE, heads, dim // 2), 0x22, dtype=torch.uint8, device="npu")
    scales = torch.full((1, PAGE_SIZE, heads, dim // MX_CHANNELS_PER_SCALE), E8M0_BIAS, dtype=torch.uint8, device="npu")
    cache = (key, torch.full_like(key, 0x44), scales, scales)
    fresh = torch.full((rows, heads, dim), 3, dtype=torch.bfloat16, device="npu")
    restore = torch.full((pages, 2), -1, dtype=torch.int32)
    restore[-1, 0] = pages - 1
    slots = torch.full((rows, 2), -1, dtype=torch.int64)
    slots[-1, 0] = 0
    k, v = materialize_prepared_pages(
        cache,
        (fresh, -fresh),
        torch.zeros(pages, 2, dtype=torch.int64, device="npu")[:, 0],
        slots.npu()[:, 0],
        restore_indices=restore.npu()[:, 0],
    )
    for output, history, current in ((k, 1, 3), (v, 2, -3)):
        assert (output[-1].cpu() == history).all()
        assert (output[0, 0].cpu() == current).all()
