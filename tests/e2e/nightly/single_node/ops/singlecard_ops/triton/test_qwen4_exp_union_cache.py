# SPDX-License-Identifier: Apache-2.0
"""Check compact Union page allocation and BF16 overlays on A5."""

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.attention_dispatch import (
    build_qsa_request_plan,
    dispatch_qsa_attention,
    prepare_qsa_union_batches,
)
from vllm_ascend.models.qwen4_exp.union_layout import prepare_union_layout
from vllm_ascend.ops.triton.qwen4_exp.union_cache import materialize_prepared_pages
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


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
@torch.inference_mode()
def test_union_history_overlay(table, history, queries, bound, expected_pages, expected_restore):
    num_pages, dim = 6, 256
    lengths = [prefix + count for prefix, count in zip(history, queries)]
    slots = [
        row[pos // 128] * 128 + pos % 128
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

    # E4M3 0x38 and 0x40 encode 1 and 2. E8M0 127 is a unit scale.
    shape = (num_pages, 128, 1, dim)
    cache = (
        torch.full(shape, 0x38, dtype=torch.uint8, device=device),
        torch.full(shape, 0x40, dtype=torch.uint8, device=device),
        torch.full((num_pages, 128, dim // 32), 127, dtype=torch.uint8, device=device),
        torch.full((num_pages, 4 * dim), 127, dtype=torch.uint8, device=device),
    )
    current_k = torch.full((len(slots), 1, dim), 3, dtype=torch.bfloat16, device=device)
    current_v = torch.full_like(current_k, 4)
    out_k, out_v = materialize_prepared_pages(
        cache, (current_k, current_v), layout.pages, layout.current_destinations, restore_indices=layout.restore_indices
    )
    assert out_k.shape == out_v.shape == (len(expected_pages), 128, 1, dim)
    for row, prefix, length in zip(layout.block_table.cpu(), history, lengths):
        for output, old, fresh in ((out_k, 1, 3), (out_v, 2, 4)):
            actual = output.cpu()[row.long()].flatten(0, 1)[:length]
            assert (actual[:prefix] == old).all()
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
    prepared = prepare_qsa_union_batches(plan, positions + 1, lengths, table)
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
    reference_plan = prepare_qsa_union_batches(plan, positions + 1, lengths, reference_table)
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
