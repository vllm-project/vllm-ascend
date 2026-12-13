# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the optional 310P Qwen4 native schedule."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend._310p.models.qwen4_exp import qsa_long
from vllm_ascend._310p.models.qwen4_exp.native_decode_schedule import (
    NativeDecodeSchedule,
    padded_gather_rows,
    split_page_table,
)
from vllm_ascend.ascend_config import AscendConfig


def test_native_default_off():
    assert not AscendConfig(sparse_kv_offload_config=None).enable_native_sparse_attention
    assert AscendConfig(
        sparse_kv_offload_config=None, enable_native_sparse_attention=True
    ).enable_native_sparse_attention


def test_physical_pages_keep_padding():
    table = torch.tensor([[3, -1, 0]])
    expected = torch.tensor([[15, 16, 17, 18, 19] + [-1] * 5 + list(range(5))], dtype=torch.int32)
    torch.testing.assert_close(split_page_table(table, 5), expected)


@pytest.mark.parametrize("heads", [1, 2])
def test_schedule_refreshes_counts(monkeypatch, heads):
    ops = Mock()
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", ops)
    schedule = NativeDecodeSchedule.allocate(8, heads, 9216, "cpu")
    for visible in (1, 3, 4, 2047, 2048, 2049, 3073, 5):
        li, _, gb, _, count = schedule.prepare(torch.tensor([visible]))
        assert li["seqused_k"].tolist() == [visible // 4]
        assert li["cmp_residual_k"].tolist() == [visible % 4]
        assert gb["seqused_kv"].tolist() == [visible]
        assert count.tolist() == [[min(visible // 4, 512)]] * heads
        assert count.dtype == torch.int32 and count.is_contiguous()
        assert ops.generic_block_sparse_attention_metadata.call_args.args[1] is count


def test_prefill_splits_at_capacity_and_request_boundary(monkeypatch):
    monkeypatch.setattr(qsa_long, "get_ascend_config", lambda: SimpleNamespace(enable_native_sparse_attention=True))
    n = 1032
    positions = torch.cat((torch.arange(2048, 3073), torch.arange(4096, 4103)))
    raw = SimpleNamespace(num_actual_tokens=n, logical_positions=positions, query_start_loc=torch.tensor([0, 1025, n]))
    main = SimpleNamespace(slot_mapping=torch.arange(n), block_table=torch.tensor([[5], [2]]))
    compressed = SimpleNamespace(block_table=torch.tensor([[9], [3]]))
    x = torch.zeros(n, 1, 1)
    monkeypatch.setattr(qsa_long, "_update_indexer", lambda *args: (x, x))
    monkeypatch.setattr(qsa_long, "_write_slots", lambda *args: None)
    calls = []

    def select(query, cache, table, visible, length):
        calls.append((len(query), int(table[0]), int(visible[0]), length))
        return query

    def attention(query, key, value, table, groups, visible, scale, length):
        return torch.full_like(query, int(table[0]))

    module = SimpleNamespace(select_groups=select, native_attention=attention)
    monkeypatch.setitem(sys.modules, qsa_long.__package__ + ".qsa_native", module)
    output = torch.empty_like(x)
    qsa_long.sparse_paged_qsa(
        SimpleNamespace(compress_ratio=4), x, positions, x, x, x, (x, x), output, main, raw, compressed, 1 / 16, 2048
    )
    assert calls == [(1024, 9, 2049, 3072), (1, 9, 3073, 3073), (7, 3, 4097, 4103)]
    assert (output[:1025] == 5).all() and (output[1025:] == 2).all()


@pytest.mark.parametrize("size", [1, 96, 127, 128, 129, 1023, 1024, 1025])
def test_gather_padding_never_uses_an_unmapped_row(size):
    rows = torch.arange(size, dtype=torch.long) + 123
    aligned = padded_gather_rows(rows, 128)
    assert len(aligned) == ((size + 127) // 128) * 128
    torch.testing.assert_close(aligned[:size], rows)
    assert (aligned[size:] == rows[-1]).all()


@pytest.mark.parametrize("width", [4, 64, 96, 128, 160, 384])
@pytest.mark.parametrize("gap", [0, 3])
def test_graph_slot_stores_update_physical_pages(width, gap):
    backing = torch.full((4, width + gap, 1, 8), -1.0)
    cache = backing[:, :width]
    slots = torch.tensor([3 * width, 2 * width - 1, 0])
    rows = torch.arange(24, dtype=cache.dtype).reshape(3, 1, 8)
    expected = backing.clone()
    for slot, row in zip(slots.tolist(), rows, strict=True):
        expected[slot // width, slot % width] = row
    qsa_long._write_graph_slots(cache, slots, rows)
    torch.testing.assert_close(backing, expected, rtol=0, atol=0)
