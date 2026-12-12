# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.hy_v4_flash import dfly as draft_ops
from vllm_ascend.ops.triton.spec_decode.dfly_paged_c8 import try_prepare_draft_c8_metadata
from vllm_ascend.worker.v2.spec_decode.dfly import speculator as dfly_speculator

pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1" or not HAS_TRITON, reason="requires an installed CPU Triton interpreter"
)


@pytest.mark.parametrize("strided", [False, True])
def test_norm_and_gate_wrappers_preserve_bf16_rounding_and_inputs(strided):
    generator = torch.Generator().manual_seed(1024)
    hidden = torch.randn(3, 16, generator=generator).bfloat16()
    residual = torch.randn(3, 16, generator=generator).bfloat16()
    if strided:
        hidden, residual = hidden[:, ::2], residual[:, ::2]
    weight = torch.randn(hidden.shape[1], generator=generator).bfloat16()
    gate = torch.randn(hidden.shape[1], generator=generator).bfloat16()
    norm = SimpleNamespace(weight=weight, variance_epsilon=1e-6)
    original = [t.clone() for t in (hidden, residual, weight, gate)]

    def reference(x):
        value = x.float()
        return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6) * weight.float()).bfloat16()

    dual = draft_ops.dual_rms_concat(hidden, residual, norm, norm)
    torch.testing.assert_close(dual, torch.cat((reference(hidden), reference(residual)), -1), atol=2**-6, rtol=2**-6)
    updated = (hidden.float() + residual.float()).bfloat16()
    normalized, actual_updated = draft_ops.rounded_add_rms_norm(hidden, residual, norm)
    torch.testing.assert_close(actual_updated, updated, atol=0, rtol=0)
    torch.testing.assert_close(normalized, reference(updated), atol=2**-6, rtol=2**-6)
    product = (gate.float() * residual.float()).bfloat16()
    expected = (hidden.float() + product.float()).bfloat16()
    torch.testing.assert_close(draft_ops.gated_residual(hidden, residual, gate), expected, atol=0, rtol=0)
    for actual, before in zip((hidden, residual, weight, gate), original):
        torch.testing.assert_close(actual, before, atol=0, rtol=0)


@pytest.mark.parametrize("shared_table", [False, True])
def test_paged_field_wrapper_copies_exact_bytes(shared_table):
    cache = torch.arange(8 * 4 * 24).remainder(256).to(torch.uint8).view(8 * 4, 24)
    table = torch.tensor([[6, 2], [7, 1]], dtype=torch.int32)
    positions = torch.tensor([[0, 5, 7], [3, 4, 6]])
    if shared_table:
        table = table[0]
    slots = draft_ops.cache_slots(table, 4, positions)
    expected = cache[slots, 4:20]
    actual = draft_ops.gather_paged_field(cache, table, positions, 4, 4, 20)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("batch,padded", [(1, 3), (3, 3), (9, 16), (33, 64)])
@pytest.mark.parametrize("window,topk", [(0, 4), (7, 19), (128, 1024)])
def test_fused_c8_metadata_overwrites_padding_and_matches_reference(batch, padded, window, topk):
    width, columns = 6, 17
    rng = torch.Generator().manual_seed(1024)
    snapshot = torch.randint(-2, 260, (batch * 3, topk * 2), generator=rng)[:, ::2]
    current = torch.arange(batch * columns * 2).reshape(batch, columns * 2)[:, ::2]
    active = torch.arange(padded) < batch
    active[::3] = False
    sources = torch.arange(padded).clamp_max(batch - 1) * 3
    anchors = torch.arange(padded) + 5
    shape = (padded, width, topk + window + width)
    actual = torch.full(shape, -77, dtype=torch.int64)
    table = torch.full((padded, columns), -77, dtype=torch.int32)
    assert try_prepare_draft_c8_metadata(
        snapshot, current, table, actual, active, sources, anchors, batch, padded, window
    )
    expected = dfly_speculator.build_reuse_indices(snapshot[sources], anchors, width, window, active)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(table[:batch], current.to(torch.int32), rtol=0, atol=0)
    assert table[batch:].eq(0).all()


@pytest.mark.parametrize("queries", [1, 6])
def test_compact_draft_c8_rows_preserves_request_order(queries):
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
    from vllm_ascend.ops.triton.hy_v4_flash.dfly import compact_draft_c8_rows

    batch, candidates = 3, 7
    generator = torch.Generator().manual_seed(1024)
    rows = torch.randint(256, (batch, candidates, C8_ROW_BYTES), dtype=torch.uint8, generator=generator)
    columns = torch.arange(candidates).expand(batch * queries, -1)
    query_ids = torch.arange(batch * queries)[:, None]
    selected = columns.masked_fill((columns + query_ids) % 3 == 0, -1)
    selected[0] = -1
    selected[-1] = columns[-1]

    query_indices = selected if queries == 1 else selected.reshape(batch, queries, candidates)
    packed, indices, lengths, active = compact_draft_c8_rows(rows, query_indices)

    for query, valid in enumerate(selected >= 0):
        source = rows[query // queries]
        count = int(valid.sum())
        expected = source[:1].expand(candidates, -1).clone()
        expected[:count] = source[valid]
        assert torch.equal(packed[query], expected)
        assert lengths[query] == max(count, 1)
        assert active[query] == (count > 0)
        expected_indices = torch.arange(candidates, dtype=torch.int32)
        expected_indices[max(count, 1) :] = -1
        assert torch.equal(indices[query, 0, 0], expected_indices)


@pytest.mark.parametrize("queries", [1, 6])
def test_compact_draft_c8_rows_shares_causal_history(queries):
    from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
    from vllm_ascend.ops.triton.hy_v4_flash.dfly import compact_draft_c8_rows

    batch, history = 3, 9
    candidates = history + queries
    generator = torch.Generator().manual_seed(1024)
    rows = torch.randint(256, (batch, candidates, C8_ROW_BYTES), dtype=torch.uint8, generator=generator)
    selected = torch.arange(candidates).expand(batch, queries, -1).clone()
    selected[0, :, :history] = -1
    selected[1, :, :history:2] = -1
    selected[2].fill_(-1)
    offsets = torch.arange(queries)
    selected[..., -queries:].masked_fill_(offsets[None, :] > offsets[:, None], -1)

    expected, expected_indices, expected_lengths, expected_active = compact_draft_c8_rows(rows, selected)
    packed, indices, lengths, active = compact_draft_c8_rows(rows, selected, share_history=True)
    assert packed.shape == rows.shape
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(lengths, expected_lengths, rtol=0, atol=0)
    torch.testing.assert_close(active, expected_active, rtol=0, atol=0)
    for query, is_active in enumerate(active):
        if is_active:
            count = int(lengths[query])
            assert torch.equal(packed[query // queries, :count], expected[query, :count])
