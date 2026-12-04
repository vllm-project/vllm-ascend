# SPDX-License-Identifier: Apache-2.0
"""CPU interpreter checks; TRITON_INTERPRET=1, no NPU or model workload."""

import os
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.hy_v4_flash import attention_ops as attention_ops
from vllm_ascend.models.hy_v4_flash import cache as cache_ops
from vllm_ascend.models.hy_v4_flash import dfly_speculator
from vllm_ascend.models.hy_v4_flash.attention_metadata import PackedC8KV

pytestmark = pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1", reason="requires CPU Triton interpreter")


@pytest.mark.parametrize("candidates", [1, 7, 128, 2048, 2054])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_compact_integer_indices_matches_stable_partition(candidates, dtype):
    rng = torch.Generator().manual_seed(1024)
    values = torch.randint(-2, 97, (7, candidates), generator=rng, dtype=dtype)
    values[0].fill_(-1)
    values[1].fill_(17)
    values[2, ::2] = -1
    values[3, candidates // 2 :] = -1
    values[4, : candidates // 2] = -1
    # Exercise a non-contiguous row stride, plus repeated values and holes.
    storage = torch.full((7, candidates + 3), -33, dtype=dtype)
    storage[:, :candidates].copy_(values)
    actual = torch.empty_like(values)
    mask = torch.empty_like(values, dtype=torch.bool)
    cache_ops._compact_c8_positions_and_mask[(values.size(0),)](
        storage, actual, mask, candidates, storage.stride(0), 1 << (candidates - 1).bit_length()
    )
    expected = torch.full_like(values, -1)
    for i, row in enumerate(values):
        valid = row[row >= 0]
        expected[i, : valid.numel()] = valid
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(mask, expected < 0)


@pytest.mark.parametrize("batch,padded", [(1, 1), (1, 3), (3, 3), (9, 16), (17, 32), (33, 64)])
@pytest.mark.parametrize("mrope_dims", [0, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hidden_size", [19, 1025])
def test_fused_query_matches_reference(batch, padded, mrope_dims, dtype, hidden_size):
    width = 6
    count = padded * width
    ends = torch.arange(batch + 1, dtype=torch.int32) * width
    mapping = torch.arange(batch).flip(0)
    positions = torch.arange(batch * width, dtype=torch.int64) + 100
    # Include max-model-len rejection as well as num_sampled=0.
    positions[-width:] = 255
    sampled = torch.ones(batch, dtype=torch.int32)
    sampled[::3] = 0
    rejected = torch.arange(batch, dtype=torch.int32) % width
    previous = torch.arange(batch * 2).reshape(batch, 2)
    hidden = torch.arange(batch * width * (hidden_size + 3), dtype=torch.float32)
    hidden = hidden.to(dtype).reshape(batch * width, hidden_size + 3)[:, :hidden_size]
    delta = torch.arange(batch, dtype=torch.int32) * 13
    inputs = dfly_speculator.DFlyProposeInputs(
        ends, positions, mapping, sampled, rejected, previous, hidden, torch.zeros(batch), torch.arange(batch)
    )

    def buffers():
        spec = object.__new__(dfly_speculator.FlashDFlySpeculator)
        spec.num_query_per_req = width
        spec.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=256))
        spec.device = torch.device("cpu")
        spec.model = SimpleNamespace(config=SimpleNamespace(mask_token_id=99))
        spec.model_state = SimpleNamespace(rope_state=SimpleNamespace(prefill_delta=SimpleNamespace(gpu=delta)))
        spec.offsets = torch.arange(width)
        spec.input_buffers = SimpleNamespace(
            input_ids=torch.full((count,), -77, dtype=torch.int32),
            positions=torch.full((count,), -77, dtype=torch.int64),
            is_padding=torch.zeros(count, dtype=torch.bool),
            query_start_loc=torch.full((padded + 1,), -77, dtype=torch.int32),
            seq_lens=torch.full((padded,), -77, dtype=torch.int32),
        )
        spec.target_hidden_states = torch.full((padded, hidden_size), -77.0, dtype=dtype)
        spec.active_requests = torch.ones(padded, dtype=torch.bool)
        spec.source_rows = torch.full((padded,), -77, dtype=torch.int64)
        spec.anchors = torch.full((padded,), -77, dtype=torch.int64)
        spec.mrope_positions = torch.full((mrope_dims, count), -77, dtype=torch.int64) if mrope_dims else None
        return spec

    reference, actual = buffers(), buffers()
    reference._prepare_query_reference(inputs, batch, padded)
    b = actual.input_buffers
    dfly_speculator._prepare_query_kernel[(padded,)](
        b.input_ids,
        b.positions,
        b.is_padding,
        b.query_start_loc,
        b.seq_lens,
        actual.target_hidden_states,
        actual.active_requests,
        actual.source_rows,
        actual.anchors,
        actual.mrope_positions if mrope_dims else b.positions,
        ends,
        positions,
        mapping,
        sampled,
        rejected,
        previous,
        hidden,
        delta,
        batch,
        padded,
        width,
        8,
        hidden_size,
        hidden.stride(0),
        hidden_size,
        previous.stride(0),
        mrope_dims,
        count if mrope_dims else 0,
        99,
        256,
        dfly_speculator.HIDDEN_BLOCK,
    )
    for name in vars(b):
        torch.testing.assert_close(getattr(b, name), getattr(reference.input_buffers, name), rtol=0, atol=0)
    for name in ("target_hidden_states", "active_requests", "source_rows", "anchors"):
        torch.testing.assert_close(getattr(actual, name), getattr(reference, name), rtol=0, atol=0)
    if mrope_dims:
        torch.testing.assert_close(actual.mrope_positions, reference.mrope_positions, rtol=0, atol=0)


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
    dfly_speculator._prepare_c8_metadata_kernel[(padded, width)](
        actual,
        table,
        snapshot,
        current,
        active,
        sources,
        anchors,
        batch,
        width,
        topk,
        window,
        snapshot.stride(0),
        snapshot.stride(1),
        current.stride(0),
        current.stride(1),
        table.stride(0),
        columns,
        shape[-1],
        dfly_speculator.PREPARE_BLOCK,
    )
    expected = dfly_speculator.build_reuse_indices(snapshot[sources], anchors, width, window, active)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(table[:batch], current.to(torch.int32), rtol=0, atol=0)
    assert table[batch:].eq(0).all()


@pytest.mark.parametrize("prepacked", [False, True])
def test_native_context_respects_packed_reader_mask(prepacked):
    selected = torch.tensor([[1, -1, 2], [-1, -1, -1]])
    torch.manual_seed(1024)
    kv = torch.randn(2, 3, 576, dtype=torch.float32)
    query = torch.randn(2, 2, 576, dtype=torch.bfloat16)
    sink = torch.zeros(2)
    nope, rope = kv[..., :512].unsqueeze(2), kv[..., 512:].unsqueeze(2)
    if prepacked:
        nope, rope = cache_ops.compact_kv_rows(selected, nope, rope)
        mask = torch.tensor([[False, False, True], [True, True, True]])[:, None, None]
        rows = PackedC8KV(torch.cat((nope, rope), -1).squeeze(2), mask)
    else:
        rows = (nope, rope, selected.lt(0)[:, None, None])
    actual = attention_ops.native_mla_context(
        query,
        selected,
        rows,
        sink,
        0.04,
    )
    expected = attention_ops.native_mla_context(
        query,
        selected,
        kv,
        sink,
        0.04,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mask_stop", [False, True])
def test_prefill_argmax_matches_upstream_with_chunked_rows(mask_stop):
    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

    from vllm_ascend.models.hy_v4_flash.prefill import sample_prefill

    vocab = 8201
    logits = torch.zeros((4, vocab + 3))[:, :vocab]
    logits[0, [5, 8194]] = 9  # Equal maxima on different tiles.
    logits[1, 17] = float("nan")
    logits[1, 8199] = 11
    logits[2].fill_(float("nan"))
    logits[3, [2, 3, 8198]] = torch.tensor([8.0, 7.0, 10.0])
    batch = SimpleNamespace(
        idx_mapping=torch.tensor([1, 3, 0, 2], dtype=torch.int32),
        positions=torch.tensor([8, 15, 6, 17, 19, 7], dtype=torch.int64),
        logits_indices=torch.tensor([2, 3, 4, 5]),
        seq_lens=torch.tensor([7, 18, 20, 8], dtype=torch.int32),
    )
    lens = torch.tensor([20, 9, 8, 18], dtype=torch.int32)
    bias = SimpleNamespace(
        min_lens=SimpleNamespace(gpu=torch.tensor([18, 10, 10, 18])),
        num_stop_token_ids=SimpleNamespace(gpu=torch.tensor([0, 1, 2, 1])),
        stop_token_ids=SimpleNamespace(gpu=torch.tensor([[0, 0], [5, 0], [8198, 2], [8199, 0]])),
    )
    expected = logits.clone()
    if mask_stop:
        expected[0, 5] = -torch.inf
        expected[3, [8198, 2]] = -torch.inf
    token, sampled, rejected = sample_prefill(logits, batch, bias, lens, mask_stop)
    assert torch.equal(token, greedy_argmax(expected))
    assert sampled.tolist() == [0, 1, 1, 1] and rejected.tolist() == [0, 0, 0, 0]
    assert logits[0, 5] == 9 and logits[3, 8198] == 10


@pytest.mark.parametrize("with_tables", [False, True])
def test_prefill_row_entry_preserves_prompt_state(with_tables):
    from vllm_ascend.models.hy_v4_flash.prefill import prepare_hy4_prefill_inputs

    buffers = SimpleNamespace(
        input_ids=torch.full((8,), -1, dtype=torch.int32),
        positions=torch.full((8,), -1, dtype=torch.int64),
        seq_lens=torch.full((4,), -1, dtype=torch.int32),
    )
    ids = torch.arange(32, dtype=torch.int32).view(4, 8)
    states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=ids),
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([2, 0, 3, 0], dtype=torch.int32)),
        prefill_len=SimpleNamespace(gpu=torch.tensor([4, 8, 7, 8], dtype=torch.int32)),
        next_prefill_tokens=torch.full((2, 4), -1, dtype=torch.int32),
    )
    mapping = torch.tensor([2, 0], dtype=torch.int32)
    starts = torch.tensor([0, 3, 5], dtype=torch.int32)
    tables = None
    if with_tables:
        source = torch.arange(16, dtype=torch.int32).view(4, 4) + 1
        gathered = torch.full_like(source, -1)
        tables = SimpleNamespace(
            num_kv_cache_groups=1,
            _num_dirty_rows=3,
            input_block_tables=[gathered],
            block_table_ptrs=torch.tensor([source.data_ptr()]),
            input_block_table_ptrs=torch.tensor([gathered.data_ptr()]),
            block_table_strides=torch.tensor([4]),
            num_blocks=SimpleNamespace(gpu=torch.full((1, 4), 4, dtype=torch.int32)),
            sliding_window_reach=torch.tensor([0]),
            block_sizes_tensor=torch.tensor([2], dtype=torch.int32),
            slot_mappings=torch.full((1, 8), -9, dtype=torch.int64),
            slot_mapping_enabled=torch.tensor([True]),
            _block_table_window_size=4,
            has_sliding_window_groups=False,
        )
    indices, history, attn, _ = prepare_hy4_prefill_inputs(
        buffers, states, mapping, starts, lookback_depth=2, tables=tables, num_tokens=5
    )
    assert buffers.input_ids.tolist() == [19, 20, 21, 2, 3, -1, -1, -1]
    assert buffers.positions.tolist() == [3, 4, 5, 2, 3, -1, -1, -1]
    assert buffers.seq_lens.tolist() == [6, 4, 0, 0]
    assert states.next_prefill_tokens[:, mapping.long()].tolist() == [[22, 0], [0, 0]]
    assert indices.tolist() == [2, 4] and history.tolist() == [[18, 17], [1, 0]]
    if with_tables:
        blocks, slots = attn
        assert torch.equal(blocks[0], source[mapping.long()]) and not gathered[2].any()
        assert slots.tolist() == [[21, 22, 23, 4, 5]]
    else:
        assert attn is None
