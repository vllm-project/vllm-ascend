# SPDX-License-Identifier: Apache-2.0
"""CPU parity tests for Qwen4Exp indexer, PLE and GBSA metadata."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import input_adapter, qsa
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState
from vllm_ascend.ops.triton.qwen4_exp import qsa_metadata


def test_indexer_metadata_respects_hisparse_scope_and_device_support(monkeypatch):
    # A nonuniform batch in the HiSparse scope must still take the Torch fallback.
    common = SimpleNamespace(num_actual_tokens=4, num_reqs=2, max_query_len=3, query_start_loc=torch.tensor([0, 1, 4]))
    owners = SimpleNamespace(device=SimpleNamespace(type="npu"))
    monkeypatch.setattr(qsa_metadata, "HAS_TRITON", True)
    monkeypatch.setattr(qsa.qsa_indexer, "_build_qsa_metadata_torch", lambda *a, **kw: None)
    monkeypatch.setattr(
        qsa_metadata, "build_qsa_metadata_ascend", lambda batch, token_to_req_buffer: token_to_req_buffer
    )
    build = qsa.qsa_indexer.build_qsa_metadata
    with qsa.qsa_metadata_build_scope(full_graph=True, use_triton_indexer=True):
        assert build(common, owners) is None
    assert build(common, token_to_req_buffer=owners) is owners
    assert build(common, owners) is owners
    assert build(common, owners, k_work_metadata_buffer=torch.empty(0, 2), request_capacity=16) is owners
    assert build(common, owners, k_work_metadata_buffer=torch.empty(8, 2)) is None
    assert build(common, torch.empty(4)) is None
    empty = SimpleNamespace(num_actual_tokens=0, num_reqs=0, query_start_loc=torch.tensor([0]))
    assert build(empty, owners) is None
    monkeypatch.setattr(qsa_metadata, "HAS_TRITON", False)
    assert build(common, owners) is None


def test_compressed_indexer_skips_work_and_keeps_visible_blocks(monkeypatch):
    spec = qsa.MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, tokens_per_state=4)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=None,
    )
    device = torch.device("cpu")
    builder_cls = qsa.QSAIndexerBackend.get_builder_cls()
    assert builder_cls is qsa.AscendQSACompressedKeyBackend.get_builder_cls()
    assert not builder_cls.supports_draft_decode_metadata_update
    builder = builder_cls(spec, ["compressed"], config, device)
    pcp = qsa.AscendPCPQSAIndexerMetadataBuilder(spec, ["compressed"], config, device)
    for instance in (builder, pcp, pcp.write_builder):
        assert instance.k_work_metadata_buffer.shape == (0, 2)

    starts = torch.tensor([0, 8], dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=8,
        max_query_len=8,
        max_seq_len=8,
        seq_lens=starts[1:],
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        slot_mapping=torch.arange(8),
        block_table_tensor=torch.tensor([[1]], dtype=torch.int32),
        token_to_req_indices=lambda buffer: buffer.zero_(),
    )
    monkeypatch.setattr(qsa.qsa_indexer, "split_decodes_and_prefills", lambda *a, **kw: (0, 1, 0, 8))
    metadata = builder.build(0, common)
    assert metadata.k_work_metadata.shape == (0, 2)
    assert metadata.visible_blocks.index_select(0, torch.tensor([1, 4, 7])).tolist() == [0, 1, 2]


@pytest.mark.parametrize("num_tokens,expected_tile", [(128, 4), (129, 16), (1024, 16), (1025, 16)])
def test_qsa_launch_keeps_live_boundary(monkeypatch, num_tokens, expected_tile):
    class FakeKernel(Mock):
        def __getitem__(self, grid):
            return self

    token = FakeKernel()
    monkeypatch.setattr(qsa_metadata, "_build_qsa_token_metadata_kernel", token)

    # The second request exists only in the padded device layout.
    common = SimpleNamespace(
        num_actual_tokens=num_tokens,
        query_start_loc_cpu=torch.tensor([0, 5], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 5, num_tokens], dtype=torch.int32),
        seq_lens=torch.tensor([16, 0], dtype=torch.int32),
        slot_mapping=torch.full((num_tokens,), -1),
        block_table_tensor=torch.tensor([[1], [0]], dtype=torch.int32),
        _token_to_req_indices_cache=None,
    )
    buffers = [torch.empty(num_tokens, dtype=t) for t in (torch.int32, torch.int64, torch.int32, torch.int64)]
    outputs = qsa_metadata.build_qsa_metadata_ascend(common, *buffers, storage_block_size=128, compress_ratio=4)
    assert all(t.shape == (num_tokens,) for t in outputs)
    token.assert_called_once()
    assert token.call_args.kwargs["num_mapped_tokens"] == 5
    assert token.call_args.kwargs["num_tokens"] == num_tokens
    assert token.call_args.kwargs["TOKEN_BLOCK_SIZE"] == expected_tile
    assert token.call_args.kwargs["num_reqs"] == 2


@pytest.mark.parametrize("is_dummy,has_triton", [(False, False), (True, True)])
def test_ple_fallback_keeps_flat_history_gather(monkeypatch, is_dummy, has_triton):
    class NPUContext(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    monkeypatch.setattr(qsa_metadata, "HAS_TRITON", has_triton)
    state = object.__new__(AscendQwen4ExpModelState)
    state.ngram_context = torch.empty((3, 2), dtype=torch.int32).as_subclass(NPUContext)
    state.ngram_context_offsets = torch.tensor([-2, -1])
    state.ngram_eos_token_id = 99
    batch = SimpleNamespace(
        is_dummy=is_dummy, pcp=object() if is_dummy else None, num_reqs=2, idx_mapping=torch.tensor([2, 0])
    )
    tokens = torch.arange(36, dtype=torch.int32).view(3, 12)
    # Model a pinned history table that supports flat views but not 2D advanced indexing.
    history = SimpleNamespace(shape=tokens.shape, view=tokens.view)
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=history),
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([1, 0, 4])),
    )
    context = state._prepare_ngram_context(batch, req_states)
    assert context.tolist() == [[26, 27], [99, 0], [99, 99]]


@pytest.mark.parametrize("use_pcp_segments", [False, True])
@pytest.mark.parametrize("num_reqs", [0, 1, 13])
def test_ple_ngram_context_1d_gather_matches_2d_indexing(use_pcp_segments: bool, num_reqs: int):
    max_reqs = 20
    context_len = 2
    eos_id = 248044
    torch.manual_seed(77 + num_reqs + int(use_pcp_segments))
    all_token_ids = torch.randint(10, 50000, (32, 256), dtype=torch.int32)
    idx_mapping = torch.randperm(32, dtype=torch.int64)[:max_reqs]
    num_computed = torch.randint(0, 100, (32,), dtype=torch.int32)
    if num_reqs >= 2:
        # Force boundary cases start == 0 and start == 1 (< context_len).
        num_computed[idx_mapping[0]] = 0
        num_computed[idx_mapping[1]] = 1

    q_lens = torch.randint(1, 5, (max_reqs,), dtype=torch.int32)
    q_start = torch.zeros((max_reqs + 1,), dtype=torch.int32)
    q_start[1:] = torch.cumsum(q_lens, dim=0)
    seq_lens = q_lens + torch.tensor([0, 1] + [20] * (max_reqs - 2), dtype=torch.int32)[:max_reqs]

    state = object.__new__(AscendQwen4ExpModelState)
    state.ngram_context = torch.empty((max_reqs, context_len), dtype=torch.int32)
    state.ngram_context_offsets = torch.arange(-context_len, 0, dtype=torch.int64)
    state.ngram_eos_token_id = eos_id
    batch = SimpleNamespace(
        pcp=object() if use_pcp_segments else None,
        num_reqs=num_reqs,
        num_reqs_after_padding=max_reqs,
        idx_mapping=idx_mapping,
        seq_lens=seq_lens,
        query_start_loc=q_start,
    )
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=all_token_ids),
        num_computed_tokens=SimpleNamespace(gpu=num_computed),
    )
    got_ctx = state._prepare_ngram_context(batch, req_states)

    ref_ctx = torch.full((max_reqs, context_len), eos_id, dtype=torch.int32)
    if num_reqs > 0:
        offsets = torch.arange(-context_len, 0, dtype=torch.int64)
        reqs = idx_mapping[:num_reqs].long()
        starts = (
            (seq_lens[:num_reqs] - q_start[: num_reqs + 1].diff()).long()
            if use_pcp_segments
            else num_computed[reqs].long()
        )
        tok_idx = starts.unsqueeze(1) + offsets
        valid = tok_idx >= 0
        hist = all_token_ids[reqs.unsqueeze(1), tok_idx.clamp_min(0)]
        ref_ctx[:num_reqs] = torch.where(valid, hist, eos_id)

    assert torch.equal(got_ctx, ref_ctx)


@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_gbsa_scratch_reuse(num_kv_heads: int):
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([], max_num_tokens=300)
    max_groups = 512
    previous = None
    # Shrink, exceed the initial 256-row allocation, then shrink again.
    for rows in (80, 5, 300, 40):
        scratch = adapter._get_gbsa_scratch(torch.device("cpu"), num_kv_heads, rows, max_groups)
        vis, cnt, indices, cu_q = scratch
        assert vis.shape == (rows,) and cnt.shape == (num_kv_heads, rows)
        if previous is not None and rows < previous[0].numel():
            assert all(old.data_ptr() == new.data_ptr() for old, new in zip(previous, scratch))
        previous = scratch
        assert cnt.is_contiguous() and indices.is_contiguous()
        assert indices.shape == (num_kv_heads, rows, max_groups)
        assert indices.count_nonzero() == 0
        torch.testing.assert_close(cu_q, torch.arange(rows + 1))


@pytest.mark.parametrize("request_layout", [False, True])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_gbsa_c8_visibility_and_counts(monkeypatch, request_layout, num_kv_heads):
    adapter = input_adapter.Qwen4ExpPreparedInputAdapter([], max_num_tokens=5)
    layer = SimpleNamespace(
        num_heads=4,
        head_dim=256,
        kv_cache=(torch.empty(1, 128, num_kv_heads, 256, device="meta"),),
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4),
    )
    raw = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 1, 2, -1], dtype=torch.int32),
        logical_positions=torch.tensor([-1, 0, 5, 12, 2052]),
        seq_lens=torch.tensor([1, 0, 9, 2053], dtype=torch.int32),
    )
    main = SimpleNamespace(
        num_actual_tokens=5,
        max_query_len=2,
        block_table=torch.zeros((4, 17), dtype=torch.int32),
        qsa_request_cu_q=torch.tensor([0, 2, 3, 4, 5]) if request_layout else None,
    )
    # Inspect the prepared inputs at the CANN boundary.
    metadata = Mock(return_value=torch.zeros(1, dtype=torch.int32))
    monkeypatch.setattr(input_adapter, "generic_block_sparse_attention_metadata", metadata)
    adapter._prepare_gbsa(
        layer, main, raw, full_graph=False, kv_format=QSAKVCacheFormat.INT8_C8, prepared_this_step={}
    )

    assert metadata.call_args.args[1].tolist() == [[0, 0, 0, 2, 512]] * num_kv_heads
    lengths = metadata.call_args.kwargs["seqused_kv"]
    assert lengths.tolist() == (raw.seq_lens.tolist() if request_layout else [0, 1, 0, 9, 2053])
    expected_mask = torch.tensor([False, True, False, True, True]).view(-1, 1, 1)
    torch.testing.assert_close(main.qsa_c8_has_visible, expected_mask)
