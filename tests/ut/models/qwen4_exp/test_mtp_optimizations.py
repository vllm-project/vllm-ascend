# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for Qwen4Exp MTP and decode metadata optimizations."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Item 4: Bridge Main48->MTP1 Full-Buffer [8192, 10240] slice_scatter Elimination
# ---------------------------------------------------------------------------


def test_item4_mtp_hidden_buffer_custom_op_eliminates_slice_scatter_in_dynamo():
    from vllm_ascend.models.qwen4_exp.model import _unpack_or_record_mtp_hidden_op, register_mtp_buffer_holder

    lib = torch.library.Library("vllm", "FRAGMENT")
    if not torch._C._dispatch_has_kernel_for_dispatch_key("vllm::qwen4_exp_unpack_or_record_mtp_hidden", "CPU"):
        lib.impl("qwen4_exp_unpack_or_record_mtp_hidden", _unpack_or_record_mtp_hidden_op, "CPU")

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._mtp_hidden_buffer = torch.zeros((8192, 10240), dtype=torch.bfloat16)
            self._mtp_buffer_id = register_mtp_buffer_holder(self)

        def forward(self, packed: torch.Tensor) -> torch.Tensor:
            return torch.ops.vllm.qwen4_exp_unpack_or_record_mtp_hidden(packed, None, 2560, self._mtp_buffer_id)

    model = _ToyModel()
    orig_ptr = model._mtp_hidden_buffer.data_ptr()
    captured_graphs: list[torch.fx.GraphModule] = []

    def _inspecting_backend(gm: torch.fx.GraphModule, example_inputs):
        captured_graphs.append(gm)
        return gm.forward

    compiled = torch.compile(model, backend=_inspecting_backend, fullgraph=True, dynamic=True)
    for rows in (80, 40, 4, 1):
        packed = torch.randn((rows, 12800), dtype=torch.bfloat16)
        sample_out = compiled(packed)
        assert sample_out.shape == (rows, 2560) and sample_out.is_contiguous()
        assert sample_out.untyped_storage().data_ptr() != packed.untyped_storage().data_ptr()
        assert torch.equal(sample_out, packed[:, :2560])
        assert model._mtp_hidden_buffer.data_ptr() == orig_ptr
        assert torch.equal(model._mtp_hidden_buffer[:rows], packed[:, 2560:])

    assert captured_graphs, "Expected TorchDynamo to capture fullgraph"
    for gm in captured_graphs:
        op_targets = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
        assert not any("slice_scatter" in t for t in op_targets), f"Unexpected slice_scatter in {op_targets}"
        placeholder_shapes = [
            tuple(n.meta["val"].shape)
            for n in gm.graph.nodes
            if n.op == "placeholder" and "val" in n.meta and hasattr(n.meta["val"], "shape")
        ]
        assert (8192, 10240) not in placeholder_shapes, "8192x10240 buffer must not be lifted as graph input"


# ---------------------------------------------------------------------------
# Item 5: MTP Local ArgMax Reduction + Untied lm_head FRACTAL_NZ
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("org_vocab_size", [248320, 1010])
def test_item5a_local_argmax_reduction_matches_full_vocab_with_ties(monkeypatch, tp_size: int, org_vocab_size: int):
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding, pad_vocab_size

    padded_vocab = pad_vocab_size(org_vocab_size, 64 * tp_size)
    shard_vocab = padded_vocab // tp_size
    rows = 20
    torch.manual_seed(100 + tp_size + org_vocab_size)
    full_padded_logits = torch.randn((rows, padded_vocab), dtype=torch.bfloat16)
    # Inject exact cross-shard ties on rows 0 and 1 to verify lowest-token-id tie-breaking.
    if tp_size >= 2:
        tie_val = torch.tensor(9.5, dtype=torch.bfloat16)
        full_padded_logits[0, 5] = tie_val
        full_padded_logits[0, shard_vocab + 3] = tie_val
        # Inject an out-of-vocab high value in padding region to verify _mask_outside_vocab.
        if padded_vocab > org_vocab_size:
            full_padded_logits[1, org_vocab_size] = torch.tensor(50.0, dtype=torch.bfloat16)

    ref_tokens = torch.argmax(full_padded_logits[:, :org_vocab_size], dim=-1).to(torch.int64)

    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from vllm_ascend.models.qwen4_exp import mtp

    processor = object.__new__(LogitsProcessor)
    nn.Module.__init__(processor)
    processor.org_vocab_size = org_vocab_size
    processor.scale = 1
    processor.soft_cap = None
    processor._apply_head = lambda _, hidden, bias: hidden.clone()

    # Simulate the other ranks' collective payloads from independently masked reference logits.
    from vllm_ascend.ops.triton.qwen4_exp.mtp_sampling import pack_local_argmax_pair, reduce_tp_argmax_pairs

    # NPU test hosts register the custom ops for PrivateUse1 only. Exercise
    # their real CPU implementations with the same dispatch as the bridge test.
    lib = torch.library.Library("vllm", "FRAGMENT")
    for op, impl in (
        ("ascend_pack_local_argmax_pair", pack_local_argmax_pair),
        ("ascend_reduce_tp_argmax_pairs", reduce_tp_argmax_pairs),
    ):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(f"vllm::{op}", "CPU"):
            lib.impl(op, impl, "CPU")

    valid_logits = full_padded_logits.clone()
    valid_logits[:, org_vocab_size:] = -torch.inf
    pairs = []
    for rank, shard in enumerate(valid_logits.split(shard_vocab, dim=-1)):
        indices = torch.argmax(shard, dim=-1).to(torch.int64)
        pairs.append(pack_local_argmax_pair(shard, indices, rank * shard_vocab))

    for rank, shard in enumerate(full_padded_logits.split(shard_vocab, dim=-1)):

        def all_gather(pair, dim, rank=rank):
            assert dim == 0
            assert pair.dtype == torch.int32
            assert torch.equal(pair, pairs[rank])
            return torch.cat(pairs, dim=dim)

        monkeypatch.setattr(mtp, "get_tp_group", lambda: SimpleNamespace(all_gather=all_gather))
        head = SimpleNamespace(
            parallel_mode=mtp.VocabParallelMode.STANDARD,
            tp_size=tp_size,
            shard_indices=VocabParallelEmbedding._get_indices(
                padded_vocab, padded_vocab, org_vocab_size, org_vocab_size, rank, tp_size
            ),
        )
        model = SimpleNamespace(lm_head=head, logits_processor=processor)
        assert torch.equal(mtp.AscendQwen4ExpMTP.get_top_tokens(model, shard), ref_tokens)


def test_lm_head_nz_skips_tied_and_disabled(monkeypatch):
    from vllm_ascend.models.qwen4_exp import model

    monkeypatch.setattr(model, "use_qwen4exp_lmhead_nz", lambda: True)
    assert not model.prepare_qwen4_exp_lm_head_nz(SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=True)))
    monkeypatch.setattr(model, "use_qwen4exp_lmhead_nz", lambda: False)
    assert not model.prepare_qwen4_exp_lm_head_nz(None)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_mtp_argmax_pairs_match_ascend_nonfinite_and_signed_zero_order(tp_size):
    from vllm_ascend.ops.triton.qwen4_exp.mtp_sampling import (
        pack_local_argmax_pair,
        reduce_tp_argmax_pairs,
    )

    # These are already-selected local maxima, one per shard. The expected
    # ordering is the full-vocabulary Ascend ArgMax ordering for BF16 logits.
    first = torch.tensor([float("nan"), 1.0, float("nan"), -0.0, 0.0, -0.0, 3.0])
    second = torch.tensor([float("inf"), float("nan"), float("nan"), 0.0, -0.0, -0.0, 3.0])
    shards = [first, second, *[torch.full_like(first, -float("inf")) for _ in range(tp_size - 2)]]
    local_indices = torch.zeros(first.shape[0], dtype=torch.int64)
    pairs = torch.cat(
        [pack_local_argmax_pair(scores[:, None].bfloat16(), local_indices, rank) for rank, scores in enumerate(shards)]
    )

    expected = torch.tensor([0, 1, 0, 1, 0, 0, 0])
    assert torch.equal(reduce_tp_argmax_pairs(pairs, tp_size), expected)


# ---------------------------------------------------------------------------
# Item 6a & 6b: Step/MTP Metadata Triton Kernels + MTP Single-AllGather Entry
# ---------------------------------------------------------------------------


def _simulate_ascend_qsa_metadata_algorithm(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    common_slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    num_tokens: int,
    num_mapped_tokens: int,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int,
    max_num_work: int | None,
):
    """Exact vector mirror of _build_qsa_token_metadata_kernel + k_work kernels."""
    num_reqs = query_start_loc.shape[0] - 1
    token_to_req = torch.zeros((num_tokens,), dtype=torch.int32)
    logical_positions = torch.empty((num_tokens,), dtype=torch.int64)
    visible_blocks = torch.empty((num_tokens,), dtype=torch.int32)
    slot_mapping = torch.empty((num_tokens,), dtype=torch.int64)

    if num_tokens > 0:
        token_idx = torch.arange(num_tokens, dtype=torch.int32)
        mapped = (token_idx < num_mapped_tokens) & (num_mapped_tokens > 0)
        search_idx = torch.minimum(token_idx, torch.tensor(max(num_mapped_tokens - 1, 0), dtype=torch.int32))
        request_idx = torch.zeros_like(token_idx)
        num_search_steps = max(1, int(math.ceil(math.log2(max(num_reqs, 2)))))
        for step in range(num_search_steps):
            cand = request_idx + (1 << (num_search_steps - step - 1))
            valid_c = cand < num_reqs
            safe_c = cand.clamp(0, num_reqs)
            cand_start = torch.where(valid_c, query_start_loc[safe_c.long()], num_mapped_tokens + 1)
            request_idx = torch.where(valid_c & (cand_start <= search_idx), cand, request_idx)

        safe_req = torch.where(mapped, request_idx, 0).long()
        q_start = torch.where(mapped, query_start_loc[safe_req].long(), 0)
        q_end = torch.where(mapped, query_start_loc[safe_req + 1].long(), 0)
        s_len = torch.where(mapped, seq_lens[safe_req].long(), 0)
        lpos = torch.where(mapped, s_len - (q_end - q_start) + token_idx.long() - q_start, -1)
        token_to_req.copy_(torch.where(mapped, request_idx, 0))
        logical_positions.copy_(lpos)
        vis_blk = torch.minimum(
            lpos.add(1).clamp_min(0) // compress_ratio,
            s_len.clamp_min(0) // compress_ratio,
        ).to(torch.int32)
        visible_blocks.copy_(vis_blk)

        num_cols = block_table.shape[1]
        if circular_buffer_size > 0:
            valid = mapped & (lpos >= 0) & (token_idx.long() + circular_buffer_size >= q_end) & (num_cols > 0)
            pblk = (
                torch.where(valid, block_table[safe_req, 0].long(), -1) if num_cols > 0 else torch.full_like(lpos, -1)
            )
            valid = valid & (pblk > 0)
            slots = pblk * circular_buffer_size + (lpos.clamp_min(0) % circular_buffer_size)
            slot_mapping.copy_(torch.where(valid, slots, -1))
        elif compress_ratio == 1:
            slot_mapping = common_slot_mapping[:num_tokens]
        else:
            cpos = lpos.clamp_min(0) // compress_ratio
            lblk = cpos // storage_block_size
            valid = mapped & (lpos >= 0) & (((lpos.clamp_min(0) + 1) % compress_ratio) == 0) & (lblk < num_cols)
            safe_lblk = lblk.clamp(0, max(num_cols - 1, 0))
            pblk = (
                torch.where(valid, block_table[safe_req, safe_lblk].long(), -1)
                if num_cols > 0
                else torch.full_like(lpos, -1)
            )
            valid = valid & (pblk >= 0) & (common_slot_mapping[:num_tokens] >= 0)
            slots = pblk * storage_block_size + (cpos % storage_block_size)
            slot_mapping.copy_(torch.where(valid, slots, -1))

    k_work = None
    if max_num_work is not None:
        k_work = torch.full((max_num_work, 2), -1, dtype=torch.int32)
        if max_num_work > 0:
            q_lens = (query_start_loc[1:] - query_start_loc[:-1]).to(torch.int32)
            s_lens = seq_lens[:num_reqs].to(torch.int32)
            chunk_starts = (s_lens - q_lens).clamp_min(0)
            num_groups = (s_lens.clamp_min(0) // compress_ratio) - (chunk_starts // compress_ratio)
            work_counts = torch.where(q_lens > 0, num_groups.clamp_min(1), 0)
            k_start_loc = torch.zeros((num_reqs + 1,), dtype=torch.int32)
            k_start_loc[1:] = torch.cumsum(work_counts, dim=0)
            total_work = int(k_start_loc[num_reqs].item())
            work = torch.arange(max_num_work, dtype=torch.int32)
            active = work < total_work
            req = torch.zeros_like(work)
            work_steps = max(1, int(math.ceil(math.log2(max(num_reqs, 2)))))
            for s_idx in range(work_steps):
                step = 1 << (work_steps - s_idx - 1)
                cand = req + step
                valid_c = cand < num_reqs
                safe_c = cand.clamp(0, num_reqs)
                cand_start = torch.where(valid_c, k_start_loc[safe_c.long()], total_work + 1)
                req = torch.where(active & valid_c & (cand_start <= work), cand, req)
            owner_start = torch.where(active, k_start_loc[req.long()], 0)
            k_work[:, 0] = torch.where(active, req, -1)
            k_work[:, 1] = torch.where(active, work - owner_start, -1)

    return token_to_req, logical_positions, visible_blocks, slot_mapping, k_work


@pytest.mark.parametrize("seed", list(range(12)))
@pytest.mark.parametrize("circular_buffer_size", [0, 8])
def test_item6a_qsa_metadata_binary_search_parity_with_upstream_torch(seed: int, circular_buffer_size: int):
    from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch
    from vllm.v1.attention.backend import CommonAttentionMetadata

    g = torch.Generator().manual_seed(1000 + seed * 17 + circular_buffer_size)
    num_reqs = int(torch.randint(1, 25, (1,), generator=g).item())
    q_lens = torch.randint(0, 9, (num_reqs,), generator=g, dtype=torch.int32)
    if int(q_lens.sum().item()) == 0:
        q_lens[0] = 4
    q_start = torch.zeros((num_reqs + 1,), dtype=torch.int32)
    q_start[1:] = torch.cumsum(q_lens, dim=0)
    num_mapped = int(q_start[-1].item())
    pad_tokens = int(torch.randint(0, 9, (1,), generator=g).item()) if seed % 2 == 0 else 0
    num_tokens = num_mapped + pad_tokens

    extra_hist = torch.randint(0, 600, (num_reqs,), generator=g, dtype=torch.int32)
    seq_lens = torch.where(q_lens > 0, q_lens + extra_hist, torch.zeros_like(q_lens))
    num_cols = 8
    block_table = torch.randint(0, 64, (num_reqs, num_cols), generator=g, dtype=torch.int32)
    # Include null block (0) and negative block (-1) edge cases.
    block_table[0, 0] = 0 if seed % 3 == 0 else block_table[0, 0]
    common_slots = torch.randint(-2, 512, (max(num_tokens, 1),), generator=g, dtype=torch.int64)

    common = CommonAttentionMetadata(
        query_start_loc=q_start,
        query_start_loc_cpu=q_start.clone(),
        seq_lens=seq_lens,
        num_reqs=num_reqs,
        num_actual_tokens=num_tokens,
        max_query_len=int(q_lens.max().item()),
        max_seq_len=int(seq_lens.max().item()),
        block_table_tensor=block_table,
        slot_mapping=common_slots[:num_tokens],
        causal=True,
    )
    # Pre-populate CPU token_to_req cache so _build_qsa_metadata_torch does not launch Triton on CPU.
    t2r_ref = torch.zeros((max(num_tokens, 1),), dtype=torch.int32)
    for r in range(num_reqs):
        s, e = int(q_start[r].item()), int(q_start[r + 1].item())
        t2r_ref[s:e] = r
    common._token_to_req_indices_cache = t2r_ref[:num_tokens]

    compress_ratio = 1 if circular_buffer_size > 0 else 4
    storage_block_size = 128
    build_k_work = circular_buffer_size == 0 and compress_ratio != 1
    max_work = (num_tokens + (compress_ratio - 1) * num_reqs) // compress_ratio if build_k_work else None

    cap = max(num_tokens + 16, 32)
    ref_k_work = torch.empty((max_work, 2), dtype=torch.int32) if max_work is not None else None
    ref_t2r, ref_lpos, ref_vblk, ref_slots = _build_qsa_metadata_torch(
        common,
        torch.empty((cap,), dtype=torch.int32),
        torch.empty((cap,), dtype=torch.int64),
        torch.empty((cap,), dtype=torch.int32),
        torch.empty((cap,), dtype=torch.int64),
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        k_work_metadata_buffer=ref_k_work,
        request_capacity=32,
    )

    got_t2r, got_lpos, got_vblk, got_slots, got_k_work = _simulate_ascend_qsa_metadata_algorithm(
        q_start,
        seq_lens,
        common_slots[:num_tokens],
        block_table,
        num_tokens=num_tokens,
        num_mapped_tokens=num_mapped,
        storage_block_size=storage_block_size,
        compress_ratio=compress_ratio,
        circular_buffer_size=circular_buffer_size,
        max_num_work=max_work,
    )

    assert torch.equal(got_t2r, ref_t2r)
    assert torch.equal(got_lpos, ref_lpos)
    assert torch.equal(got_vblk, ref_vblk)
    assert torch.equal(got_slots, ref_slots)
    if ref_k_work is not None:
        assert got_k_work is not None
        assert torch.equal(got_k_work, ref_k_work)


@pytest.mark.parametrize("use_pcp_segments", [False, True])
@pytest.mark.parametrize("num_reqs", [0, 1, 13])
def test_item6a_ple_ngram_context_1d_gather_matches_2d_indexing(use_pcp_segments: bool, num_reqs: int):
    from vllm_ascend.ops.triton.qwen4_exp import qsa_metadata as qsa_meta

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

    got_ctx = torch.empty((max_reqs, context_len), dtype=torch.int32)
    if use_pcp_segments:
        qsa_meta.prepare_ple_ngram_context_ascend(
            got_ctx,
            idx_mapping,
            all_token_ids,
            num_reqs=num_reqs,
            eos_token_id=eos_id,
            seq_lens=seq_lens,
            query_start_loc=q_start,
        )
    else:
        qsa_meta.prepare_ple_ngram_context_ascend(
            got_ctx,
            idx_mapping,
            all_token_ids,
            num_reqs=num_reqs,
            eos_token_id=eos_id,
            num_computed_tokens=num_computed,
        )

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
@pytest.mark.parametrize("rows", [80, 40, 5])
def test_item6a_gbsa_scratch_and_counts_parity(num_kv_heads: int, rows: int):
    from vllm_ascend.ops.triton.qwen4_exp import qsa_metadata as qsa_meta

    torch.manual_seed(300 + num_kv_heads * 10 + rows)
    requests = 20
    max_groups = 512
    compress_ratio = 4
    seq_lens = torch.randint(0, 4096, (requests,), dtype=torch.int32)
    token_to_req = torch.randint(-1, requests, (rows,), dtype=torch.int32)
    logical_positions = torch.randint(-1, 4096, (rows,), dtype=torch.int64)

    vis = torch.empty((rows,), dtype=torch.int32)
    cnt = torch.empty((num_kv_heads * rows,), dtype=torch.int32).view(num_kv_heads, rows)
    qsa_meta.prepare_gbsa_visible_and_counts(
        logical_positions,
        seq_lens,
        token_to_req,
        vis,
        cnt,
        rows=rows,
        max_groups=max_groups,
        compress_ratio=compress_ratio,
        num_kv_heads=num_kv_heads,
    )

    ref_vis = torch.minimum(logical_positions.add(1).clamp_min(0), seq_lens[token_to_req.long()]).to(torch.int32)
    ref_cnt = (
        ref_vis.floor_divide(compress_ratio).clamp_max(max_groups).unsqueeze(0).expand(num_kv_heads, -1).contiguous()
    )
    assert cnt.is_contiguous()
    assert torch.equal(vis, ref_vis)
    assert torch.equal(cnt, ref_cnt)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("fused", [False, True])
def test_mtp_entry_projection_collectives(monkeypatch, rank, fused):
    from vllm_ascend.models.qwen4_exp import mtp

    torch.manual_seed(2026)
    rows, hc, width = 12, 4, 64
    emb = torch.randn(rows, width, dtype=torch.bfloat16)
    hidden = torch.randn(rows, hc * width, dtype=torch.bfloat16)
    emb_weights, hid_weights = torch.randn(2, 2, width // 2, width, dtype=torch.bfloat16)

    def norm_emb(x):
        return x * 1.125

    def norm_hid(x):
        return x * 0.875

    emb_shards = [F.linear(norm_emb(emb), w) for w in emb_weights]
    hid_shards = [F.linear(norm_hid(hidden).reshape(-1, width), w) for w in hid_weights]
    sums = [e.unsqueeze(1) + h.reshape(rows, hc, -1) for e, h in zip(emb_shards, hid_shards)]
    expected = (torch.cat(emb_shards, -1).unsqueeze(1) + torch.cat(hid_shards, -1).reshape(rows, hc, width)).flatten(-2)
    collectives = [sums] if fused else [emb_shards, hid_shards]

    def all_gather(local, dim):
        shards = collectives.pop(0)
        assert torch.equal(local, shards[rank])
        return torch.cat(shards, dim=dim)

    class Column:
        tp_size = 2
        gather_output = True
        bias = None
        custom_op = None

        def __init__(self, weight):
            self.quant_method = SimpleNamespace(apply=lambda layer, x, bias=None: F.linear(x, weight))

        def __call__(self, x):
            return all_gather(self.quant_method.apply(self, x), -1)

    predictor = object.__new__(mtp.AscendQwen4ExpMultiTokenPredictor)
    nn.Module.__init__(predictor)
    predictor.hc_count, predictor.hidden_size = hc, width
    predictor.pre_fc_norm_embedding = norm_emb
    predictor.pre_fc_norm_hidden = norm_hid
    predictor.fc_embedding = Column(emb_weights[rank])
    predictor.fc_hidden = Column(hid_weights[rank])
    predictor._fuse_mtp_entry = fused
    monkeypatch.setattr(mtp, "tensor_model_parallel_all_gather", all_gather)
    assert torch.equal(predictor._forward_entry_projections(emb, hidden), expected)
    assert not collectives


@pytest.mark.parametrize(
    "opt_in,tp,pcp,head_tp,method,adaptive,expected",
    [
        (True, 2, 1, False, "greedy", False, True),
        (False, 2, 1, False, "greedy", False, False),
        (True, 1, 1, False, "greedy", False, False),
        (True, 2, 2, False, "greedy", False, False),
        (True, 2, 1, True, "greedy", False, False),
        (True, 2, 1, False, "probabilistic", False, False),
        (True, 2, 1, False, "greedy", True, False),
    ],
)
def test_mtp_auto_argmax_requires_model_capability_and_compatible_sampling(
    monkeypatch, opt_in, tp, pcp, head_tp, method, adaptive, expected
):
    from vllm_ascend.worker.v2.spec_decode.mtp import speculator

    spec = object.__new__(speculator.AscendMTPSpeculator)
    spec.model = SimpleNamespace(prefers_local_argmax_reduction=True, get_top_tokens=Mock()) if opt_in else object()
    spec.use_local_argmax_reduction = False
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp))
    spec.draft_vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=tp))
    spec.speculative_config = SimpleNamespace(draft_sample_method=method)
    spec.enable_adaptive_verification = adaptive
    monkeypatch.setattr(speculator, "lmhead_tp_enable", lambda: head_tp)
    spec._validate_local_argmax_reduction()
    assert spec.use_local_argmax_reduction is expected


def test_qwen4_optimization_config_validates_independent_switches():
    from pydantic import ValidationError

    from vllm_ascend.ascend_config import AscendConfig

    assert AscendConfig(sparse_kv_offload_config=None).qwen4_exp.mtp_local_argmax
    cfg = AscendConfig(sparse_kv_offload_config=None, qwen4_exp={"mtp_local_argmax": False}).qwen4_exp
    assert not cfg.mtp_local_argmax
    assert cfg.fast_mtp_hidden_buffer
    with pytest.raises(ValidationError):
        AscendConfig(sparse_kv_offload_config=None, qwen4_exp={"mtp_local_argmax": "invalid"})
    with pytest.raises(ValidationError):
        AscendConfig(sparse_kv_offload_config=None, qwen4_exp={"unknown_option": True})


@pytest.mark.parametrize("tp_size", [2, 4])
def test_fused_vocab_parallel_embedding_lookup_matches_standard(tp_size: int):
    from vllm_ascend.ops.triton.qwen4_exp.mtp_embedding import vocab_parallel_embedding_lookup

    vocab_size = 256
    shard_size = vocab_size // tp_size
    hidden_size = 64
    torch.manual_seed(42 + tp_size)
    full_weight = torch.randn((vocab_size, hidden_size), dtype=torch.bfloat16)
    input_ids = torch.tensor([0, 1, shard_size - 1, shard_size, vocab_size - 1, 7, 130], dtype=torch.int32)
    ref = F.embedding(input_ids.long(), full_weight)

    reduced = torch.zeros_like(ref)
    for rank in range(tp_size):
        start = rank * shard_size
        end = start + shard_size
        shard_w = full_weight[start:end].contiguous()
        partial = vocab_parallel_embedding_lookup(input_ids, shard_w, start, end)
        reduced = reduced + partial
    assert torch.equal(reduced, ref)

    empty_out = vocab_parallel_embedding_lookup(
        torch.empty((0,), dtype=torch.int32), full_weight[:shard_size], 0, shard_size
    )
    assert empty_out.shape == (0, hidden_size)


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("rows", [1, 5, 8])
def test_mtp_entry_all_to_all_matches_all_gather_plus_sp_shard(monkeypatch, tp_size: int, rows: int):
    from vllm_ascend.models.qwen4_exp import mtp

    lib = torch.library.Library("vllm", "FRAGMENT")
    op = "ascend_qwen4_exp_mtp_entry_all_to_all"
    if not torch._C._dispatch_has_kernel_for_dispatch_key(f"vllm::{op}", "CPU"):
        lib.impl(op, mtp._mtp_entry_all_to_all_impl, "CPU")

    hc, width = 4, 32
    local_w = width // tp_size
    torch.manual_seed(99 + tp_size)
    emb = torch.randn((rows, width), dtype=torch.bfloat16)
    hidden = torch.randn((rows, hc * width), dtype=torch.bfloat16)
    emb_weights = [torch.randn((local_w, width), dtype=torch.bfloat16) for _ in range(tp_size)]
    hid_weights = [torch.randn((local_w, width), dtype=torch.bfloat16) for _ in range(tp_size)]

    def norm_emb(x):
        return x * 1.25

    def norm_hid(x):
        return x * 0.875

    emb_shards = [F.linear(norm_emb(emb), w) for w in emb_weights]
    hid_shards = [F.linear(norm_hid(hidden).reshape(-1, width), w) for w in hid_weights]
    local_sums = [e.unsqueeze(1) + h.reshape(rows, hc, -1) for e, h in zip(emb_shards, hid_shards)]
    full_expected = torch.cat(local_sums, dim=-1).flatten(-2)
    pad = (-rows) % tp_size
    full_expected = F.pad(full_expected, (0, 0, 0, pad))
    chunks = [F.pad(shard, (0, 0, 0, 0, 0, pad)).reshape(tp_size, -1, hc, local_w) for shard in local_sums]
    chunk = (rows + pad) // tp_size

    class Column:
        gather_output = True
        bias = None
        custom_op = None

        def __init__(self, weight):
            self.tp_size = tp_size
            self.quant_method = SimpleNamespace(apply=lambda layer, x, bias=None: F.linear(x, weight))

    for rank in range(tp_size):

        def fake_a2a(recv_buf, send_buf, rank=rank):
            assert torch.equal(send_buf, chunks[rank])
            for src, shard in enumerate(chunks):
                recv_buf[src].copy_(shard[rank])

        monkeypatch.setattr(mtp, "_mtp_entry_all_to_all_comm", fake_a2a)
        monkeypatch.setattr(mtp, "get_tp_group", lambda: SimpleNamespace(device_group=object()))

        predictor = object.__new__(mtp.AscendQwen4ExpMultiTokenPredictor)
        nn.Module.__init__(predictor)
        predictor.hc_count, predictor.hidden_size = hc, width
        predictor.pre_fc_norm_embedding = norm_emb
        predictor.pre_fc_norm_hidden = norm_hid
        predictor.fc_embedding = Column(emb_weights[rank])
        predictor.fc_hidden = Column(hid_weights[rank])
        predictor._fuse_mtp_entry = True

        assert predictor._can_fuse_entry_all_to_all()
        actual = predictor._forward_entry_projections(emb, hidden, shard_for_hc_sp=True)
        expected_shard = full_expected[rank * chunk : (rank + 1) * chunk]
        assert torch.equal(actual, expected_shard)


def test_mtp_load_hook_preserves_entry_weights(monkeypatch):
    from vllm_ascend.models.qwen4_exp import hc_fused, mtp

    wrapper = mtp.AscendQwen4ExpMTP.__new__(mtp.AscendQwen4ExpMTP)
    nn.Module.__init__(wrapper)
    fc_embedding = nn.Linear(32, 32, bias=False, dtype=torch.float16)
    fc_hidden = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    wrapper.model = SimpleNamespace(fc_embedding=fc_embedding, fc_hidden=fc_hidden)
    entry_weights = (fc_embedding.weight, fc_hidden.weight)
    hooks = Mock()
    monkeypatch.setattr(mtp.upstream_mtp.Qwen4ExpMTP, "process_weights_after_loading", hooks.parent, raising=False)
    monkeypatch.setattr(hc_fused, "prepare_model_textgr_weights", hooks.hc)
    monkeypatch.setattr(mtp, "prepare_qwen4_exp_lm_head_nz", hooks.lm_head)

    wrapper.process_weights_after_loading()

    assert fc_embedding.weight is entry_weights[0]
    assert fc_hidden.weight is entry_weights[1]
    for hook in (hooks.parent, hooks.hc, hooks.lm_head):
        hook.assert_called_once()
