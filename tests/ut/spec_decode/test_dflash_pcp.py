# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regressions for replicated DFlash drafts under target PCP."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from vllm.config.vllm import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

import vllm_ascend.models.qwen3_dflash2 as model_module
import vllm_ascend.ops.vocab_parallel_embedding as vocab_module
import vllm_ascend.worker.v2.pcp_manager as pcp_module
import vllm_ascend.worker.v2.spec_decode.dflash.speculator as spec_module
from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, VocabParallelMode


@pytest.mark.parametrize("pcp_enabled", [False, True])
@pytest.mark.parametrize("is_profile", [False, True])
def test_global_draft_batch_negotiates_its_own_capacity(monkeypatch, pcp_enabled, is_profile):
    spec = object.__new__(spec_module.AscendDFlashSpeculator)
    spec.pcp_manager = object.__new__(pcp_module.AscendPCPManager) if pcp_enabled else None
    spec.draft_logits = None
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.pcp_manager.get_pcp_group", lambda: SimpleNamespace(broadcast=lambda tensor, src: tensor)
    )
    num_reqs = 32 if pcp_enabled else 4
    batch = SimpleNamespace(num_reqs=num_reqs, idx_mapping=torch.arange(num_reqs))
    kwargs = {"max_query_len": None}
    sync = DPSyncState(
        num_tokens_across_dp=torch.tensor([8, 8]), uniform_token_count=2, eager=False, num_reqs=4, **kwargs
    )
    monkeypatch.setattr(spec_module, "build_attn_metadata_wrapper", nullcontext)
    received = []

    def parent(self, *args, **kwargs):
        draft_sync = args[11]
        received.append(draft_sync)
        if draft_sync is not None:
            DraftModelSpeculator._build_uniform_batch_dp_sync(self, draft_sync, batch.num_reqs, 2)
        return torch.zeros(batch.num_reqs, 1, dtype=torch.int64)

    monkeypatch.setattr(DFlashSpeculator, "propose", parent)
    result = spec.propose(batch, *[None] * 10, dp_sync_state=sync, is_profile=is_profile)
    assert result.shape == (batch.num_reqs, 1)
    assert received == [None if pcp_enabled else sync]


@pytest.mark.parametrize("pcp_size,tp_size", [(1, 1), (1, 2), (2, 1), (2, 2), (8, 1)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("vocab_range", ["small", "fp32_boundary", "above_fp32_boundary"])
def test_candidate_topk_covers_all_resident_vocab_shards(monkeypatch, pcp_size, tp_size, dtype, vocab_range):
    top_k, shard_size = 2, 4
    world_size = pcp_size * tp_size
    id_offset = {
        "small": 0,
        "fp32_boundary": (1 << 24) - world_size * shard_size,
        "above_fp32_boundary": (1 << 24) + 1,
    }[vocab_range]
    # Keep both the final padding row and one target-only row past the draft
    # selector vocabulary masked, even when both have the largest logits.
    selector_vocab = id_offset + world_size * shard_size - 2
    logits = torch.arange(2 * world_size * shard_size, dtype=dtype).reshape(2, -1)
    logits[0] = logits[0].flip(0)
    logits[:, -2:] = 1000
    local_rank = world_size - 1
    local_logits = logits[:, local_rank * shard_size :].clone()
    head = SimpleNamespace(
        weight=local_logits.T,
        quant_method=UnquantizedEmbeddingMethod(),
        parallel_mode=VocabParallelMode.PCP_X_TP if pcp_size > 1 else VocabParallelMode.STANDARD,
        tp_size=world_size,
        num_embeddings_padded=id_offset + world_size * shard_size,
        shard_indices=SimpleNamespace(
            num_org_vocab_padding=1, org_vocab_start_index=id_offset + local_rank * shard_size
        ),
    )
    cfg = SimpleNamespace(model_config=SimpleNamespace(head_dtype=None))
    with set_current_vllm_config(cfg):
        processor = LogitsProcessor(selector_vocab)
    assert isinstance(processor, AscendLogitsProcessor)
    model = SimpleNamespace(
        lm_head=head,
        candidate_logits_processor=processor,
        lmhead_tp_candidate_capacity=2,
        model=SimpleNamespace(candidate_selector=SimpleNamespace(top_k=top_k)),
    )
    logits[:, -2:] = -float("inf")
    shard_values, shard_ids = [], []
    for rank in range(world_size):
        values, ids = logits[:, rank * shard_size : (rank + 1) * shard_size].topk(top_k, dim=-1)
        shard_values.append(values)
        shard_ids.append(ids + id_offset + rank * shard_size)

    calls = []
    packed = dtype != torch.float64 and vocab_range != "above_fp32_boundary"

    def gather(tensor, dim, *, pcp):
        assert dim == (-2 if packed else -1)
        assert tensor.is_contiguous()
        calls.append((pcp, tensor.dtype))
        if packed:
            assert tensor.dtype == torch.float32
            candidates = [torch.stack((v.float(), i.float()), dim=-1) for v, i in zip(shard_values, shard_ids)]
        else:
            candidates = shard_ids if tensor.dtype == torch.int64 else shard_values
        expected_input = candidates[-1] if pcp else torch.cat(candidates[-pcp_size:], dim=dim)
        torch.testing.assert_close(tensor, expected_input, rtol=0, atol=0)
        if pcp:
            selected = list(candidates[-pcp_size:])
            selected[-1] = tensor
            return torch.cat(selected, dim=dim)
        tp_cols = [torch.cat(candidates[c * pcp_size : (c + 1) * pcp_size], dim=dim) for c in range(tp_size)]
        tp_cols[-1] = tensor
        return torch.cat(tp_cols, dim=dim)

    monkeypatch.setattr(
        vocab_module,
        "get_pcp_group",
        lambda: SimpleNamespace(world_size=pcp_size, all_gather=lambda x, dim: gather(x, dim, pcp=True)),
    )
    monkeypatch.setattr(
        vocab_module,
        "get_tp_group",
        lambda: SimpleNamespace(world_size=tp_size, all_gather=lambda x, dim: gather(x, dim, pcp=False)),
    )
    ids, values = model_module.DFlash2Qwen3ForCausalLM.compute_candidates(model, torch.eye(2, dtype=dtype))
    expected_values, expected_ids = logits.topk(top_k, dim=-1)
    torch.testing.assert_close(ids, expected_ids + id_offset)
    assert bool((ids < selector_vocab).all())
    torch.testing.assert_close(values, expected_values.float())
    assert len(calls) == (1 if packed else 2) * (int(pcp_size > 1) + int(tp_size > 1))


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize(
    "dtype,id_offset",
    [(torch.float16, 0), (torch.bfloat16, 0), (torch.float32, 0), (torch.float64, 0), (torch.float32, (1 << 24) + 1)],
)
def test_candidate_topk_lmhead_tp_preserves_each_dp_request(monkeypatch, rank, dtype, id_offset):
    """All eight vocabulary shards must score the same request, including idle DP ranks."""
    world_size, capacity, hidden_size, shard_size, top_k = 8, 3, 4, 5, 3
    selector_vocab = id_offset + world_size * shard_size - 2
    counts = [0, 1, 3, 2, 1, 0, 2, 3]
    generator = torch.Generator().manual_seed(41)
    hidden = torch.randn(world_size, capacity, hidden_size, generator=generator, dtype=dtype)
    for dp, count in enumerate(counts):
        hidden[dp, count:] = 0
    weight = torch.randn(world_size * shard_size, hidden_size, generator=generator, dtype=dtype)
    all_hidden = hidden.flatten(0, 1)
    full_logits = all_hidden @ weight.T
    full_logits[:, -2:] = -float("inf")
    shard_values, shard_ids = [], []
    for shard in range(world_size):
        valid_end = min((shard + 1) * shard_size, world_size * shard_size - 2)
        vals, ids = full_logits[:, shard * shard_size : valid_end].topk(top_k, dim=-1)
        shard_values.append(vals)
        shard_ids.append(ids + id_offset + shard * shard_size)
    packed = dtype != torch.float64 and id_offset == 0
    group = SimpleNamespace(world_size=world_size, device_group=object())
    calls = []

    def gather(rows, dim):
        assert dim == 0
        torch.testing.assert_close(rows, hidden[rank])
        return all_hidden

    def all_to_all(output, input_, *, group):
        calls.append(input_.dtype)
        if packed:
            candidates = [
                torch.stack((v.float(), i.float()), dim=-1).flatten(1) for v, i in zip(shard_values, shard_ids)
            ]
        else:
            candidates = shard_ids if input_.dtype == torch.int64 else shard_values
        torch.testing.assert_close(input_, candidates[rank].view(world_size, capacity, -1))
        for source in range(world_size):
            output[source].copy_(candidates[source][rank * capacity : (rank + 1) * capacity])

    group.all_gather = gather
    monkeypatch.setattr(vocab_module, "get_lmhead_tp_group", lambda: group)
    monkeypatch.setattr(vocab_module.dist, "all_to_all_single", all_to_all)
    head = SimpleNamespace(
        weight=weight[rank * shard_size : (rank + 1) * shard_size],
        quant_method=UnquantizedEmbeddingMethod(),
        parallel_mode=VocabParallelMode.FINE_GRAINED,
        num_embeddings_padded=id_offset + world_size * shard_size,
        shard_indices=SimpleNamespace(
            num_org_vocab_padding=int(rank == world_size - 1), org_vocab_start_index=id_offset + rank * shard_size
        ),
    )
    cfg = SimpleNamespace(model_config=SimpleNamespace(head_dtype=None))
    with set_current_vllm_config(cfg):
        processor = LogitsProcessor(selector_vocab, scale=1.25, soft_cap=2.0)
    model = SimpleNamespace(
        lm_head=head,
        candidate_logits_processor=processor,
        lmhead_tp_candidate_capacity=capacity,
        model=SimpleNamespace(candidate_selector=SimpleNamespace(top_k=top_k)),
    )
    ids, values = model_module.DFlash2Qwen3ForCausalLM.compute_candidates(model, hidden[rank, : counts[rank]])
    expected_values, expected_ids = full_logits[rank * capacity : rank * capacity + counts[rank]].topk(top_k, dim=-1)
    torch.testing.assert_close(ids, expected_ids + id_offset)
    if ids.numel() > 0:
        assert bool((ids < selector_vocab).all())
    torch.testing.assert_close(values, torch.tanh(expected_values.float() * 1.25 / 2.0) * 2.0)
    assert len(calls) == (1 if packed else 2)


@pytest.mark.parametrize("pcp_enabled", [False, True])
@pytest.mark.parametrize("dummy_run", [False, True])
@pytest.mark.parametrize("logits_kind", ["none", "cache"])
def test_completed_drafts_sync_once_across_runner_versions(monkeypatch, pcp_enabled, dummy_run, logits_kind):
    spec = object.__new__(spec_module.AscendDFlashSpeculator)
    spec.pcp_manager = object.__new__(pcp_module.AscendPCPManager) if pcp_enabled else None
    logits_buffer = torch.arange(24, dtype=torch.float32).reshape(6, 2, 2) if logits_kind != "none" else None
    spec.draft_logits = SimpleNamespace(values=logits_buffer) if logits_kind == "cache" else logits_buffer
    initial_logits = logits_buffer.clone() if logits_buffer is not None else None
    batch = SimpleNamespace(num_reqs=2, idx_mapping=torch.tensor([4, 1]))
    # Match the real drafter: a full-width row slice of the fixed-step buffer.
    token_buffer = torch.tensor([[9, 8], [7, 6], [5, 4]])
    tokens = token_buffer[:2]
    assert tokens.is_contiguous()
    shared_tokens = torch.tensor([[1, 2], [3, 4]])
    calls = []
    drafted = False

    def parent(self, *args, **kwargs):
        nonlocal drafted
        drafted = True
        return tokens

    def broadcast(tensor, src):
        assert drafted and src == 0
        assert tensor.is_contiguous()
        calls.append(tensor)
        tensor.copy_(shared_tokens if len(calls) == 1 else torch.full((2, 2, 2), 0.5))

    sync_method = pcp_module.AscendPCPManager.sync_drafts
    assert "sync_drafts" not in pcp_module.AscendPCPManager.__dict__
    assert sync_method is pcp_module.PCPManager.sync_drafts
    monkeypatch.setitem(sync_method.__globals__, "get_pcp_group", lambda: SimpleNamespace(broadcast=broadcast))
    monkeypatch.setattr(spec_module, "build_attn_metadata_wrapper", nullcontext)
    monkeypatch.setattr(DFlashSpeculator, "propose", parent)
    result = spec.propose(batch, *[None] * 10, dummy_run=dummy_run)
    broadcasts = 1 + int(logits_buffer is not None)
    assert len(calls) == 0
    if pcp_enabled and not dummy_run:
        # ModelRunner ignores the return value and retains this proposal view.
        assert spec.pcp_manager.sync_drafts(result, batch.idx_mapping, spec.draft_logits) is None
    needs_sync = pcp_enabled and not dummy_run
    assert len(calls) == (broadcasts if needs_sync else 0)
    assert result is tokens
    assert result.is_contiguous()
    if needs_sync:
        assert calls[0] is tokens
    torch.testing.assert_close(token_buffer[2], torch.tensor([5, 4]))
    torch.testing.assert_close(result, shared_tokens if needs_sync else torch.tensor([[9, 8], [7, 6]]))
    if logits_buffer is not None:
        if needs_sync:
            initial_logits[batch.idx_mapping] = 0.5
        torch.testing.assert_close(logits_buffer, initial_logits)


@pytest.mark.parametrize("rank", range(4))
def test_candidate_topk_composes_standard_tp(monkeypatch, rank):
    """With standard TP composed into the fine-grained head, the candidate
    union must span all fine-grained x TP columns before the global TopK."""
    fg_world, tp_world, capacity, hidden_size, shard_size, top_k = 4, 2, 3, 4, 5, 3
    counts = [0, 1, 3, 2]
    generator = torch.Generator().manual_seed(42)
    hidden = torch.randn(fg_world, capacity, hidden_size, generator=generator)
    for dp, count in enumerate(counts):
        hidden[dp, count:] = 0
    weight = torch.randn(fg_world * tp_world * shard_size, hidden_size, generator=generator)
    all_hidden = hidden.flatten(0, 1)
    full_logits = all_hidden @ weight.T
    full_logits[:, -1] = -float("inf")
    shard_values, shard_ids = [], []
    for shard in range(fg_world * tp_world):
        vals, ids = full_logits[:, shard * shard_size : (shard + 1) * shard_size].topk(top_k, dim=-1)
        shard_values.append(vals)
        shard_ids.append(ids + shard * shard_size)
    group = SimpleNamespace(world_size=fg_world, device_group=object())

    def gather(rows, dim):
        assert dim == 0
        torch.testing.assert_close(rows, hidden[rank])
        return all_hidden

    def all_to_all(output, input_, *, group):
        candidates = [
            torch.stack((v.float(), i.float()), dim=-1).flatten(1)
            for v, i in zip(shard_values[:fg_world], shard_ids[:fg_world])
        ]
        torch.testing.assert_close(input_, candidates[rank].view(fg_world, capacity, -1))
        for source in range(fg_world):
            output[source].copy_(candidates[source][rank * capacity : (rank + 1) * capacity])

    group.all_gather = gather
    col_values = torch.cat(shard_values[fg_world:], dim=-1)
    col_ids = torch.cat(shard_ids[fg_world:], dim=-1)
    rows = slice(rank * capacity, (rank + 1) * capacity)
    tp_calls: list[int] = []

    def tp_all_gather(t, *, dim):
        tp_calls.append(dim)
        if t.ndim == 3:
            # The packed (score, ID) exchange completes both in one collective.
            col = torch.stack((col_values[rows], col_ids[rows]), dim=-1)
        else:
            col = col_ids[rows] if t.dtype == torch.int64 else col_values[rows]
        return torch.cat((t, col), dim=dim)

    monkeypatch.setattr(vocab_module, "get_lmhead_tp_group", lambda: group)
    monkeypatch.setattr(vocab_module.dist, "all_to_all_single", all_to_all)
    head = SimpleNamespace(
        weight=weight[rank * shard_size : (rank + 1) * shard_size],
        quant_method=UnquantizedEmbeddingMethod(),
        parallel_mode=VocabParallelMode.FINE_GRAINED,
        # The composed layout publishes the group that completes the TP columns.
        output_gather_group=SimpleNamespace(world_size=tp_world, all_gather=tp_all_gather),
        num_embeddings_padded=fg_world * tp_world * shard_size,
        shard_indices=SimpleNamespace(num_org_vocab_padding=0, org_vocab_start_index=rank * shard_size),
    )
    cfg = SimpleNamespace(model_config=SimpleNamespace(head_dtype=None))
    with set_current_vllm_config(cfg):
        processor = LogitsProcessor(fg_world * tp_world * shard_size - 1, scale=1.25, soft_cap=2.0)
    model = SimpleNamespace(
        lm_head=head,
        candidate_logits_processor=processor,
        lmhead_tp_candidate_capacity=capacity,
        model=SimpleNamespace(candidate_selector=SimpleNamespace(top_k=top_k)),
    )
    ids, values = model_module.DFlash2Qwen3ForCausalLM.compute_candidates(model, hidden[rank, : counts[rank]])
    expected_values, expected_ids = full_logits[rank * capacity : rank * capacity + counts[rank]].topk(top_k, dim=-1)
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(values, torch.tanh(expected_values.float() * 1.25 / 2.0) * 2.0)
    # Packed scores and IDs cross the TP group in a single exchange.
    assert tp_calls == [-2]


@pytest.mark.parametrize("target_vocab,draft_vocab", [(12, 32), (24, 24), (32, 16)])
def test_dflash2_init_bounds_candidate_processor_and_validates_top_k(monkeypatch, target_vocab, draft_vocab):
    """DFlash2Qwen3ForCausalLM bounds candidate_logits_processor to min(target, draft) and validates selector_top_k."""
    draft_hf = SimpleNamespace(
        vocab_size=draft_vocab,
        dflash_config={"output_multiplier": 1.25, "final_logit_softcapping": 2.0},
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: target_vocab, head_dtype=None),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=draft_hf),
            num_speculative_tokens=4,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=3),
    )

    def make_fake_parent_init(top_k: int):
        def fake_parent_init(self, *, vllm_config, prefix=""):
            torch.nn.Module.__init__(self)
            self.config = draft_hf
            self.model = SimpleNamespace(candidate_selector=SimpleNamespace(top_k=top_k))
            self.lm_head = SimpleNamespace(quant_method=object())

        return fake_parent_init

    monkeypatch.setattr(model_module.DFlashQwen3ForCausalLM, "__init__", make_fake_parent_init(2))
    with set_current_vllm_config(vllm_config):
        model = model_module.DFlash2Qwen3ForCausalLM(vllm_config=vllm_config)

    expected_vocab = min(target_vocab, draft_vocab)
    assert isinstance(model.candidate_logits_processor, AscendLogitsProcessor)
    assert model.candidate_logits_processor.org_vocab_size == expected_vocab
    assert model.candidate_logits_processor.scale == 1.25
    assert model.candidate_logits_processor.soft_cap == 2.0
    assert model.lmhead_tp_candidate_capacity == 12
    with pytest.raises(ValueError, match="unquantized target LM head"):
        model.compute_candidates(torch.zeros(2, 4))

    for bad_k in (0, expected_vocab + 1):
        monkeypatch.setattr(model_module.DFlashQwen3ForCausalLM, "__init__", make_fake_parent_init(bad_k))
        with set_current_vllm_config(vllm_config), pytest.raises(ValueError, match="selector_top_k"):
            model_module.DFlash2Qwen3ForCausalLM(vllm_config=vllm_config)


def test_dflash2_larger_target_vocab_candidates_and_anchor_clamp(monkeypatch):
    """Target vocab > draft vocab stays within selector codebooks for both candidates and chunked-prefill anchors."""
    target_vocab, draft_vocab, hidden_size, rank, top_k = 22, 15, 8, 4, 2
    draft_hf = SimpleNamespace(
        hidden_size=hidden_size,
        vocab_size=draft_vocab,
        dflash_config={
            "selector_rank": rank,
            "selector_top_k": top_k,
            "output_multiplier": 1.25,
            "final_logit_softcapping": 2.0,
        },
    )

    def fake_model_parent_init(self, *, vllm_config, start_layer_id=0, prefix=""):
        torch.nn.Module.__init__(self)
        self.config = draft_hf

    monkeypatch.setattr(model_module.DFlashQwen3Model, "__init__", fake_model_parent_init)
    monkeypatch.setattr(
        model_module,
        "ReplicatedLinear",
        lambda in_d, out_d, **_: torch.nn.Linear(in_d, out_d, bias=False),
    )

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(get_vocab_size=lambda: target_vocab, dtype=torch.float32, head_dtype=None),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=draft_hf),
            num_speculative_tokens=3,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1),
    )
    with set_current_vllm_config(VllmConfig()):
        draft_model = model_module.DFlash2Qwen3Model(vllm_config=vllm_config)
    assert draft_model.candidate_selector.predecessor_codebook.shape == (draft_vocab, rank)

    gen = torch.Generator().manual_seed(91)
    weight = torch.randn(target_vocab, hidden_size, generator=gen)
    hidden = torch.randn(2, 2, hidden_size, generator=gen)
    # Strongly bias target-only rows (>= draft_vocab) to verify candidate masking.
    weight[draft_vocab:] = hidden[0, 0] * 50.0
    tp_group = SimpleNamespace(rank_in_group=0, world_size=1)
    pcp_group = SimpleNamespace(rank_in_group=0, world_size=1, device_group=object())
    for name, value in (
        ("get_tp_group", tp_group),
        ("get_pcp_group", pcp_group),
        ("get_lmhead_tp_group", pcp_group),
        ("get_current_vllm_config", vllm_config),
        ("enable_pcp_embedding_lmhead_weight_sharding", False),
        ("embedding_tp_enable", False),
        ("lmhead_tp_enable", False),
    ):
        monkeypatch.setattr(vocab_module, name, lambda value=value: value)
    shared_head = vocab_module.AscendParallelLMHead(
        num_embeddings=target_vocab, embedding_dim=hidden_size, padding_size=8, prefix="lm_head"
    )
    shared_head.weight_loader(shared_head.weight, weight)

    def fake_causal_parent_init(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        self.config = draft_hf
        self.model = draft_model
        self.lm_head = shared_head

    monkeypatch.setattr(model_module.DFlashQwen3ForCausalLM, "__init__", fake_causal_parent_init)
    with set_current_vllm_config(vllm_config):
        causal_lm = model_module.DFlash2Qwen3ForCausalLM(vllm_config=vllm_config)

    assert causal_lm.candidate_logits_processor.org_vocab_size == draft_vocab
    cand_ids, cand_vals = causal_lm.compute_candidates(hidden.flatten(0, 1))
    assert int(cand_ids.min()) >= 0 and int(cand_ids.max()) < draft_vocab
    cand_ids = cand_ids.view(2, 2, top_k)
    cand_vals = cand_vals.view(2, 2, top_k)

    # Verify _score_edges clamps out-of-range chunked-prefill placeholder anchors to [0, draft_vocab - 1].
    pred = torch.arange(draft_vocab * rank, dtype=torch.float32).view(draft_vocab, rank)
    succ = torch.ones((draft_vocab, rank), dtype=torch.float32)
    proj_hidden = torch.ones((2, 2, rank), dtype=torch.float32)
    scores = model_module._score_edges(
        pred, succ, cand_ids, cand_vals, proj_hidden, torch.tensor([target_vocab - 1, -1]), top_k=top_k
    )
    expected_req0 = cand_vals[0, 0, None, :] + pred[draft_vocab - 1].sum()
    expected_req1 = cand_vals[1, 0, None, :] + pred[0].sum()
    torch.testing.assert_close(scores[0, 0], expected_req0.expand(top_k, top_k))
    torch.testing.assert_close(scores[1, 0], expected_req1.expand(top_k, top_k))
