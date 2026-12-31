# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark tree contracts shared by eager execution and native FULL replay."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention.tree_attention.common_tree import (
    get_sparse_tree_config,
    get_tree_spec_config,
    max_decode_width,
    tree_fa3_enabled,
)
from vllm_ascend.worker.v2.spec_decode.tree import commit
from vllm_ascend.worker.v2.spec_decode.tree.kv_binding import (
    CachePlane,
    LaneLayout,
    allocate_a5_scratch_plane,
    build_a5_verify_block_table,
    scratch_write_slots,
    window_indices,
)
from vllm_ascend.worker.v2.spec_decode.tree.scoring import BestFirstTable, best_first_capacities, select_candidates
from vllm_ascend.worker.v2.spec_decode.tree.verify_state import DSparkVerifyState, TreeShape


def _config(**tree):
    return NS(
        additional_config={"tree_spec_config": tree},
        num_speculative_tokens=2,
        model_config=NS(architectures=["DeepseekV41ForCausalLM"], hf_text_config=NS(num_attention_heads=64)),
        speculative_config=NS(
            method="dspark",
            draft_model_config=NS(architectures=["DeepseekV41DSparkModel"]),
            num_speculative_tokens=2,
            enable_adaptive_verification=False,
            uses_dynamic_speculative_decoding=lambda: False,
            prefill_context_kv_only=False,
            draft_decode_context_parallel_size=1,
        ),
        attention_config=NS(backend=None, hisparse_config=None),
        parallel_config=NS(
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        cache_config=NS(enable_prefix_caching=False),
    )


def test_dspark_reuses_tree_budget_without_changing_draft_depth(monkeypatch):
    from vllm_ascend.device import hardware_profile

    monkeypatch.setattr(hardware_profile, "get_current_hardware_profile", lambda: NS(supports=lambda capability: True))
    config = _config(budget=4, topk=2)
    tree = get_sparse_tree_config(config)
    tree.validate_runtime(config)
    assert max_decode_width(config) == 5
    assert tree.target_config(config).speculative_config.num_speculative_tokens == 4
    assert config.speculative_config.num_speculative_tokens == 2
    assert not tree_fa3_enabled(config)
    assert tree_fa3_enabled(_config(budget=4))
    assert get_sparse_tree_config(_config(budget=4)) is None
    config.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="prefix-caching"):
        tree.validate_runtime(config)


@pytest.mark.parametrize("opts", [{"budget": 4}, {"topk": 1}, {"topk": 1, "budget": 4}, {"budget": 64, "topk": 16}])
def test_invalid_dspark_geometry(opts):
    config = _config(**opts)
    with pytest.raises(ValueError, match="DSpark"):
        get_tree_spec_config(config).validate_runtime(config)


@pytest.mark.parametrize("k", [True, 0, 17, "2"])
def test_invalid_topk(k):
    with pytest.raises(ValueError, match="tree_spec_config"):
        get_tree_spec_config(_config(budget=4, topk=k))


def test_markov_scoring_maps_target_ids_and_excludes_dead_parents():
    seen = []

    def embed(ids):
        seen.append(ids.clone())
        return ids.float().unsqueeze(-1)

    model = NS(
        markov_embed=embed,
        markov_bias=lambda x: torch.cat((x, -x, torch.zeros_like(x)), dim=-1),
        map_draft_to_target=lambda ids: ids + 10,
    )
    logits = torch.tensor([[[2.0, 1.0, -torch.inf], [1.0, 1.0, 1.0]], [[torch.nan] * 3, [1.0, 0.0, 0.0]]])
    table = BestFirstTable.allocate(2, 4, 2, 2, "cpu")
    table.populate(model, logits, torch.tensor([0, 0]))
    assert best_first_capacities(4, 2, 2) == (2, 2)
    assert seen[1].tolist() == [[10, 11], [0, 0]]
    assert table.child_counts[0, :, :2].tolist() == [[2, 0], [1, 1]]
    assert table.child_counts[1].sum() == 0
    assert table.slots[1].eq(-1).all()
    assert table.slots[0, 1, :2, 0].tolist() == [0, 1]
    assert table.ids[0, 1, :2].tolist() == [10, 10]  # Same token, different parents.
    scores, _ = select_candidates(torch.tensor([[3.0, 2.0, 1.0]]), 2)
    torch.testing.assert_close(scores, torch.log_softmax(torch.tensor([[3.0, 2.0, 1.0]]), -1)[:, :2])


def _batch(requests=1, padded=1):
    # Root 0 has siblings 1 and 2. Node 3 is under 2, node 4 under 1.
    return NS(
        num_tokens=requests * 5,
        num_reqs=requests,
        num_tokens_after_padding=padded * 5,
        num_reqs_after_padding=padded,
        num_draft_tokens=requests * 4,
        num_draft_tokens_per_req=[4] * requests,
        is_dummy=False,
        query_start_loc_np=list(range(0, requests * 5 + 1, 5)),
        query_start_loc=torch.arange(requests + 1, dtype=torch.int32) * 5,
        cu_num_logits=torch.arange(requests + 1, dtype=torch.int32) * 5,
        idx_mapping=torch.arange(requests - 1, -1, -1),
        positions=torch.tensor([3, 4, 4, 5, 5] * padded),
        spec_tree_parents=torch.tensor([[-1, 0, 0, 2, 1]], dtype=torch.int32).repeat(padded, 1),
        spec_tree_path=torch.tensor([[0, 2, 3, -1, -1]], dtype=torch.int32).repeat(requests, 1),
    )


def _state(*counts):
    return DSparkVerifyState(TreeShape(2, 4), torch.tensor(counts, dtype=torch.int32))


def test_sibling_visibility_and_c2_parity():
    batch = _batch(2, 2)
    _state(4, 4).prepare_step(batch, (), capture=False, full=False)
    plan = batch.tree_plan
    assert plan["ancestors"][[3, 4, 8]].tolist() == [[0, 2, 3], [0, 1, 4], [5, 7, 8]]
    assert commit.predecessor_rows(plan).tolist() == [-1, 0, 0, 2, 1, -1, 5, 5, 7, 6]
    alloc = allocate_a5_scratch_plane(plan, torch.empty(5, 32, 8), 32, 4)
    table = build_a5_verify_block_table(torch.tensor([[1, 2], [3, 1]], dtype=torch.int32), alloc, 2)
    assert table.tolist() == [[1, 2, 4], [3, 1, 4]]
    indices, lengths = window_indices(plan, 2, alloc, 4)
    assert indices[[3, 4, 8], 0].tolist() == [[2, 64, 66, 67], [2, 64, 65, 68], [2, 80, 82, 83]]
    assert lengths[:, 0].tolist() == [4] * 10
    slots, coords = scratch_write_slots(plan, alloc, 2)
    assert slots.tolist() == [128, -1, -1, 131, 132, 144, -1, -1, 147, 148]
    assert coords[8].tolist() == [4, 19]
    assert coords[1].tolist() == [-1, -1]


def test_truncated_and_invalidated_requests_cannot_match_padding():
    batch = _batch(2, 2)
    batch.cu_num_logits = torch.tensor([0, 3, 8], dtype=torch.int32)
    _state(0, 4).prepare_step(batch, (), capture=False, full=False)
    assert batch.tree_plan["counts"].tolist() == [2, 0]
    assert batch.tree_plan["drafted"].tolist() == [4, 0]
    assert batch.spec_tree_parents.tolist() == [[-1, 0, 0, -1, -1], [-1] * 5]
    assert batch.tree_plan["req_valid"].tolist() == [True] * 3 + [False] * 2 + [True] + [False] * 4


def test_mixed_prompt_tail_does_not_commit_placeholder_drafts():
    batch = _batch(2, 2)
    batch.is_prefilling_np = [False, True]
    batch.prefill_len_np = [2, 7]
    batch.num_computed_prefill_tokens_np = [2, 4]
    _state(4, 4).prepare_step(batch, (), capture=False, full=False)
    plan = batch.tree_plan
    assert plan["counts"].tolist() == [4, 0]
    assert plan["linear_lengths"].tolist() == [0, 3]
    assert plan["token_valid"].tolist() == [True] * 8 + [False] * 2
    lengths, source, requests, offsets = commit.ring_writes(plan, batch.spec_tree_path, 4)
    assert lengths.tolist() == [3, 3]
    assert requests.tolist() == [0, 0, 0, -1, 1, 1, 1, -1]
    assert source[requests >= 0].tolist() == [3, 2, 0, 7, 6, 5]
    assert offsets[requests >= 0].tolist() == [2, 1, 0, 2, 1, 0]


def test_ring_writers_keep_only_the_final_revolution():
    plan = dict(linear_lengths=torch.tensor([97]), query_start_loc=torch.tensor([0, 97]))
    _, source, requests, offsets = commit.ring_writes(plan, torch.full((1, 5), -1), 32)
    assert source.tolist() == list(range(96, 64, -1))
    assert requests.eq(0).all()
    assert sorted(((offsets + 17) % 32).tolist()) == list(range(32))


def test_full_stages_live_rows_and_clears_previous_requests():
    state, tables = _state(4, 4), (torch.zeros(2, 2),)
    capture = _batch(2, 2)
    capture.is_dummy = True
    state.prepare_step(capture, tables, capture=True, full=False)
    stable = state.buckets[10]
    addresses = {k: v.data_ptr() for k, v in stable.items() if isinstance(v, torch.Tensor)}
    for n in (2, 1, 2):
        eager, full = _batch(n, 2), _batch(n, 2)
        state.prepare_step(eager, tables, capture=False, full=False)
        state.prepare_step(full, tables, capture=False, full=True)
        assert full.tree_plan["bucket"] is stable
        for name in ("prefix", "start", "positions", "depths", "parent", "ancestors", "token_valid", "req_valid"):
            expected = eager.tree_plan[name]
            assert stable[name].data_ptr() == addresses[name]
            torch.testing.assert_close(stable[name][: len(expected)], expected)
            assert not stable[name][len(expected) :].any()
    state.prepare_step(capture, tables, capture=True, full=True)
    assert not stable["req_valid"].any()
    assert not stable["prefix"].any()
    with pytest.raises(RuntimeError, match="binding"):
        state.prepare_step(_batch(1, 2), (tables[0].clone(),), capture=False, full=True)


def test_full_rejects_nonuniform_capture_and_replay():
    state, batch = _state(4, 4), _batch(2, 2)
    batch.num_tokens_after_padding = 9
    with pytest.raises(ValueError, match="uniform"):
        state.prepare_step(batch, (), capture=True, full=False)
    batch.num_tokens_after_padding = 10
    state.prepare_step(batch, (), capture=True, full=False)
    batch.num_draft_tokens_per_req[0] = 0
    with pytest.raises(ValueError, match="uniform"):
        state.prepare_step(batch, (), capture=False, full=True)


@pytest.mark.parametrize("full", [False, True])
def test_commit_consumes_sampler_path_exactly_once(monkeypatch, full):
    state, batch = _state(4), _batch(1, 2)
    if full:
        state.prepare_step(_batch(2, 2), (), capture=True, full=False)
    state.prepare_step(batch, (), capture=False, full=full)
    plan = batch.tree_plan.get("bucket", batch.tree_plan)
    plan["records"].append(object())
    write = Mock()
    monkeypatch.setattr(commit, "build_descriptors", lambda _: ())
    monkeypatch.setattr(commit, "commit_rows", write)
    state.commit_step(batch)
    write.assert_called_once()
    accepted = write.call_args.args[2]
    assert accepted[0].tolist() == [0, 2, 3, -1, -1]
    assert accepted.shape[0] == (2 if full else 1)
    if full:
        assert accepted[1].eq(-1).all()
    with pytest.raises(RuntimeError, match="exactly one"):
        state.commit_step(batch)


def test_tail_reservation_and_descriptor_reject_history_pages():
    lane = LaneLayout(128, 17)
    assert lane.stride == 32 and lane.pages(5) == 2
    assert lane.address(4) == (1, 0)
    plane = CachePlane(torch.empty(6, 128, 12), torch.tensor([[2]], dtype=torch.int32), 1, 128, 4)
    assert plane.descriptor(0, 4, 0)[8:] == (0, 4, 0)
    with pytest.raises(ValueError, match="Invalid tree page"):
        plane.descriptor(0, 3, 0)


@pytest.fixture
def npu():
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Requires Ascend NPU")
    return torch.device("npu")


def test_bounded_best_first_stops_at_exhaustion(npu):
    from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_tree_from_sorted_child_scores

    table = BestFirstTable.allocate(3, 4, 2, 2, npu)
    table.ids.zero_()
    table.ids[:, :, :2] = torch.tensor([[11, 12], [21, 22]], device=npu)
    table.slots.fill_(-1)
    table.values.fill_(-torch.inf)
    table.child_counts.zero_()
    table.slots[:2, 0, 0] = torch.tensor([0, 1], device=npu)
    table.values[:2, 0, 0] = torch.tensor([-0.1, -1.0], device=npu)
    table.child_counts[:2, 0, 0] = 2
    table.values[0, 1, 0] = torch.tensor([-0.2, -0.3], device=npu)
    table.slots[0, 1, 0] = torch.tensor([0, 1], device=npu)
    table.child_counts[0, 1, 0] = 2
    tokens = torch.zeros(3, 4, dtype=torch.int32, device=npu)
    parents = torch.full((3, 5), -1, dtype=torch.int32, device=npu)
    counts = torch.zeros(3, dtype=torch.int32, device=npu)
    build_tree_from_sorted_child_scores(
        table.ids, table.values, table.slots, tokens, parents, child_counts=table.child_counts, num_nodes=counts
    )
    assert counts.tolist() == [4, 2, 0]
    assert tokens.tolist() == [[11, 21, 22, 12], [11, 12, 0, 0], [0] * 4]
    assert parents.tolist() == [[-1, 0, 1, 1, 0], [-1, 0, 0, -1, -1], [-1] * 5]


@pytest.mark.parametrize("folded", [False, True])
def test_packed_commit_never_copies_a_rejected_sibling(npu, folded):
    rows = 16
    cache = torch.zeros((3, 2, 544) if folded else (3, rows, 64), dtype=torch.uint8, device=npu)
    table = torch.tensor([[1]], dtype=torch.int32, device=npu)
    plane = CachePlane(cache, table, 1, rows, 2, folded)
    for i in range(5):
        if folded:
            cache[2, 0, i * 64 : (i + 1) * 64] = i + 1
            cache[2, 0, 512 + i * 4 : 516 + i * 4] = 10 + i
        else:
            cache[2, i] = i + 1
    alloc = NS(req_pages_cpu=(2,), req_lane_offsets_cpu=(0,))
    prefix = torch.tensor([0], device=npu)
    plan = dict(records=[(plane, alloc)], n_req=1, start=prefix, prefix=prefix, mixed=False, rings=[], max_q=3)
    path = torch.tensor([[0, 2, 3, -1, -1]], device=npu, dtype=torch.int32)
    commit.commit_rows(plan, commit.build_descriptors(plan), path)
    if folded:
        assert cache[1, 0, :256:64].tolist() == [1, 3, 4, 0]
        assert cache[1, 0, 512:528:4].tolist() == [10, 12, 13, 0]
    else:
        assert cache[1, :4, 0].tolist() == [1, 3, 4, 0]


def test_full_rebind_releases_old_buffers():
    state, batch = _state(4), _batch()
    tables = (torch.zeros(1, 4),)
    state.prepare_step(batch, tables, capture=True, full=False)
    warmup = batch.tree_plan
    warmup["bound"] = {"meta": NS(tree_plan=warmup)}
    state.prepare_step(batch, tables, capture=True, full=False)
    assert not warmup
    captured = batch.tree_plan
    state.reset()
    assert not state.buckets and not captured
    state.prepare_step(batch, (tables[0].clone(),), capture=True, full=False)
    assert state.buckets[5] is not captured


@pytest.mark.parametrize("execution", ["eager", "replay", "skipped", "idle"])
def test_dspark_publishes_only_real_queries_and_compacts_aliases_once(monkeypatch, execution):
    from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator
    from vllm_ascend.worker.v2.spec_decode.tree.dspark import DSparkTreeSpeculator

    spec = object.__new__(DSparkTreeSpeculator)
    spec.model_state = NS(is_runtime_idle_dp_run=execution == "idle")
    spec.tree_verify_state = _state(1, 2)
    spec.spec_tree_parents = torch.full((2, 5), -1, dtype=torch.int32)
    spec._parents = torch.tensor([[-1, 0, 0, 1, 2]], dtype=torch.int32)
    spec._counts = torch.tensor([4], dtype=torch.int32)
    batch = _batch()
    batch.idx_mapping = torch.tensor([1])
    batch.tree_plan = {}
    batch.tree_committed = True
    hidden = torch.arange(5)

    def propose(self, batch, metadata, slots, last, aux, *args, **kwargs):
        if execution == "idle":
            assert torch.equal(last, torch.arange(5))
        else:
            assert last[:3].tolist() == [0, 2, 3]
            assert aux[1][:3].tolist() == [10, 12, 13]
            assert batch.positions[:3].tolist() == [3, 4, 5]
        if execution == "replay":
            self._prepare_graph_replay()
        elif execution == "eager":
            self._draft_executed = True
        return torch.zeros((1, 4), dtype=torch.int32)

    monkeypatch.setattr(AscendDSparkSpeculator, "propose", propose)
    monkeypatch.setattr(AscendDSparkSpeculator, "_prepare_graph_replay", lambda self: None)
    spec.propose(batch, {}, {}, hidden, [hidden, hidden + 10], *([torch.zeros(1)] * 6), num_speculative_tokens=4)
    expected = {"skipped": 0, "idle": 2}.get(execution, 4)
    assert spec.tree_verify_state.num_nodes.tolist() == [1, expected]
    assert spec.spec_tree_parents[0].eq(-1).all()
    assert spec.spec_tree_parents[1].tolist() == (spec._parents[0].tolist() if expected == 4 else [-1] * 5)


def test_dspark_rejects_sampling_before_scheduling():
    from vllm.exceptions import VLLMValidationError

    params = NS(
        temperature=0.0,
        logprobs=None,
        logprob_token_ids=None,
        structured_outputs=None,
        logit_bias=None,
        allowed_token_ids=None,
        bad_words=None,
        min_tokens=0,
        thinking_token_budget=None,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        repetition_penalty=1.0,
    )
    config = get_tree_spec_config(_config(budget=4, topk=2))
    config.validate_sampling_params(params)
    params.temperature = 0.5
    with pytest.raises(VLLMValidationError, match="greedy"):
        config.validate_sampling_params(params)


def test_full_replay_reads_updated_tree_positions_on_npu(npu):
    state = DSparkVerifyState(TreeShape(2, 4), torch.tensor([4], dtype=torch.int32, device=npu))
    batch = _batch()
    for key, value in vars(batch).items():
        if isinstance(value, torch.Tensor):
            setattr(batch, key, value.to(npu))
    state.prepare_step(batch, (), capture=True, full=False)
    bucket = state.buckets[5]
    alloc = allocate_a5_scratch_plane(bucket, torch.empty(5, 32, 8, device=npu), 32, 4)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        scratch_write_slots(bucket, alloc, 2)
        window_indices(bucket, 2, alloc, 4)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            slots, _ = scratch_write_slots(bucket, alloc, 2)
            indices, lengths = window_indices(bucket, 2, alloc, 4)
    torch.npu.current_stream().wait_stream(stream)
    for _ in range(2):
        state.prepare_step(batch, (), capture=False, full=True)
        graph.replay()
        plan = batch.tree_plan
        eager_slots, _ = scratch_write_slots(plan, alloc, 2)
        eager_indices, eager_lengths = window_indices(plan, 2, alloc, 4)
        torch.testing.assert_close(slots, eager_slots)
        torch.testing.assert_close(indices, eager_indices)
        torch.testing.assert_close(lengths, eager_lengths)
        batch.positions.add_(1)
