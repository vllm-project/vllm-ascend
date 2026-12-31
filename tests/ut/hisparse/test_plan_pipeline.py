# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""The fused decode's planner: who plans, who reuses a plan, and what stops a launch."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

import vllm_ascend.hisparse.fused_ops as fused_ops
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.fused_ops import (
    LIM_CACHE_BLOCK_SIZE,
    LIM_TOPK,
    AscendHiSparseFusedOps,
)
from vllm_ascend.hisparse.plan_pipeline import AicpuPlanPipeline, AicpuPlanStream
from vllm_ascend.hisparse.qlih_fe import EvictionStream, QlihFeGroup

_BLOCK = LIM_CACHE_BLOCK_SIZE
_REQS = 4


@pytest.fixture(autouse=True)
def without_a_device(monkeypatch):
    """The planner only orders streams and events. Nothing here reaches a device."""

    class Stream:
        def record(self, stream):
            pass

        def wait_event(self, event):
            pass

        def wait_stream(self, stream):
            pass

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            Stream=Stream,
            Event=Stream,
            current_stream=Stream,
            stream=nullcontext,
            is_current_stream_capturing=lambda: False,
        ),
        raising=False,
    )


class _Registration:
    """A hashable stand-in for the host pool registration."""

    def address_of(self, dram):
        return 0


def _native(calls):
    """Operator entry points that only record their calls."""

    def copy_sfa(**kwargs):
        # The planner zeroes its count tensor before returning, so keep what it held here.
        calls.append(dict(kwargs, counts_at_call=kwargs["copy_counts"].tolist()))
        return torch.zeros(_REQS, 1, 512)

    return SimpleNamespace(
        hisparse_pre_qlih=lambda *args: calls.append(args),
        hisparse_mapped_host_view=lambda dram, address: dram.clone(),
        hisparse_fused_scatter_copy_quant_sparse_flash_attention=copy_sfa,
    )


def _ops(native):
    """The fused-operator state of one index group, with its QLIH history."""
    ops = AscendHiSparseFusedOps(device=torch.device("cpu"), max_num_reqs=_REQS, max_rows=_REQS * 4)
    ops._native = native
    states = torch.arange(_REQS, dtype=torch.int32)
    worker = EvictionStream(torch.device("cpu"), _REQS, states, torch.int32)
    tags = torch.zeros(_REQS, 2 * LIM_TOPK, dtype=torch.int32)
    ops.qlih_fe = QlihFeGroup(worker, 2 * LIM_TOPK, tags=tags, host_pages=64)
    return ops


def _bind(ops, first_layer, *, members=2, draft=False):
    """A bound index group and the metadata of its pure-decode forward.

    ``first_layer`` numbers the leader; the followers are the next layers.
    """

    def pages(width):
        return torch.arange(_REQS * width, dtype=torch.int32).view(_REQS, width) % 5 + 1

    names = [f"model.layers.{first_layer + i}.self_attn.attn" for i in range(members)]
    # Every layer of the group reads the same mapping through its own handle.
    shared = SimpleNamespace(
        resident=pages(2),
        source=pages(3),
        hot=pages(4),
        states=torch.arange(_REQS, dtype=torch.int32),
        starts=torch.arange(_REQS + 1, dtype=torch.int32),
        seq_lens=torch.full((_REQS,), 512, dtype=torch.int32),
    )
    layers, meta, caches = {}, {}, []
    for index, name in enumerate(names):
        caches.append(
            SimpleNamespace(
                runtime=SimpleNamespace(
                    is_group_leader=index == 0,
                    cache_ops=SimpleNamespace(fused=ops, host_mapping=_Registration()),
                    max_swap_rows=_REQS * 4,
                    hot=SimpleNamespace(
                        block_size=_BLOCK,
                        attention_block_stride=_BLOCK,
                        attention_cache=torch.zeros(_REQS, _BLOCK, C8_ROW_BYTES, dtype=torch.int8),
                    ),
                    hot_block_table=shared.hot,
                    request_state_indices=shared.states,
                    host_cache=torch.zeros(_REQS * _BLOCK, C8_ROW_BYTES, dtype=torch.int8),
                ),
                draft_layer=draft,
                dummy_batch=False,
                block_table=shared.resident,
                host_block_table=shared.source,
            )
        )
        layers[name] = SimpleNamespace(hisparse_cache=caches[index], index_group_index=index, skip_topk=index != 0)
        # Followers derive the same mapping; only their request-id buffer may differ.
        meta[name] = SimpleNamespace(
            num_decode_tokens=_REQS,
            num_prefills=0,
            num_actual_tokens=_REQS,
            pcp_partitioned=False,
            pcp_has_global_prefill=False,
            num_decodes=_REQS,
            num_reqs=_REQS,
            block_size=_BLOCK,
            req_id_per_token=torch.arange(_REQS),
            query_start_loc=shared.starts,
            seq_lens=shared.seq_lens,
        )
    caches[0].index_group_caches = caches
    return SimpleNamespace(layers=layers, meta=meta, names=names, caches=caches, ops=ops)


@pytest.fixture
def group():
    """One index group of a leader and one follower, recording every operator call."""
    calls = []
    return SimpleNamespace(calls=calls, **vars(_bind(_ops(_native(calls)), 3)))


def test_the_leader_plans_once_per_forward_and_its_followers_take_that_plan(group, monkeypatch):
    leader, follower = group.caches
    leader_meta, follower_meta = (group.meta[name] for name in group.names)
    context = SimpleNamespace(current=object())
    monkeypatch.setattr(fused_ops, "get_forward_context", lambda: context.current)

    plan = group.ops.plan_for_forward(leader, leader, leader_meta, layer_name=group.names[0])
    reused = group.ops.plan_for_forward(follower, leader, follower_meta, layer_name=group.names[1])
    assert reused is plan and len(group.calls) == 1

    # The next forward context owns a new plan. Its leader still has to come first.
    context.current = object()
    with pytest.raises(RuntimeError, match="missing its leader plan"):
        group.ops.plan_for_forward(follower, leader, follower_meta, layer_name=group.names[1])
    replanned = group.ops.plan_for_forward(leader, leader, leader_meta, layer_name=group.names[0])
    assert replanned is not plan and len(group.calls) == 2


def test_nothing_is_planned_for_a_forward_without_decode_rows(group, monkeypatch):
    monkeypatch.setattr(fused_ops, "get_forward_context", lambda: object())
    leader, follower = group.caches
    follower_meta = group.meta[group.names[1]]
    follower_meta.num_decode_tokens = 0
    assert group.ops.plan_for_forward(follower, leader, None) is None
    assert group.ops.plan_for_forward(follower, leader, follower_meta) is None
    assert not group.calls


@pytest.mark.parametrize(
    ("holder", "attribute", "value", "message"),
    [
        ("cache", "forward", SimpleNamespace(dummy_batch=True), "received a dummy cache"),
        ("cache", "draft_layer", True, "has no shared TopK binding"),
        ("meta", "pcp_partitioned", True, "Unsupported HiSparse fused decode"),
        ("meta", "pcp_has_global_prefill", True, "Unsupported HiSparse fused decode"),
    ],
)
def test_a_decode_the_planner_cannot_describe_fails_before_any_launch(group, holder, attribute, value, message):
    leader, meta = group.caches[0], group.meta[group.names[0]]
    setattr({"cache": leader, "meta": meta}[holder], attribute, value)
    with pytest.raises(RuntimeError, match=message):
        group.ops.plan_for_batch(leader, leader, meta, layer_name=group.names[0])
    assert not group.calls


def test_tables_bound_wider_than_at_startup_fail_before_any_launch(group):
    # A bound width is fixed before graph capture.
    group.ops.bind_block_tables(8, 8, 8)
    leader = group.caches[0]
    with pytest.raises(RuntimeError, match="width changed after binding"):
        group.ops.plan_for_batch(leader, leader, group.meta[group.names[0]], layer_name=group.names[0])
    assert not group.calls


def test_a_reused_selection_needs_a_bound_draft_layer_with_step_zero_tables(group):
    leader, meta = group.caches[0], group.meta[group.names[0]]
    with pytest.raises(RuntimeError, match="requires a bound single-query draft decode"):
        group.ops.plan_for_batch(leader, leader, meta, reuse_topk=True)
    leader.draft_layer = True
    group.ops.bind_mtp(torch.arange(_REQS, dtype=torch.int32))
    with pytest.raises(RuntimeError, match="requires step-0 tables"):
        group.ops.plan_for_batch(leader, leader, meta, reuse_topk=True)
    assert not group.calls


def test_a_reused_selection_refills_its_cold_prefill_rows_once(group):
    ops, leader = group.ops, group.caches[0]
    meta = group.meta[group.names[0]]
    leader.draft_layer = True
    ops.bind_mtp(torch.arange(_REQS, dtype=torch.int32))
    ops.bind_block_tables(2, 3, 4)
    # Step 0 left every row real and each prefill row's refill count in ``pending``.
    ops.mtp.inactive.zero_()
    ops.mtp.pending.copy_(torch.tensor([3, 0, 2, 0], dtype=torch.int32))
    plan = ops.plan_for_batch(leader, leader, meta, layer_name=group.names[0], reuse_topk=True)
    logical = torch.arange(_REQS * LIM_TOPK, dtype=torch.int32).view(_REQS, LIM_TOPK)
    query, rope = torch.zeros(_REQS, 1, 512), torch.zeros(_REQS, 1, 64)

    ops.copy_sfa(plan, leader, query, rope, 0.125, logical_topk=logical)
    ops.copy_sfa(plan, leader, query, rope, 0.125, logical_topk=logical)

    first, second = (call for call in group.calls if isinstance(call, dict))
    assert first["counts_at_call"] == [3, 0, 2, 0]
    assert not ops.mtp.pending.any()
    assert first["copy_counts"].data_ptr() == ops.mtp.pending.data_ptr()
    assert torch.equal(first["topk_src_ids"], logical.unsqueeze(1))
    assert first["topk_dst_slots"].data_ptr() == ops.mtp.slots.data_ptr()
    assert first["topk_miss_counts"].data_ptr() == ops.mtp.no_misses.data_ptr()
    assert plan.copy_is_first_fill.data_ptr() == ops.mtp.bulk.data_ptr()
    assert second["counts_at_call"] == [0, 0, 0, 0]


@pytest.mark.parametrize("null", [0, 9])
@pytest.mark.parametrize("stride", [1, 2])
def test_staged_block_ids_count_view_pages_and_keep_the_null_pages(null, stride):
    ops = AscendHiSparseFusedOps(device=torch.device("cpu"), max_num_reqs=_REQS, max_rows=_REQS)
    ops.resident_null_block = null
    # A layer view may address a fraction of a Core block. Block IDs then count its pages.
    rows = torch.zeros(3 * _BLOCK, C8_ROW_BYTES, dtype=torch.int8)
    view = rows.view(3 * stride, _BLOCK // stride, C8_ROW_BYTES)
    cache = SimpleNamespace(
        runtime=SimpleNamespace(
            hot=SimpleNamespace(block_size=_BLOCK, attention_block_stride=_BLOCK, attention_cache=view),
            hot_block_table=torch.tensor([[1, 0, 2, 0], [0, null, 3, 4], [5, 6, 0, 0]], dtype=torch.int32),
        ),
        block_table=torch.tensor([[2, null], [0, 3], [4, 5]], dtype=torch.int32),
        host_block_table=torch.tensor([[1, 0, 2], [0, 3, 4], [5, 6, 0]], dtype=torch.int32),
    )

    # Requests 1 and 2 sit on state rows 2 and 0.
    source, resident, hot = ops._stage_tables(cache, cache, slice(1, 3), torch.tensor([2, 0]), "test")

    # Each Core table keeps its own width in the shared buffer. Real block IDs
    # count view pages; null pages and sources never scale.
    assert source.tolist() == [[0, 3, 4, 0], [5, 6, 0, 0]]
    assert resident.tolist() == [[4 * stride, 5 * stride, null, null], [2 * stride, null, null, null]]
    assert hot.tolist() == [[0, null, 3 * stride, 4 * stride], [5 * stride, 6 * stride, 0, 0]]
    assert ops._block_tables[0, 0].count_nonzero() == 0


@pytest.fixture
def forward():
    """The target stream over two index groups, and its pure-decode forward context."""
    calls, target, meta = [], {}, {}
    for first_layer in (3, 5):
        part = _bind(_ops(_native(calls)), first_layer)
        target.update(part.layers)
        meta.update(part.meta)
    stream = AicpuPlanStream(target, set(), is_draft=False)
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL, ubatch_slices=None, attn_metadata=meta)
    return SimpleNamespace(calls=calls, stream=stream, ctx=ctx, meta=meta, target=target)


def _run_group(forward, index):
    """One LIM per group and one Copy-SFA per layer, as the attention layers run them."""
    stream = forward.stream
    for layer, name in enumerate(stream.groups[index]):
        cache = forward.target[name].hisparse_cache
        with stream.layer(forward.ctx, name, cache, forward.meta[name]) as plan:
            if layer == 0:
                stream.wait_for_lim(plan)
            stream.after_copy(plan, cache)


@pytest.mark.parametrize(
    "case",
    [
        "mixed batch",
        "no decode rows",
        "padded rows",
        "PCP partitioned",
        "PCP global prefill",
        "piecewise graph",
        "microbatch",
        "no metadata",
    ],
)
def test_a_forward_that_cannot_be_planned_stays_out_of_the_pipeline(forward, case):
    ctx = forward.ctx
    leader = forward.meta[forward.stream.groups[0][0]]
    modes = {
        "mixed batch": lambda: setattr(leader, "num_prefills", 1),
        "no decode rows": lambda: setattr(leader, "num_decode_tokens", 0),
        "padded rows": lambda: setattr(leader, "num_actual_tokens", _REQS + 1),
        "PCP partitioned": lambda: setattr(leader, "pcp_partitioned", True),
        "PCP global prefill": lambda: setattr(leader, "pcp_has_global_prefill", True),
        "piecewise graph": lambda: setattr(ctx, "cudagraph_runtime_mode", CUDAGraphMode.PIECEWISE),
        "microbatch": lambda: setattr(ctx, "ubatch_slices", [slice(0, _REQS)]),
        "no metadata": lambda: setattr(ctx, "attn_metadata", None),
    }
    modes[case]()

    forward.stream.prime(ctx)

    assert not forward.stream.active and not forward.calls


def test_model_entry_starts_the_first_group_plan_and_only_once(forward):
    stream = forward.stream
    stream.prime(forward.ctx)
    assert stream.active and len(forward.calls) == 1
    with pytest.raises(RuntimeError, match="already active at model entry"):
        stream.prime(forward.ctx)
    stream.finish(failed=True)


def test_each_group_is_planned_one_group_ahead_and_the_last_copy_closes_the_forward(forward):
    stream = forward.stream
    stream.prime(forward.ctx)
    first_plan = stream._plan

    _run_group(forward, 0)
    # The last Copy-SFA of a group submits the next group's plan.
    assert len(forward.calls) == 2 and stream.active
    assert stream._plan is not first_plan
    _run_group(forward, 1)
    assert len(forward.calls) == 2 and not stream.active
    assert stream._ctx is stream._plan is None
    stream.finish(failed=False)


def test_a_group_must_run_one_lim_then_one_copy_sfa_per_layer(forward):
    stream, ctx = forward.stream, forward.ctx
    layers = [(name, forward.target[name].hisparse_cache, forward.meta[name]) for name in stream.groups[0]]

    # A follower cannot begin the forward.
    with pytest.raises(RuntimeError, match="forward started out of order"), stream.layer(ctx, *layers[1]):
        pass
    assert not stream.active

    # LIM joins the plan exactly once per group.
    stream.prime(ctx)
    with pytest.raises(RuntimeError, match="exactly one LIM per group"), stream.layer(ctx, *layers[0]) as plan:
        stream.wait_for_lim(plan)
        stream.wait_for_lim(plan)

    # Every layer adds one Copy-SFA, and only after the group's LIM.
    stream.prime(ctx)
    with pytest.raises(RuntimeError, match="out-of-order Copy-SFA"), stream.layer(ctx, *layers[0]) as plan:
        stream.after_copy(plan, layers[0][1])
    stream.prime(ctx)
    with pytest.raises(RuntimeError, match="plan was not consumed"), stream.layer(ctx, *layers[0]):
        pass
    # Only the three primed forwards reached the planner.
    assert len(forward.calls) == 3 and not stream.active


def _follower(forward):
    """The second layer of the first group: where a member can differ from its leader."""
    impl = forward.target[forward.stream.groups[0][1]]
    return SimpleNamespace(meta=forward.meta[forward.stream.groups[0][1]], impl=impl, cache=impl.hisparse_cache)


_MEMBER = "Incompatible HiSparse AICPU group member"


@pytest.mark.parametrize(
    ("break_", "message"),
    [
        (lambda m: setattr(m.meta, "num_decode_tokens", 0), _MEMBER),
        (lambda m: setattr(m.meta, "num_prefills", 1), _MEMBER),
        (lambda m: setattr(m.meta, "num_actual_tokens", _REQS + 1), _MEMBER),
        (lambda m: setattr(m.meta, "pcp_partitioned", True), _MEMBER),
        (lambda m: setattr(m.meta, "pcp_has_global_prefill", True), _MEMBER),
        (lambda m: setattr(m.meta, "num_reqs", _REQS + 1), _MEMBER),
        (lambda m: setattr(m.cache.runtime, "max_swap_rows", 0), _MEMBER),
        (lambda m: setattr(m.cache.runtime.cache_ops, "fused", object()), _MEMBER),
        (lambda m: setattr(m.impl, "skip_topk", False), _MEMBER),
        (lambda m: setattr(m.meta, "seq_lens", m.meta.seq_lens.clone()), _MEMBER),
    ],
)
def test_a_group_member_that_differs_from_its_leader_fails_before_any_launch(forward, break_, message):
    break_(_follower(forward))
    with pytest.raises(RuntimeError, match=message):
        forward.stream.prime(forward.ctx)
    assert not forward.calls
    forward.stream.finish(failed=True)


def test_a_forward_without_one_metadata_map_fails_at_its_first_layer(forward):
    name = forward.stream.groups[0][0]
    forward.ctx.attn_metadata = None
    cache = forward.target[name].hisparse_cache
    with (
        pytest.raises(RuntimeError, match="single forward metadata map"),
        forward.stream.layer(forward.ctx, name, cache, forward.meta[name]),
    ):
        pass
    assert not forward.calls


def test_an_interrupted_forward_drains_its_plan_and_drops_the_history(forward):
    stream = forward.stream
    leader = forward.target[stream.groups[0][0]].hisparse_cache
    history = leader.runtime.cache_ops.fused.qlih_fe.tags
    history.fill_(5)
    stream.prime(forward.ctx)
    assert stream.active and stream._waiting

    stream.finish(failed=True)

    assert not stream.active and stream._plan is None and not stream._waiting
    assert history.eq(-1).all()
    # Ending before the last Copy-SFA is a failure even when nothing was raised.
    stream.prime(forward.ctx)
    with pytest.raises(RuntimeError, match="ended before the last Copy-SFA"):
        stream.finish(failed=False)
    assert not stream.active


@pytest.mark.parametrize(
    ("break_", "message"),
    [
        (lambda part: setattr(part.caches[0].runtime, "is_group_leader", False), "follower precedes its leader"),
        (lambda part: part.caches[0].index_group_caches.reverse(), "consecutive bound index groups"),
        (lambda part: part.caches[0].index_group_caches.append(object()), "complete index groups"),
        (lambda part: part.layers.update(_bind(part.ops, 5).layers), "independent plan buffers per group"),
    ],
)
def test_a_binding_without_whole_independent_index_groups_is_refused(break_, message):
    part = _bind(_ops(_native([])), 3)
    break_(part)
    with pytest.raises(RuntimeError, match=message):
        AicpuPlanStream(part.layers, set(), is_draft=False)


def _model(calls, *specs):
    """Layer objects as the model runner hands them to the pipeline."""
    parts = [_bind(_ops(_native(calls)), first_layer, **options) for first_layer, options in specs]
    layers = {
        name: SimpleNamespace(hisparse_cache=impl.hisparse_cache, impl=impl)
        for part in parts
        for name, impl in part.layers.items()
    }
    for part in parts:
        if part.caches[0].draft_layer:
            for impl in part.layers.values():
                impl._mtp_last_token_indices = torch.arange(_REQS, dtype=torch.int32)
    drafts = {name for name, impl in layers.items() if impl.hisparse_cache.draft_layer}
    return SimpleNamespace(parts=parts, layers=layers, drafts=drafts)


def test_the_draft_step_zero_plans_through_its_own_stream():
    calls = []
    model = _model(calls, (3, {}), (7, {"members": 1, "draft": True}))
    target, draft = model.parts
    pipeline = AicpuPlanPipeline(model.layers, model.drafts)
    stream = pipeline.draft
    assert pipeline.groups == [target.names] and stream.groups == [draft.names]
    assert stream.is_draft and draft.ops.mtp is not None
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL, ubatch_slices=None, attn_metadata=draft.meta)

    stream.prime(ctx)
    assert stream.active and len(calls) == 1
    # Each forward owns its stream: ending the target's leaves the draft's alone.
    pipeline.finish(failed=True)
    assert stream.active
    stream.finish(failed=True)
    # Both plans read their histories, so an interrupted step drops both.
    target.ops.qlih_fe.tags.fill_(5)
    draft.ops.qlih_fe.tags.fill_(5)
    pipeline.reset_history()
    assert target.ops.qlih_fe.tags.eq(-1).all() and draft.ops.qlih_fe.tags.eq(-1).all()
    # Rebinding the caches drops the MTP binding with the group state.
    draft.ops.mtp = None
    with pytest.raises(RuntimeError, match="requires the first bound MTP pass"):
        stream.prime(ctx)


def test_the_pipeline_refuses_more_than_one_draft_selector():
    model = _model([], (3, {}), (7, {"draft": True}))
    with pytest.raises(RuntimeError, match="one independent MTP selector"):
        AicpuPlanPipeline(model.layers, model.drafts)


def _history():
    """One group's QLIH state and the worker it shares with the other groups."""
    worker = EvictionStream(torch.device("cpu"), _REQS, torch.arange(_REQS, dtype=torch.int32), torch.int32)
    tags = torch.zeros(_REQS, 2 * LIM_TOPK, dtype=torch.int32)
    return worker, QlihFeGroup(worker, 2 * LIM_TOPK, tags=tags, host_pages=64)


def test_qlih_refuses_more_query_rows_per_request_than_it_has_routes():
    worker, group = _history()
    selection = {
        "actual_seq_lengths_key": torch.full((_REQS,), 512, dtype=torch.int32),
        "query": torch.zeros(worker.max_query_rows * _REQS + 1, 1, 512),
    }
    with pytest.raises(ValueError, match="QLIH exceeds 4 query rows per request"):
        group.select(None, selection)


def test_a_reserved_projection_serves_only_its_width_and_others_share_the_workers():
    worker, group = _history()
    group.reserve_projection(4)
    group.plan_buffers(_REQS, 4 * _BLOCK)
    assert group.slots.data_ptr() == group.private_slots.data_ptr()
    with pytest.raises(RuntimeError, match="projection width changed after binding"):
        group.plan_buffers(_REQS, 5 * _BLOCK)
    # The groups after the cached ones plan into buffers they share.
    other = QlihFeGroup(worker, 2 * LIM_TOPK, tags=torch.zeros_like(group.tags), host_pages=64)
    other.plan_buffers(_REQS, 4 * _BLOCK)
    assert other.slots.data_ptr() == worker.slot_buffers[4 * _BLOCK].data_ptr()


def test_qlih_cuts_the_group_buffers_to_the_batch_for_both_of_its_passes():
    calls = []
    native = SimpleNamespace(
        hisparse_fused_quant_lightning_indexer_hit=lambda *args: calls.append(args),
        hisparse_post_qlih=lambda *args: calls.append(args),
    )
    worker, group = _history()
    batch = _REQS - 1
    forwarded = (
        "index_weights",
        "query_dequant_scale",
        "index_key_dequant_scale",
        "index_key_cache",
        "actual_seq_lengths_query",
        "num_valid_rows",
        "topk_src_ids",
        "topk_dst_slots",
        "topk_miss_counts",
        "miss_src_ids",
        "miss_dst_slots",
        "miss_counts",
        "source_table",
    )
    selection = {name: object() for name in forwarded}
    selection.update(
        query=torch.zeros(_REQS, 1, 512),
        index_block_table=torch.zeros(_REQS, 4, dtype=torch.int32),
        actual_seq_lengths_key=torch.full((batch,), 512, dtype=torch.int32),
    )
    group.plan_buffers(batch, 4 * _BLOCK)

    group.select(native, selection)

    def view(tensor):
        return tensor.data_ptr(), tuple(tensor.shape)

    lightning, fe = calls
    assert lightning[2] is selection["query"] and lightning[-1] == worker.max_query_rows
    scores = worker.scores[4 * _BLOCK][:batch]
    expected = (group.slots, group.empty[:batch], group.meta[:batch], scores)
    assert [view(t) for t in lightning[9:13]] == [view(t) for t in expected]
    assert fe[1] is lightning[12] and fe[7] is group.tags
    assert fe[-3:] == (group.reserve, group.group_size, group.kv_block_size)
