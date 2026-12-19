# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.v1.core.sched import scheduler as scheduler_module
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.distributed.kv_transfer.kv_connector_utils import (
    create_model_runner_output,
    create_request,
    create_vllm_config,
)
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_interface import register_ascend_kv_cache_specs


def _make_scheduler(
    monkeypatch,
    tmp_path,
    scheduler_cls,
    *,
    has_mamba,
    cache_mode,
    budget,
    role="kv_both",
    speculative_method=None,
    num_speculative_tokens=2,
    eagle_block_drop=True,
    checkpoint_alignment=None,
):
    def finalize_config(**kwargs):
        # Set fixture inputs before VllmConfig resolves connector capabilities
        # and speculative lookahead. Avoid mutating derived config afterwards.
        spec = kwargs["speculative_config"]
        if spec is not None:
            spec.draft_model_config.hf_config.num_nextn_predict_layers = 1
            spec.disable_eagle_block_drop = not eagle_block_drop
        kwargs["model_config"].max_model_len = 128
        scheduler_config = kwargs["scheduler_config"]
        scheduler_config.max_model_len = 128
        scheduler_config.max_num_batched_tokens = budget
        scheduler_config.async_scheduling = scheduler_cls is AsyncScheduler
        cache_config = kwargs["cache_config"]
        cache_config.enable_prefix_caching = not has_mamba or cache_mode == "align"
        cache_config.num_gpu_blocks = 128
        kwargs["kv_transfer_config"] = (
            None if role is None else KVTransferConfig(kv_connector="MooncakeConnector", kv_role=role)
        )
        # Keep BalanceScheduler runtime reporting off the read-only source.
        kwargs["additional_config"] = {
            "runtime_config_path": str(tmp_path / "runtime_config.json"),
            "runtime_report_dir": str(tmp_path / "report"),
            "runtime_config_hot_reload": False,
        }
        return VllmConfig(**kwargs)

    with patch("tests.ut.distributed.kv_transfer.kv_connector_utils.VllmConfig", new=finalize_config):
        config = create_vllm_config(
            max_num_batched_tokens=128,
            block_size=16,
            speculative_method=speculative_method,
            num_speculative_tokens=num_speculative_tokens,
        )
    connector = MagicMock(spec=KVConnectorBase_V1)
    connector.requires_kv_delivery = False
    connector.supports_divergent_local_hybrid_hits = False
    connector.get_num_new_matched_tokens.return_value = (0, False)
    connector.build_connector_meta.return_value = None
    connector.take_events.return_value = ()
    monkeypatch.setattr(scheduler_module.KVConnectorFactory, "create_connector", lambda **kwargs: connector)

    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    groups = [
        KVCacheGroupSpec(
            ["attention"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
        )
    ]
    if has_mamba:
        groups.append(
            KVCacheGroupSpec(
                ["state"],
                LegacyMambaSpec(
                    block_size=16,
                    shapes=((1,),),
                    dtypes=(torch.float32,),
                    mamba_cache_mode=cache_mode,
                    num_prefill_checkpoint_blocks=int(checkpoint_alignment is not None),
                    prefill_checkpoint_alignment=checkpoint_alignment,
                ),
            )
        )
    kv_cache_config = KVCacheConfig(num_blocks=128, kv_cache_tensors=[], kv_cache_groups=groups)
    return scheduler_cls(
        vllm_config=config,
        kv_cache_config=kv_cache_config,
        block_size=16,
        structured_output_manager=StructuredOutputManager(config),
    )


def _prefill_intervals(scheduler, request):
    scheduler.add_request(request)
    intervals: list[tuple[int, int]] = []
    while request.num_computed_tokens < request.num_prompt_tokens:
        start = request.num_computed_tokens
        output = scheduler.schedule()
        count = output.num_scheduled_tokens[request.request_id]
        end = request.num_computed_tokens
        assert 0 < count <= scheduler.max_num_scheduled_tokens
        assert end == start + count <= request.num_prompt_tokens
        assert not intervals or intervals[-1][1] == start
        intervals.append((start, end))
        if end < request.num_prompt_tokens:
            # Non-final prefills sample no token. Retire this CPU-simulated
            # forward before entering the real scheduler's running loop.
            feedback = create_model_runner_output([request])
            feedback.sampled_token_ids = [[]]
            scheduler.update_from_output(output, feedback)
    return intervals


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
@pytest.mark.parametrize("role", [None, "kv_producer", "kv_consumer", "kv_both"])
def test_generic_hybrid_scheduler_keeps_reusable_prefill_boundary(monkeypatch, tmp_path, scheduler_cls, role):
    scheduler = _make_scheduler(
        monkeypatch, tmp_path, scheduler_cls, has_mamba=True, cache_mode="align", budget=32, role=role
    )
    split = Mock(wraps=scheduler._mamba_block_aligned_split)
    monkeypatch.setattr(scheduler, "_mamba_block_aligned_split", split)
    request = create_request(2, num_tokens=49, block_size=16)

    assert _prefill_intervals(scheduler, request) == [(0, 32), (32, 48), (48, 49)]
    assert split.call_count == 3


@pytest.mark.parametrize("checkpoint_alignment, expected", [(None, 32), (1, 33), (64, 32)])
def test_consumer_exports_only_aligned_internal_checkpoints(monkeypatch, tmp_path, checkpoint_alignment, expected):
    scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        Scheduler,
        has_mamba=True,
        cache_mode="align",
        budget=64,
        role="kv_consumer",
        checkpoint_alignment=checkpoint_alignment,
    )
    request = create_request(4, num_tokens=49, block_size=16)
    # After a 16-token hit the final query can include token 49 only if
    # the backend can export the checkpoint at token 48 inside that query.
    assert scheduler._mamba_block_aligned_split(request, 33, num_external_computed_tokens=16) == expected


@pytest.mark.parametrize("external_tokens, expected_width", [(30, 1), (32, 3)])
def test_mtp_consumer_never_advertises_a_clipped_window(monkeypatch, tmp_path, external_tokens, expected_width):
    scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        Scheduler,
        has_mamba=True,
        cache_mode="align",
        budget=32,
        role="kv_consumer",
        speculative_method="mtp",
        num_speculative_tokens=2,
    )
    scheduler.connector.get_num_new_matched_tokens.return_value = (external_tokens, False)
    request = create_request(5, num_tokens=external_tokens + 1, block_size=16)
    scheduler.add_request(request)

    output = scheduler.schedule()

    # A three-row verifier starting at 30 crosses the boundary at 32.
    # Drop its padding altogether, retaining both draft rows on an aligned hit.
    assert output.num_scheduled_tokens[request.request_id] == expected_width
    assert len(output.scheduled_spec_decode_tokens.get(request.request_id, [])) == expected_width - 1


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
def test_generic_hybrid_scheduler_keeps_chunks_without_an_alignment_stop(monkeypatch, tmp_path, scheduler_cls):
    scheduler = _make_scheduler(monkeypatch, tmp_path, scheduler_cls, has_mamba=True, cache_mode="align", budget=4)
    split = Mock(wraps=scheduler._mamba_block_aligned_split)
    monkeypatch.setattr(scheduler, "_mamba_block_aligned_split", split)
    request = create_request(3, num_tokens=49, block_size=16)

    intervals = _prefill_intervals(scheduler, request)

    assert [end - start for start, end in intervals] == [4] * 12 + [1]
    assert intervals[1] == (4, 8)
    assert split.call_count == len(intervals)


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
@pytest.mark.parametrize("role", ["kv_consumer", "kv_both"])
@pytest.mark.parametrize("num_speculative_tokens", [1, 2, 4])
@pytest.mark.parametrize("eagle_block_drop", [False, True])
@pytest.mark.parametrize("budget", [16, 32])
def test_single_module_mtp_consumer_prefill_keeps_checkpoints_and_progress(
    monkeypatch, tmp_path, scheduler_cls, role, num_speculative_tokens, eagle_block_drop, budget
):
    scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        scheduler_cls,
        has_mamba=True,
        cache_mode="align",
        budget=budget,
        role=role,
        speculative_method="mtp",
        num_speculative_tokens=num_speculative_tokens,
        eagle_block_drop=eagle_block_drop,
    )
    assert scheduler.num_prefill_lookahead == 1
    split = Mock(wraps=scheduler._mamba_block_aligned_split)
    monkeypatch.setattr(scheduler, "_mamba_block_aligned_split", split)
    request = create_request(401, num_tokens=49, block_size=16)

    intervals = _prefill_intervals(scheduler, request)

    assert intervals[-1][1] == 49
    assert split.call_count == len(intervals)
    assert all(end % 16 == 0 for _, end in intervals[:-1])
    # Without block drop, the final full checkpoint must be materialized.
    if not eagle_block_drop:
        assert intervals[-2][1] == 48
    assert all(49 - end >= 1 for _, end in intervals[:-1])


@pytest.mark.parametrize(
    "drafts, threshold, prompt_len, has_mamba, cache_mode, shared, boundary, expected",
    [
        (k, limit, length, True, "align", False, 0, 1 if limit == k else k + 1)
        for k in (1, 2, 3, 4, 8)
        for limit in (0, k, k + 1)
        for length in (29, 30, 31, 32, 33, 36)
    ]
    + [
        pytest.param(3, 0, 32, False, "none", False, 0, 4, id="attention-only"),
        pytest.param(3, 0, 32, True, "none", False, 0, 4, id="prefix-cache-disabled"),
        pytest.param(3, 0, 32, True, "align", True, 32, 1, id="mandatory-prompt-checkpoint"),
        pytest.param(3, 0, 32, True, "align", True, 16, 4, id="earlier-checkpoint"),
        pytest.param(3, 0, 32, True, "align", False, 32, 4, id="checkpoint-disabled"),
    ],
)
def test_cached_final_token_preserves_full_draft_width(
    monkeypatch, tmp_path, drafts, threshold, prompt_len, has_mamba, cache_mode, shared, boundary, expected
):
    from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

    scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        RecomputeScheduler,
        has_mamba=has_mamba,
        cache_mode=cache_mode,
        budget=32,
        role="kv_consumer",
        speculative_method="mtp",
        num_speculative_tokens=drafts,
    )
    if boundary:
        local_hit = scheduler._get_local_prefix_cache_hit

        def lookup(request, max_cache_hit_length):
            blocks, count, _, diverged = local_hit(request, max_cache_hit_length)
            return blocks, count, boundary, diverged

        monkeypatch.setattr(scheduler, "_get_local_prefix_cache_hit", lookup)
        monkeypatch.setattr(scheduler, "mamba_shared_prefix_checkpoint", shared)
    if not has_mamba or cache_mode != "align":
        monkeypatch.setattr(scheduler, "_mamba_block_aligned_split", Mock(side_effect=AssertionError))
    scheduler.scheduler_config.long_prefill_token_threshold = threshold
    # Use the generic fixture connector, without a Mooncake-specific type.
    scheduler.connector.get_num_new_matched_tokens.return_value = (prompt_len - 1, False)
    request = create_request(5, num_tokens=prompt_len, block_size=16)
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens[request.request_id] == expected
    assert output.scheduled_spec_decode_tokens.get(request.request_id, []) == [-1] * (expected - 1)


def test_copy_scheduler_requires_ready_decode(monkeypatch):
    from types import SimpleNamespace

    from vllm_ascend.core.copy_scheduler import AscendCopyScheduler, AsyncScheduler

    monkeypatch.setattr(AsyncScheduler, "_mamba_block_aligned_split", lambda self, req, count, *args: count)
    scheduler = object.__new__(AscendCopyScheduler)
    scheduler.kv_cache_manager = SimpleNamespace()
    scheduler._give_decode_turn = True
    scheduler._ready_decodes = 0
    scheduler._hold_continuations = False
    scheduler.num_spec_tokens = 3
    scheduler.mamba_has_prefill_checkpoint_blocks = False
    prompt = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=2048)
    decode = SimpleNamespace(num_computed_tokens=2048, num_prompt_tokens=2048)
    split = scheduler._mamba_block_aligned_split
    assert split(prompt, 768, 1280) == 768
    assert split(decode, 4) == 4
    assert split(prompt, 768, 1280) == 0
    assert scheduler._deferred_admission
    assert split(prompt, 768, 1280, 1) == 768


@pytest.mark.parametrize("pending, expected", [(True, [0, 896]), (False, [896, 896])])
def test_copy_scheduler_short_tail_waits_at_most_one_verification(monkeypatch, pending, expected):
    from types import SimpleNamespace as NS

    from vllm_ascend.core.copy_scheduler import AscendCopyScheduler, AsyncScheduler

    scheduler = object.__new__(AscendCopyScheduler)
    scheduler.kv_cache_manager = NS(coordinator=NS(single_type_managers=[]))
    scheduler.connector = None
    scheduler.num_spec_tokens = 3
    scheduler.mamba_has_prefill_checkpoint_blocks = True
    scheduler.mamba_partial_cache_hit = True
    scheduler.cache_config = NS(block_size=1152)
    scheduler.current_step = 5
    scheduler.waiting = [object()]
    decode = NS(
        num_computed_tokens=8192,
        num_prompt_tokens=8192,
        num_output_placeholders=0,
        num_tokens_with_spec=8196 if pending else 8192,
        next_decode_eligible_step=6,
        max_tokens=3,
        num_output_tokens=1,
    )
    scheduler.running = [decode] * 4
    tail = NS(num_computed_tokens=7296, num_prompt_tokens=8192, has_encoder_inputs=False)
    counts = []

    def run_step(self):
        split = self._mamba_block_aligned_split
        assert split(tail, 896) == 896  # no decode seen yet
        assert split(decode, 4) == 4
        assert split(tail, 896, 0, 128) == 896
        tail.has_encoder_inputs = True
        assert split(tail, 896) == 896
        tail.has_encoder_inputs = False
        counts.append(split(tail, 896))
        return NS(num_scheduled_tokens={"decode": 4})

    monkeypatch.setattr(AsyncScheduler, "schedule", run_step)
    monkeypatch.setattr(AsyncScheduler, "_mamba_block_aligned_split", lambda self, req, count, *args: count)
    scheduler.schedule()
    scheduler.schedule()
    assert counts == expected


@pytest.mark.parametrize(
    "start,end,target,col,unit",
    [(6144, 7000, 6912, 4, 128), (7168, 8000, 7936, 5, 128), (6272, 7000, 6976, 5, 64), (7168, 8000, 7936, 5, 64)],
)
@pytest.mark.parametrize("abort", [True, False])
def test_copy_scheduler_reserves_distinct_tail_pages(monkeypatch, start, end, target, col, unit, abort):
    from types import SimpleNamespace as NS

    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    from vllm_ascend.core.copy_scheduler import AscendCopyScheduler, AsyncScheduler

    def manager():
        m = object.__new__(MambaManager)
        m.block_size = 1024
        m.cache_hit_alignment_tokens = unit
        m.has_prefill_checkpoint_blocks = True
        m._checkpoints = {}
        m.req_to_blocks = {"r": [NS(is_null=True) for _ in range(col + 1)] + [NS(is_null=False)]}
        m.block_pool = NS(get_new_blocks=Mock(side_effect=lambda n: [object()]))
        m.allocate_new_blocks = Mock(return_value=[])
        m.get_num_blocks_to_allocate = Mock(return_value=1)
        return m

    groups = [manager(), manager()]
    originals = [(m.allocate_new_blocks, m.get_num_blocks_to_allocate, m.req_to_blocks["r"][-1]) for m in groups]
    scheduler = object.__new__(AscendCopyScheduler)
    scheduler.kv_cache_manager = NS(coordinator=NS(single_type_managers=groups))
    scheduler.connector = None
    scheduler.num_spec_tokens = 0
    scheduler.mamba_has_prefill_checkpoint_blocks = scheduler.mamba_partial_cache_hit = True
    scheduler.cache_config = NS(block_size=1024, enable_prefix_caching=True)
    scheduler.hash_block_size = unit
    scheduler.mamba_prefill_checkpoint_alignment = 64
    scheduler.use_eagle_block_drop = False
    scheduler.num_hash_lookahead_tokens = 0
    req = NS(
        request_id="r",
        num_computed_tokens=0,
        num_tokens=end,
        num_prompt_tokens=end,
        shared_prefix_boundary=0,
        num_preemptions=0,
    )

    def step(self):
        assert self._mamba_block_aligned_split(req, end - start, start) == end - start
        for m in groups:
            assert m.get_num_blocks_to_allocate("r") == 2
            assert m.get_num_blocks_to_allocate("other") == 1
            if not abort:
                m.allocate_new_blocks("r", end, end)
        return NS(num_scheduled_tokens={} if abort else {"r": end - start})

    monkeypatch.setattr(AsyncScheduler, "schedule", step)
    monkeypatch.setattr(AsyncScheduler, "_mamba_block_aligned_split", lambda *args: target - start)
    out = scheduler.schedule()
    for m, (alloc, count, restore) in zip(groups, originals):
        assert m.allocate_new_blocks is alloc and m.get_num_blocks_to_allocate is count
        assert m.req_to_blocks["r"][-1] is restore
        if abort:
            m.block_pool.get_new_blocks.assert_not_called()
            assert not out._ascend_tail_checkpoints and not m._checkpoints
        else:
            assert out._ascend_tail_checkpoints["r"] == (start, end, target, col)
            assert m._checkpoints["r"] == (target, col)
            m.block_pool.get_new_blocks.assert_called_once_with(1)
    if not abort:
        assert groups[0].req_to_blocks["r"][col] is not groups[1].req_to_blocks["r"][col]


@pytest.mark.parametrize(
    "size, remaining, expected", [(1, 1, [768, 768]), (2, 1, [0, 768]), (4, 2, [0, 768]), (4, 25, [0, 768])]
)
def test_cached_admission_defers_at_most_one_non_spec_turn(monkeypatch, size, remaining, expected):
    from types import SimpleNamespace as NS

    from vllm_ascend.core.copy_scheduler import AscendCopyScheduler, AsyncScheduler

    scheduler = object.__new__(AscendCopyScheduler)
    scheduler.kv_cache_manager = NS(coordinator=NS(single_type_managers=[]))
    scheduler.num_spec_tokens = 0
    scheduler.connector = None
    scheduler.mamba_has_prefill_checkpoint_blocks = True
    scheduler.mamba_partial_cache_hit = True
    scheduler.waiting = [object()]
    cached = NS(num_computed_tokens=0, num_prompt_tokens=1792, num_tokens=1792)
    decode = NS(num_computed_tokens=1792, num_prompt_tokens=1792, max_tokens=remaining, num_output_tokens=0)
    seen = []

    def run_step(self):
        split = self._mamba_block_aligned_split
        assert split(cached, 768, 1024) == 768
        assert split(decode, 1) == 1
        assert split(cached, 768, 1024, 128) == 768
        seen.append(split(cached, 768, 1024))
        return NS(num_scheduled_tokens={str(i): (768 if i == 0 else 1) for i in range(size)})

    monkeypatch.setattr(AsyncScheduler, "schedule", run_step)
    monkeypatch.setattr(AsyncScheduler, "_mamba_block_aligned_split", lambda self, req, count, *args: count)
    for _ in range(3):
        scheduler.schedule()
    assert seen == [768, *expected]


@pytest.mark.parametrize(
    "rows, tail, deferred",
    [
        ([740, 740], 740, True),
        ([812, 812], 812, True),
        ([740, 740], 568, False),
        ([740, 740, 1], 568, True),
        ([1240], 1240, False),
        ([1240, 1240], 1240, False),
        ([740, 1, 1], 1400, False),
    ],
)
def test_preserve_batched_prefill_graph(monkeypatch, rows, tail, deferred):
    from types import SimpleNamespace as NS

    from vllm_ascend.core.copy_scheduler import AscendCopyScheduler, AsyncScheduler

    monkeypatch.setenv("VLLM_ASCEND_GDN_BATCH_GRAPH", "1")
    scheduler = object.__new__(AscendCopyScheduler)
    manager = NS(coordinator=NS(single_type_managers=[]), allocate_slots=Mock(return_value=[]))
    scheduler.kv_cache_manager = manager
    scheduler.num_spec_tokens = 0
    scheduler.connector = None
    scheduler.mamba_has_prefill_checkpoint_blocks = True
    scheduler.mamba_partial_cache_hit = True
    scheduler.waiting = [object()]
    scheduler.running = []
    mode = NS(has_piecewise_cudagraphs=lambda: True)
    scheduler.vllm_config = NS(
        parallel_config=NS(data_parallel_size=1),
        compilation_config=NS(cudagraph_mode=mode, prefill_cudagraph_capture_token_sizes=[2048, 1024]),
    )
    req = NS(
        num_computed_tokens=0,
        num_prompt_tokens=6272 + tail,
        num_tokens=6272 + tail,
        num_preemptions=0,
        has_encoder_inputs=False,
    )

    def run_step(self):
        split = self._mamba_block_aligned_split
        assert split(req, tail, 6272) == tail
        for count in rows:
            assert self.kv_cache_manager.allocate_slots(req, count) == []
        assert split(req, tail, 6272) == (0 if deferred else tail)
        assert split(req, tail, 6272, 1) == tail
        return NS(num_scheduled_tokens={})

    monkeypatch.setattr(AsyncScheduler, "schedule", run_step)
    monkeypatch.setattr(AsyncScheduler, "_mamba_block_aligned_split", lambda self, req, count, *args: count)
    scheduler.schedule()
    assert scheduler.kv_cache_manager is manager
    scheduler.schedule()
    assert manager.allocate_slots.call_count == 2 * len(rows)
    monkeypatch.delenv("VLLM_ASCEND_GDN_BATCH_GRAPH")
    assert scheduler._prefill_capacity() == 0
    monkeypatch.setenv("VLLM_ASCEND_GDN_BATCH_GRAPH", "0")
    assert scheduler._prefill_capacity() == 0


def test_graph_budget_ignores_failed_allocations():
    from vllm_ascend.core.copy_scheduler import _GraphBatch

    manager = Mock()
    manager.allocate_slots.side_effect = [[], None, []]
    batch = _GraphBatch(manager, 2048)
    request = object()
    assert batch.allocate_slots(request, 740) == []
    assert batch.allocate_slots(request, 740) is None
    assert not batch.would_leave_graph(740)
    assert batch.allocate_slots(request, 740) == []
    assert batch.would_leave_graph(740)


@pytest.mark.parametrize(
    "emitted, pending, other, expected",
    [(1, 0, False, [0, 740]), (0, 1, False, [0, 740]), (0, 0, False, [740, 740]), (1, 0, True, [740, 740])],
)
def test_final_decode_graph_turn(monkeypatch, emitted, pending, other, expected):
    from types import SimpleNamespace as NS

    from vllm_ascend.core.copy_scheduler import AscendCopyScheduler, AsyncScheduler

    s = object.__new__(AscendCopyScheduler)
    s.kv_cache_manager = NS(coordinator=NS(single_type_managers=[]))
    s.num_spec_tokens = 0
    s.connector = None
    s.mamba_has_prefill_checkpoint_blocks = s.mamba_partial_cache_hit = True
    s._prefill_capacity = lambda: 3584
    req = NS(
        num_computed_tokens=0, num_prompt_tokens=7012, num_tokens=7012, num_preemptions=0, has_encoder_inputs=False
    )
    dec = NS(
        num_computed_tokens=7012,
        num_prompt_tokens=7012,
        num_output_tokens=emitted,
        num_output_placeholders=pending,
        max_tokens=2,
    )
    s.running = [dec]
    if other:
        s.running.append(NS(num_computed_tokens=0, num_prompt_tokens=100))
    s.waiting = [req]
    seen = []

    def step(self):
        split = self._mamba_block_aligned_split
        assert split(req, 740, 6272) == 740
        assert split(dec, 1) == 1
        assert split(req, 740, 6272, 1) == 740
        seen.append(split(req, 740, 6272))
        return NS(num_scheduled_tokens={"decode": 1})

    monkeypatch.setattr(AsyncScheduler, "schedule", step)
    monkeypatch.setattr(AsyncScheduler, "_mamba_block_aligned_split", lambda self, req, count, *args: count)
    s.schedule()
    s.schedule()
    assert seen == expected
