#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Regression tests for Mamba state slot restoration during preempt offload (#28867)."""
import time
from types import SimpleNamespace

import pytest
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.request import RequestStatus

import tests.ut.core.test_mamba_split_scheduler as split
from tests.ut.distributed.kv_transfer.kv_connector_utils import (
    create_model_runner_output,
    create_request,
)
from tests.ut.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload import (
    test_preempt_offload_connector as po,
)
from vllm_ascend.core.recompute_scheduler import (
    AsyncRecomputeScheduler,
    RecomputeScheduler,
)


def _out(reqs, toks_list):
    res = create_model_runner_output(reqs)
    res.sampled_token_ids = [list(t) for t in toks_list]
    return res


def _group_block_size(group) -> int:
    bs = getattr(group, "block_size", None)
    if bs is not None:
        return bs
    return group.kv_cache_spec.block_size


def _set_group_block_size(group, block_size: int) -> None:
    if hasattr(group, "block_size"):
        group.block_size = block_size
    else:
        group.kv_cache_spec.block_size = block_size


def _make_hybrid_sched(monkeypatch, tmp_path, cls, num_blocks=128, k=3):
    orig_spec = split.LegacyMambaSpec
    orig_kv_cfg = split.KVCacheConfig

    def spec(**kw):
        kw.update(block_size=128, num_speculative_blocks=k)
        return orig_spec(**kw)

    def kv_cfg(**kw):
        kw["num_blocks"] = num_blocks
        return orig_kv_cfg(**kw)

    def make(**kw):
        kw["block_size"] = 128
        return cls(**kw)

    if hasattr(cls, "_mamba_block_aligned_split"):
        make._mamba_block_aligned_split = cls._mamba_block_aligned_split
    monkeypatch.setattr(split, "LegacyMambaSpec", spec)
    monkeypatch.setattr(split, "KVCacheConfig", kv_cfg)
    sched = split._make_scheduler(
        monkeypatch,
        tmp_path,
        make,
        has_mamba=True,
        cache_mode="none",
        budget=128,
        role="kv_consumer",
        speculative_method="mtp",
        num_speculative_tokens=k,
    )
    sched.connector.has_pending_block_frees.return_value = False
    return sched


def _install_capturing_hook(sched):
    seen = []

    def hook(
        request,
        block_ids,
        num_computed_tokens,
        *,
        mamba_accepted_tokens=None,
        num_inflight_spec_tokens=None,
    ):
        seen.append(
            {
                "req_id": request.request_id,
                "num_computed_tokens": num_computed_tokens,
                "placeholders": request.num_output_placeholders,
                "mamba_blocks": list(block_ids[1]),
                "mamba_accepted_tokens": mamba_accepted_tokens,
                "num_inflight_spec_tokens": num_inflight_spec_tokens,
            }
        )
        return True

    sched.connector.update_state_before_preempt = hook
    sched._track_mamba_preempt_state = sched._should_track_mamba_preempt_state()
    return seen


def _run_restore(rec, num_tokens, *, mamba_block_size=None, has_conv=True, with_attn=False):
    ps = po._make_ready_mamba_scheduler()
    st = ps._preempted_req_states["req-1"]
    st.num_computed_tokens = rec["num_computed_tokens"]
    st.mamba_accepted_tokens = rec["mamba_accepted_tokens"]
    st.num_inflight_spec_tokens = rec["num_inflight_spec_tokens"]
    if mamba_block_size is not None:
        _set_group_block_size(ps.cpu_kv_cache_config.kv_cache_groups[0], mamba_block_size)
    ps._group_has_mamba_conv = [has_conv]
    if with_attn:
        mamba_group = ps.cpu_kv_cache_config.kv_cache_groups[0]
        attn_group = (
            po._make_group(block_size=16)
            if hasattr(po, "_make_group")
            else SimpleNamespace(
                kv_cache_spec=SimpleNamespace(block_size=16, dcp_sharded=False),
                block_size=16,
                dcp_sharded=False,
                manager_cls=object,
            )
        )
        ps.cpu_kv_cache_config.kv_cache_groups = [
            attn_group,
            mamba_group,
        ]
        ps._group_is_mamba = [False, True]
        ps._group_has_mamba_conv = [False, has_conv]
        ps._group_is_sliding_window = [False, False]
        st.cpu_block_ids = ([201, 202], list(st.cpu_block_ids[0]))
        ps._gpu_block_pool.blocks[51] = SimpleNamespace(block_id=51)
        ps._gpu_block_pool.blocks[52] = SimpleNamespace(block_id=52)
        gpu_groups = ([51, 52], [50, 51, 52, 53])
    else:
        gpu_groups = ([50, 51, 52, 53],)

    ok = ps._prepare_preempt_load_after_alloc(
        SimpleNamespace(request_id="req-1", num_tokens=num_tokens),
        gpu_groups,
        num_external_tokens=rec["num_computed_tokens"],
    )
    assert ok
    conv = [
        (x.cpu_block_id, x.gpu_block_id, x.source_offset)
        for x in (st.load_mamba_conv_meta or [])
    ]
    size = _group_block_size(ps.cpu_kv_cache_config.kv_cache_groups[-1])
    return st.load_transfer_meta.cpu_block_ids, st.load_transfer_meta.gpu_block_ids, conv, size


@pytest.mark.parametrize("timing", ["sync_done", "async_inflight", "async_done"])
@pytest.mark.parametrize("accepted", range(4))
def test_matrix_0_to_3_all_timings(monkeypatch, tmp_path, timing, accepted):
    cls = RecomputeScheduler if timing == "sync_done" else AsyncRecomputeScheduler
    sched = _make_hybrid_sched(monkeypatch, tmp_path, cls)
    seen = _install_capturing_hook(sched)

    req = create_request(1, num_tokens=20, block_size=16)
    rid = req.request_id
    sched.add_request(req)
    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))

    drafts = [1001, 1002, 1003]
    sched.update_draft_token_ids(DraftTokenIds([rid], [drafts.copy()]))
    o2 = sched.schedule()
    sampled = drafts[:accepted] + [1009]
    if timing == "async_inflight":
        sched._preempt_or_recompute(req, time.monotonic())
        sched.update_from_output(o2, _out([req], [sampled]))
    else:
        sched.update_from_output(o2, _out([req], [sampled]))
        sched._preempt_or_recompute(req, time.monotonic())

    assert len(seen) == 1
    cpu_ids, gpu_ids, conv, size = _run_restore(seen[0], req.num_tokens)
    expected_shift = min(accepted, (req.num_tokens - 1) % size)
    assert (cpu_ids, gpu_ids, conv) == ([101 + accepted], [50], [(101, 50, expected_shift)])


@pytest.mark.parametrize("timing", ["sync_done", "async_inflight", "async_done"])
@pytest.mark.parametrize("num_drafts,accepted", [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)])
def test_partial_and_zero_drafts(monkeypatch, tmp_path, timing, num_drafts, accepted):
    cls = RecomputeScheduler if timing == "sync_done" else AsyncRecomputeScheduler
    sched = _make_hybrid_sched(monkeypatch, tmp_path, cls, k=3)
    seen = _install_capturing_hook(sched)

    req = create_request(1, num_tokens=20, block_size=16)
    rid = req.request_id
    sched.add_request(req)
    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))

    drafts = [1001 + i for i in range(num_drafts)]
    if drafts:
        sched.update_draft_token_ids(DraftTokenIds([rid], [drafts.copy()]))
    o2 = sched.schedule()
    sampled = drafts[:accepted] + [1009]
    if timing == "async_inflight":
        sched._preempt_or_recompute(req, time.monotonic())
        sched.update_from_output(o2, _out([req], [sampled]))
    else:
        sched.update_from_output(o2, _out([req], [sampled]))
        sched._preempt_or_recompute(req, time.monotonic())

    assert len(seen) == 1
    cpu_ids, gpu_ids, conv, size = _run_restore(seen[0], req.num_tokens)
    expected_shift = min(accepted, (req.num_tokens - 1) % size)
    assert (cpu_ids, gpu_ids, conv) == ([101 + accepted], [50], [(101, 50, expected_shift)])


@pytest.mark.parametrize("cls", [RecomputeScheduler, AsyncRecomputeScheduler])
def test_consecutive_rounds_different_acceptance(monkeypatch, tmp_path, cls):
    sched = _make_hybrid_sched(monkeypatch, tmp_path, cls, k=3)
    seen = _install_capturing_hook(sched)

    req = create_request(1, num_tokens=20, block_size=16)
    rid = req.request_id
    sched.add_request(req)
    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))

    sched.update_draft_token_ids(DraftTokenIds([rid], [[1001, 1002, 1003]]))
    o2 = sched.schedule()
    sched.update_from_output(o2, _out([req], [[1001, 1002, 1009]]))

    sched.update_draft_token_ids(DraftTokenIds([rid], [[1011, 1012, 1013]]))
    o3 = sched.schedule()
    sched.update_from_output(o3, _out([req], [[1019]]))

    sched._preempt_or_recompute(req, time.monotonic())
    assert seen[0]["mamba_accepted_tokens"] == 0
    cpu_ids, gpu_ids, conv, _ = _run_restore(seen[0], req.num_tokens)
    assert (cpu_ids, gpu_ids, conv) == ([101], [50], [(101, 50, 0)])


@pytest.mark.parametrize(
    "committed_len,accepted,expected_offset",
    [
        (15, 2, 2),
        (16, 2, 0),
        (17, 2, 1),
        (17, 0, 0),
    ],
)
def test_conv_block_boundary(committed_len, accepted, expected_offset):
    rec = {
        "num_computed_tokens": committed_len,
        "mamba_accepted_tokens": accepted,
        "num_inflight_spec_tokens": None,
    }
    cpu_ids, gpu_ids, conv, _ = _run_restore(
        rec, num_tokens=committed_len + 1, mamba_block_size=16, has_conv=True
    )
    assert cpu_ids == [101 + accepted]
    assert gpu_ids == [50]
    assert conv == [(101, 50, expected_offset)]


def test_ordinary_attention_group_and_no_conv_mamba():
    rec = {
        "num_computed_tokens": 22,
        "mamba_accepted_tokens": 1,
        "num_inflight_spec_tokens": None,
    }
    cpu_ids, gpu_ids, conv, _ = _run_restore(
        rec, num_tokens=23, mamba_block_size=16, has_conv=False, with_attn=True
    )
    assert cpu_ids == [201, 202, 102]
    assert gpu_ids == [51, 52, 50]
    assert conv == []


def test_cleanup_on_finish_cancel_and_stale_output(monkeypatch, tmp_path):
    sched = _make_hybrid_sched(monkeypatch, tmp_path, AsyncRecomputeScheduler, k=3)
    _install_capturing_hook(sched)

    req = create_request(1, num_tokens=20, block_size=16)
    rid = req.request_id
    sched.add_request(req)
    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))

    sched.update_draft_token_ids(DraftTokenIds([rid], [[1001, 1002, 1003]]))
    o2 = sched.schedule()
    sched.update_from_output(o2, _out([req], [[1001, 1002, 1009]]))
    assert sched._last_mamba_accepted_tokens[rid] == 2

    sched.update_draft_token_ids(DraftTokenIds([rid], [[1011, 1012, 1013]]))
    o3 = sched.schedule()
    super(RecomputeScheduler, sched)._preempt_request(req, time.monotonic(), drop_stale_output=True)
    sched.update_from_output(o3, _out([req], [[1019]]))
    assert sched._last_mamba_accepted_tokens.get(rid) == 2

    monkeypatch.setattr(sched, "_connector_finished", lambda req: (False, None))
    sched.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
    assert rid not in sched._last_mamba_accepted_tokens
    assert rid not in sched._inflight_spec_draft_counts


@pytest.mark.parametrize("cls", [RecomputeScheduler, AsyncRecomputeScheduler])
def test_natural_schedule_preemption_restores_correct_slot(monkeypatch, tmp_path, cls):
    sched = _make_hybrid_sched(monkeypatch, tmp_path, cls, num_blocks=13, k=3)
    seen = _install_capturing_hook(sched)

    req_a = create_request(1, num_tokens=25, block_size=16)
    req_b = create_request(2, num_tokens=20, block_size=16)
    sched.add_request(req_a)
    sched.add_request(req_b)

    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req_a, req_b], [[1000], [2000]]))

    sched.update_draft_token_ids(
        DraftTokenIds(
            [req_a.request_id, req_b.request_id],
            [[1001, 1002, 1003], [2001, 2002, 2003]],
        )
    )
    o2 = sched.schedule()
    sched.update_from_output(
        o2, _out([req_a, req_b], [[1001, 1009], [2001, 2002, 2009]])
    )

    sched.update_draft_token_ids(
        DraftTokenIds(
            [req_a.request_id, req_b.request_id],
            [[1011, 1012, 1013], [2011, 2012, 2013]],
        )
    )
    sched.schedule()
    assert len(seen) == 1
    assert seen[0]["req_id"] == req_b.request_id
    assert seen[0]["mamba_accepted_tokens"] == 2
    cpu_ids, gpu_ids, conv, size = _run_restore(seen[0], req_b.num_tokens)
    expected_shift = min(2, (req_b.num_tokens - 1) % size)
    assert (cpu_ids, gpu_ids, conv) == ([103], [50], [(101, 50, expected_shift)])


@pytest.mark.parametrize("kind", ["single_str", "list", "none_all", "one_shot_iter"])
def test_finish_requests_input_variants(monkeypatch, tmp_path, kind):
    sched = _make_hybrid_sched(monkeypatch, tmp_path, AsyncRecomputeScheduler, k=3)
    _install_capturing_hook(sched)
    monkeypatch.setattr(sched, "_connector_finished", lambda req: (False, None))

    r1 = create_request(1, num_tokens=20, block_size=16)
    r2 = create_request(2, num_tokens=20, block_size=16)
    sched.add_request(r1)
    sched.add_request(r2)
    o1 = sched.schedule()
    sched.update_from_output(o1, _out([r1, r2], [[1000], [2000]]))
    sched.update_draft_token_ids(
        DraftTokenIds([r1.request_id, r2.request_id], [[1001, 1002, 1003], [2001, 2002, 2003]])
    )
    o2 = sched.schedule()
    sched.update_from_output(o2, _out([r1, r2], [[1001, 1009], [2001, 2002, 2009]]))
    assert sched._last_mamba_accepted_tokens[r1.request_id] == 1
    assert sched._last_mamba_accepted_tokens[r2.request_id] == 2

    if kind == "single_str":
        sched.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
        assert r1.request_id not in sched._last_mamba_accepted_tokens
        assert r2.request_id in sched._last_mamba_accepted_tokens
    elif kind == "list":
        sched.finish_requests([r1.request_id, r2.request_id], RequestStatus.FINISHED_ABORTED)
        assert r1.request_id not in sched._last_mamba_accepted_tokens
        assert r2.request_id not in sched._last_mamba_accepted_tokens
    elif kind == "none_all":
        sched.finish_requests(None, RequestStatus.FINISHED_ABORTED)
        assert not sched._last_mamba_accepted_tokens
        assert not sched._inflight_spec_draft_counts
    else:
        sched.finish_requests(iter([r1.request_id, r2.request_id]), RequestStatus.FINISHED_ABORTED)
        assert r1.request_id not in sched._last_mamba_accepted_tokens
        assert r2.request_id not in sched._last_mamba_accepted_tokens


def test_mamba_tracking_disabled_without_mamba(monkeypatch, tmp_path):
    sched = split._make_scheduler(
        monkeypatch,
        tmp_path,
        RecomputeScheduler,
        has_mamba=False,
        cache_mode="none",
        budget=128,
        role="kv_consumer",
        speculative_method="mtp",
        num_speculative_tokens=3,
    )
    assert sched._track_mamba_preempt_state is False
    req = create_request(1, num_tokens=20, block_size=16)
    sched.add_request(req)
    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))
    assert not sched._last_mamba_accepted_tokens
    assert not sched._inflight_spec_draft_counts


@pytest.mark.parametrize(
    "accepted_arg,inflight_arg,expected_cpu",
    [
        (0, None, [101]),
        (2, None, [103]),
        (None, 0, [101]),
        (None, 1, [102]),
    ],
)
def test_real_connector_forwarding_chain(monkeypatch, tmp_path, accepted_arg, inflight_arg, expected_cpu):
    from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
    from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.preempt_offload_connector import (
        PreemptOffloadConnectorV1,
    )

    legacy_calls = []
    partial_sig_calls = []

    class LegacyThreeArgConnector:
        def update_state_before_preempt(self, request, block_ids, num_computed_tokens):
            legacy_calls.append((request.request_id, num_computed_tokens))
            return False

    class PartialOneExtraArgConnector:
        def update_state_before_preempt(self, request, block_ids, num_computed_tokens, *, mamba_accepted_tokens=None):
            partial_sig_calls.append((request.request_id, num_computed_tokens, mamba_accepted_tokens))
            return False

    ps = po._make_ready_mamba_scheduler()
    created_args = []

    def fake_create_preempt_state(
        req_id,
        block_ids_by_group,
        num_computed_tokens,
        *,
        mamba_accepted_tokens=None,
        num_inflight_spec_tokens=None,
    ):
        created_args.append((req_id, num_computed_tokens, mamba_accepted_tokens, num_inflight_spec_tokens))
        st = ps._preempted_req_states["req-1"]
        st.num_computed_tokens = num_computed_tokens
        st.mamba_accepted_tokens = mamba_accepted_tokens
        st.num_inflight_spec_tokens = num_inflight_spec_tokens
        return True

    ps._preempted_req_states["req-1"].req_id = "req-1"
    # Remove req-1 briefly so update_state_before_preempt invokes _create_preempt_state
    saved_st = ps._preempted_req_states.pop("req-1")

    def fake_create_and_store(
        req_id,
        block_ids_by_group,
        num_computed_tokens,
        *,
        mamba_accepted_tokens=None,
        num_inflight_spec_tokens=None,
    ):
        ps._preempted_req_states[req_id] = saved_st
        return fake_create_preempt_state(
            req_id,
            block_ids_by_group,
            num_computed_tokens,
            mamba_accepted_tokens=mamba_accepted_tokens,
            num_inflight_spec_tokens=num_inflight_spec_tokens,
        )

    monkeypatch.setattr(ps, "_create_preempt_state", fake_create_and_store)

    po_conn = PreemptOffloadConnectorV1.__new__(PreemptOffloadConnectorV1)
    po_conn.scheduler_manager = ps

    multi = AscendMultiConnector.__new__(AscendMultiConnector)
    multi._connectors = [LegacyThreeArgConnector(), PartialOneExtraArgConnector(), po_conn]

    req = SimpleNamespace(request_id="req-1", num_tokens=22 if inflight_arg == 0 else 23)
    computed = 21 if inflight_arg == 0 else 22
    ok = multi.update_state_before_preempt(
        req,
        ([50, 51, 52, 53],),
        computed,
        mamba_accepted_tokens=accepted_arg,
        num_inflight_spec_tokens=inflight_arg,
    )
    assert ok is True
    assert legacy_calls == [("req-1", computed)]
    assert partial_sig_calls == [("req-1", computed, None)]
    assert created_args == [("req-1", computed, accepted_arg, inflight_arg)]

    restored = ps._prepare_preempt_load_after_alloc(
        req,
        ([50, 51, 52, 53],),
        num_external_tokens=computed,
    )
    assert restored is True
    assert ps._preempted_req_states["req-1"].load_transfer_meta.cpu_block_ids == expected_cpu


def test_mamba_tracking_disabled_without_preempt_hook(monkeypatch, tmp_path):
    from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector

    sched = _make_hybrid_sched(monkeypatch, tmp_path, RecomputeScheduler)
    # Default mock connector has spec=KVConnectorBase_V1 without update_state_before_preempt.
    assert sched._track_mamba_preempt_state is False

    # AscendMultiConnector with no sub-connector supporting update_state_before_preempt.
    multi = AscendMultiConnector.__new__(AscendMultiConnector)
    multi._connectors = [SimpleNamespace()]
    sched.connector = multi
    assert sched._should_track_mamba_preempt_state() is False

    # Adding a sub-connector with update_state_before_preempt enables tracking.
    multi._connectors = [SimpleNamespace(), SimpleNamespace(update_state_before_preempt=lambda *a, **kw: False)]
    assert sched._should_track_mamba_preempt_state() is True


def test_stale_output_dropped_while_readmitted_running(monkeypatch, tmp_path):
    sched = _make_hybrid_sched(monkeypatch, tmp_path, AsyncRecomputeScheduler)
    _install_capturing_hook(sched)
    req = create_request(1, num_tokens=20, block_size=16)
    sched.add_request(req)

    # Prefill + first verify accepting 2 drafts -> _last_mamba_accepted_tokens == 2.
    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))
    sched.update_draft_token_ids(DraftTokenIds([req.request_id], [[10, 11, 12]]))
    o2 = sched.schedule()
    sched.update_from_output(o2, _out([req], [[10, 11, 1001]]))
    assert sched._last_mamba_accepted_tokens[req.request_id] == 2

    # Schedule an in-flight verify step, then preempt locally with drop_stale_output=True.
    sched.update_draft_token_ids(DraftTokenIds([req.request_id], [[20, 21, 22]]))
    o_stale = sched.schedule()
    super(RecomputeScheduler, sched)._preempt_request(req, time.perf_counter(), drop_stale_output=True)
    assert req.num_stale_output_tokens > 0
    assert req.drop_stale_output is True

    # Re-admit request into RUNNING before the stale output arrives.
    o_new = sched.schedule()
    assert req.status == RequestStatus.RUNNING
    assert len(sched._inflight_spec_draft_counts[req.request_id]) == 2

    # Stale output arrives while request is RUNNING: upstream drops it, so
    # _last_mamba_accepted_tokens must remain 2 (not overwritten to 0) and only
    # the stale step is popped from the in-flight deque.
    sched.update_from_output(o_stale, _out([req], [[9999]]))
    assert sched._last_mamba_accepted_tokens[req.request_id] == 2
    assert len(sched._inflight_spec_draft_counts[req.request_id]) == 1

    # Complete the new step cleanly.
    sched.update_from_output(o_new, _out([req], [[2000]]))


def test_finished_request_delayed_free_not_reinserted(monkeypatch, tmp_path):
    sched = _make_hybrid_sched(monkeypatch, tmp_path, AsyncRecomputeScheduler)
    _install_capturing_hook(sched)
    req = create_request(1, num_tokens=20, block_size=16)
    sched.add_request(req)
    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))
    sched.update_draft_token_ids(DraftTokenIds([req.request_id], [[10, 11, 12]]))
    o2 = sched.schedule()

    # Simulate abort with delayed block free: request is finished but still in self.requests.
    req.status = RequestStatus.FINISHED_ABORTED
    sched._last_mamba_accepted_tokens.pop(req.request_id, None)
    sched._inflight_spec_draft_counts.pop(req.request_id, None)
    assert req.request_id in sched.requests and req.is_finished()

    sched.update_from_output(o2, _out([req], [[10, 1001]]))
    assert req.request_id not in sched._last_mamba_accepted_tokens
    assert req.request_id not in sched._inflight_spec_draft_counts


def test_drop_stale_output_inflight_skips_offload(monkeypatch, tmp_path):
    sched = _make_hybrid_sched(monkeypatch, tmp_path, AsyncRecomputeScheduler)
    seen = _install_capturing_hook(sched)
    monkeypatch.setattr(sched, "_connector_finished", lambda req: (False, None))
    req = create_request(1, num_tokens=20, block_size=16)
    sched.add_request(req)

    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))
    sched.update_draft_token_ids(DraftTokenIds([req.request_id], [[10, 11, 12]]))
    sched.schedule()
    assert req.num_output_placeholders > 0

    # Preempting an in-flight verify with drop_stale_output=True must skip offload
    # (avoiding accept_token_idx == -1 on restore) and fall back to recompute.
    locally_preempted = sched._preempt_or_recompute(req, time.perf_counter(), drop_stale_output=True)
    assert locally_preempted is False
    assert seen == []
    assert len(sched._recomputed_reqs) == 1
    assert sched._recomputed_reqs[0].request_id == req.request_id
    assert sched._recomputed_reqs[0].client_index == req.client_index
    assert req.request_id not in sched._last_mamba_accepted_tokens
    assert req.request_id not in sched._inflight_spec_draft_counts


def test_multiple_inflight_steps_skips_offload(monkeypatch, tmp_path):
    sched = _make_hybrid_sched(monkeypatch, tmp_path, AsyncRecomputeScheduler)
    seen = _install_capturing_hook(sched)
    monkeypatch.setattr(sched, "_connector_finished", lambda req: (False, None))
    req = create_request(1, num_tokens=20, block_size=16)
    sched.add_request(req)

    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))
    sched.update_draft_token_ids(DraftTokenIds([req.request_id], [[10, 11, 12]]))
    sched.schedule()
    assert req.num_output_placeholders > 0

    # Simulate >1 verify steps simultaneously in flight.
    sched._inflight_spec_draft_counts[req.request_id].append(1)
    locally_preempted = sched._preempt_or_recompute(req, time.perf_counter(), drop_stale_output=False)
    assert locally_preempted is False
    assert seen == []
    assert len(sched._recomputed_reqs) == 1
    assert sched._recomputed_reqs[0].request_id == req.request_id
    assert sched._recomputed_reqs[0].client_index == req.client_index
    assert req.request_id not in sched._last_mamba_accepted_tokens
    assert req.request_id not in sched._inflight_spec_draft_counts


@pytest.mark.parametrize("queue_state", ["missing", "empty"])
def test_missing_inflight_queue_skips_offload(monkeypatch, tmp_path, queue_state):
    from collections import deque

    sched = _make_hybrid_sched(monkeypatch, tmp_path, AsyncRecomputeScheduler)
    seen = _install_capturing_hook(sched)
    monkeypatch.setattr(sched, "_connector_finished", lambda req: (False, None))
    req = create_request(1, num_tokens=20, block_size=16)
    sched.add_request(req)

    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))
    sched.update_draft_token_ids(DraftTokenIds([req.request_id], [[10]]))
    sched.schedule()
    assert req.num_output_placeholders > 0

    if queue_state == "missing":
        sched._inflight_spec_draft_counts.pop(req.request_id, None)
    else:
        sched._inflight_spec_draft_counts[req.request_id] = deque()

    locally_preempted = sched._preempt_or_recompute(req, time.perf_counter(), drop_stale_output=False)
    assert locally_preempted is False
    assert seen == []
    assert len(sched._recomputed_reqs) == 1
    assert sched._recomputed_reqs[0].request_id == req.request_id
    assert req.request_id not in sched._last_mamba_accepted_tokens
    assert req.request_id not in sched._inflight_spec_draft_counts


def test_skip_mamba_offload_aborts_under_fine_grained_tp(monkeypatch, tmp_path):
    from vllm_ascend.core import recompute_scheduler as rs_mod

    sched = _make_hybrid_sched(monkeypatch, tmp_path, AsyncRecomputeScheduler)
    seen = _install_capturing_hook(sched)
    monkeypatch.setattr(sched, "_connector_finished", lambda req: (False, None))
    fake_cfg = SimpleNamespace(finegrained_tp_config=SimpleNamespace(requires_graph=lambda _vllm_cfg: True))
    monkeypatch.setattr(rs_mod, "get_ascend_config", lambda: fake_cfg)

    req = create_request(1, num_tokens=20, block_size=16)
    sched.add_request(req)
    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))
    sched.update_draft_token_ids(DraftTokenIds([req.request_id], [[10, 11, 12]]))
    sched.schedule()
    assert req.num_output_placeholders > 0

    locally_preempted = sched._preempt_or_recompute(req, time.perf_counter(), drop_stale_output=True)
    assert locally_preempted is False
    assert seen == []
    assert sched._recomputed_reqs == []
    assert req.is_finished()
    assert req.request_id not in sched._last_mamba_accepted_tokens
    assert req.request_id not in sched._inflight_spec_draft_counts


def test_explicit_zero_accepted_vs_default_slot_zero(monkeypatch, tmp_path):
    sched = _make_hybrid_sched(monkeypatch, tmp_path, RecomputeScheduler)
    seen = _install_capturing_hook(sched)

    # Fresh prefill without any prior speculative verify: no record yet -> defaults to 0.
    req_fresh = create_request(1, num_tokens=20, block_size=16)
    sched.add_request(req_fresh)
    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req_fresh], [[1000]]))
    assert req_fresh.request_id in sched._last_mamba_accepted_tokens
    assert sched._last_mamba_accepted_tokens[req_fresh.request_id] == 0

    # Simulate missing entry (e.g., before any update_from_output) -> still passes 0.
    sched._last_mamba_accepted_tokens.pop(req_fresh.request_id)
    assert req_fresh.request_id not in sched._last_mamba_accepted_tokens
    sched._preempt_or_recompute(req_fresh, time.perf_counter(), drop_stale_output=False)
    assert seen[-1]["mamba_accepted_tokens"] == 0


def test_real_create_preempt_state_persists_mamba_metadata():
    from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
    from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.preempt_offload_connector import (
        PreemptOffloadConnectorV1,
    )

    ps = po._make_ready_mamba_scheduler()
    ps._preempted_req_states.clear()
    ps._gpu_block_pool.blocks = {bid: SimpleNamespace(block_id=bid) for bid in (50, 51, 52, 53)}
    ps.cpu_block_pool = SimpleNamespace(
        get_num_free_blocks=lambda: 16,
        get_new_blocks=lambda n: [SimpleNamespace(block_id=101 + i) for i in range(n)],
    )

    po_conn = PreemptOffloadConnectorV1.__new__(PreemptOffloadConnectorV1)
    po_conn.scheduler_manager = ps
    multi = AscendMultiConnector.__new__(AscendMultiConnector)
    multi._connectors = [po_conn]

    req = SimpleNamespace(request_id="req-real", num_tokens=23)
    ok = multi.update_state_before_preempt(
        req,
        ([50, 51, 52, 53],),
        22,
        mamba_accepted_tokens=2,
        num_inflight_spec_tokens=None,
    )
    assert ok is True
    st = ps._preempted_req_states["req-real"]
    assert st.mamba_accepted_tokens == 2
    assert st.num_inflight_spec_tokens is None
    assert st.cpu_block_ids == ([101, 102, 103, 104],)
    st.ready = True

    restored = ps._prepare_preempt_load_after_alloc(req, ([50, 51, 52, 53],), num_external_tokens=22)
    assert restored is True
    assert st.load_transfer_meta.cpu_block_ids == [103]


def test_repeated_preemption_after_restore(monkeypatch, tmp_path):
    sched = _make_hybrid_sched(monkeypatch, tmp_path, RecomputeScheduler, k=3)
    seen = _install_capturing_hook(sched)
    req = create_request(1, num_tokens=20, block_size=16)
    rid = req.request_id
    sched.add_request(req)

    # Round 1: prefill -> verify accepting 1 draft -> preempt -> real store & restore -> cleanup.
    o1 = sched.schedule()
    sched.update_from_output(o1, _out([req], [[1000]]))
    sched.update_draft_token_ids(DraftTokenIds([rid], [[10, 11, 12]]))
    o2 = sched.schedule()
    sched.update_from_output(o2, _out([req], [[10, 1001]]))
    assert sched._last_mamba_accepted_tokens[rid] == 1

    sched._preempt_or_recompute(req, time.perf_counter(), drop_stale_output=False)
    rec1 = seen[-1]
    assert rec1["mamba_accepted_tokens"] == 1

    ps = po._make_ready_mamba_scheduler()
    ps._preempted_req_states.clear()
    ps._gpu_block_pool.blocks = {bid: SimpleNamespace(block_id=bid) for bid in (50, 51, 52, 53)}
    next_cpu = [101]

    def alloc_cpu(n):
        start = next_cpu[0]
        next_cpu[0] += n
        return [SimpleNamespace(block_id=start + i) for i in range(n)]

    ps.cpu_block_pool = SimpleNamespace(get_num_free_blocks=lambda: 32, get_new_blocks=alloc_cpu)

    assert ps.update_state_before_preempt(
        req,
        ([50, 51, 52, 53],),
        rec1["num_computed_tokens"],
        mamba_accepted_tokens=rec1["mamba_accepted_tokens"],
        num_inflight_spec_tokens=rec1["num_inflight_spec_tokens"],
    )
    st1 = ps._preempted_req_states[rid]
    st1.ready = True
    assert ps._prepare_preempt_load_after_alloc(req, ([50, 51, 52, 53],), num_external_tokens=rec1["num_computed_tokens"])
    assert st1.load_transfer_meta.cpu_block_ids == [102]
    # Simulate load-complete cleanup before second preemption.
    ps._preempted_req_states.pop(rid)

    # Round 2: re-admit -> verify accepting 3 drafts -> second preempt -> real store & restore.
    o3 = sched.schedule()
    sched.update_from_output(o3, _out([req], [[1002]]))
    sched.update_draft_token_ids(DraftTokenIds([rid], [[20, 21, 22]]))
    o4 = sched.schedule()
    sched.update_from_output(o4, _out([req], [[20, 21, 22, 1003]]))
    assert sched._last_mamba_accepted_tokens[rid] == 3

    sched._preempt_or_recompute(req, time.perf_counter(), drop_stale_output=False)
    rec2 = seen[-1]
    assert rec2["mamba_accepted_tokens"] == 3

    assert ps.update_state_before_preempt(
        req,
        ([50, 51, 52, 53],),
        rec2["num_computed_tokens"],
        mamba_accepted_tokens=rec2["mamba_accepted_tokens"],
        num_inflight_spec_tokens=rec2["num_inflight_spec_tokens"],
    )
    st2 = ps._preempted_req_states[rid]
    assert st2.mamba_accepted_tokens == 3
    st2.ready = True
    assert ps._prepare_preempt_load_after_alloc(req, ([50, 51, 52, 53],), num_external_tokens=rec2["num_computed_tokens"])
    # Second allocation used CPU blocks [105, 106, 107, 108] -> slot 3 is 108.
    assert st2.load_transfer_meta.cpu_block_ids == [108]
