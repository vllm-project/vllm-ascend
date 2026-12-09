# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for deferred asynchronous Mamba state alignment."""

from __future__ import annotations

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from vllm_ascend.patch.worker import patch_mamba_utils
from vllm_ascend.patch.worker.patch_mamba_utils import (
    _reset_layerwise_copy_meta,
    calc_mamba_running_state_idx,
    invalidate_mamba_state_indices,
    iter_invalidated_mamba_req_ids,
)
from vllm_ascend.worker import model_runner_v1


class _FakeCpuGpuBuffer:
    def __init__(self, size: int, dtype: torch.dtype):
        self.cpu = torch.zeros(size, dtype=dtype)
        self.gpu = torch.zeros(size, dtype=dtype)
        self.np = self.cpu.numpy()

    def copy_to_gpu(self, n: int | None = None) -> None:
        if n is None:
            self.gpu.copy_(self.cpu)
        else:
            self.gpu[:n].copy_(self.cpu[:n])


def _make_runner(
    *,
    defer_enabled: bool = True,
    is_last_pp: bool = True,
    use_compress: bool = False,
    with_prefill: bool = False,
    is_pooling_model: bool = False,
    sparse_kv_offload_enabled: bool = False,
    broadcast_pp_output: bool = False,
    kvpp_scheduler: object | None = None,
    block_size: int = 128,
    opt_computed: int = 10,
    prev_drafts: int = 3,
    num_sched: int = 4,
    prev_state_idx: int | None = 0,
    prev_map: dict[str, int] | None = None,
):
    runner = model_runner_v1.NPUModelRunner.__new__(model_runner_v1.NPUModelRunner)
    runner._async_mamba_defer_enabled = defer_enabled
    runner.use_async_spec_decode = True
    runner.cache_config = SimpleNamespace(mamba_cache_mode="align")
    runner.use_compress = use_compress
    runner.with_prefill = with_prefill
    runner.is_pooling_model = is_pooling_model
    runner.broadcast_pp_output = broadcast_pp_output
    runner.sparse_kv_offload_enabled = sparse_kv_offload_enabled
    runner.kvpp = SimpleNamespace(scheduler=kvpp_scheduler)
    runner.num_accepted_tokens_event = object()
    runner.valid_sampled_token_count_gpu = object()
    runner.input_batch = SimpleNamespace(
        req_ids=["r0"],
        prev_sampled_token_ids=object(),
        num_prompt_tokens=np.array([5], dtype=np.int32),
    )
    runner.mamba_state_idx = {} if prev_state_idx is None else {"r0": prev_state_idx}
    runner.requests = {"r0": SimpleNamespace(num_computed_tokens=opt_computed)}
    runner.prev_num_draft_tokens = SimpleNamespace(np=np.array([prev_drafts], dtype=np.int32))
    mamba_bufs = SimpleNamespace(
        postprocess_align=SimpleNamespace(is_initialized=True, num_accepted_tokens_out=object()),
        preprocess=SimpleNamespace(mamba_spec=SimpleNamespace(block_size=block_size)),
    )
    runner._get_mamba_bufs = lambda: mamba_bufs
    sched = SimpleNamespace(
        finished_req_ids=[],
        preempted_req_ids=[],
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=[]),
        num_scheduled_tokens={"r0": num_sched},
    )
    return runner, sched, ({"r0": 0} if prev_map is None else prev_map), is_last_pp


def _make_prepare_inputs_runner(
    *,
    defer_enabled: bool,
    req_ids: list[str],
    prev_req_id_to_index: dict[str, int],
    postprocess_accepted_out: list[int],
):
    num_reqs = len(req_ids)
    max_reqs = 4
    max_tokens = 32
    runner = model_runner_v1.NPUModelRunner.__new__(model_runner_v1.NPUModelRunner)
    runner._async_mamba_defer_enabled = defer_enabled
    runner.device = torch.device("cpu")
    runner.use_async_scheduling = True
    runner.use_async_spec_decode = True
    runner.dcp_size = 1
    runner.enable_prompt_embeds = False
    runner.is_multimodal_model = False
    runner.supports_mm_inputs = False
    runner.uses_mrope = False
    runner._has_gdn = False
    runner._needs_seq_lens_cpu_sync = False
    runner.use_compress = False
    runner.is_pooling_model = False
    runner.broadcast_pp_output = False
    runner.sparse_kv_offload_enabled = False
    runner.is_kv_consumer = False
    runner.lora_config = None
    runner.speculative_config = SimpleNamespace(method="mtp")
    runner.scheduler_config = SimpleNamespace(enable_chunked_prefill=True)
    runner.cache_config = SimpleNamespace(mamba_cache_mode="align")
    runner.kvpp = SimpleNamespace(scheduler=None)

    runner.arange_np = np.arange(max_tokens, dtype=np.int32)
    runner._positions_np_buf = np.zeros(max_tokens, dtype=np.int32)
    runner.query_pos = _FakeCpuGpuBuffer(max_tokens, torch.int32)
    runner.query_start_loc = _FakeCpuGpuBuffer(max_reqs + 2, torch.int32)
    runner.prev_positions = _FakeCpuGpuBuffer(max_reqs, torch.int32)
    runner.prev_num_draft_tokens = _FakeCpuGpuBuffer(max_reqs, torch.int32)
    runner.prev_num_draft_tokens.np[:num_reqs] = 3
    runner.input_ids = _FakeCpuGpuBuffer(max_tokens, torch.int32)
    runner.discard_request_indices = _FakeCpuGpuBuffer(max_reqs, torch.int64)
    runner.discard_request_mask = _FakeCpuGpuBuffer(max_reqs, torch.bool)
    runner.num_accepted_tokens = _FakeCpuGpuBuffer(max_reqs, torch.int32)
    runner.num_accepted_tokens.np[:num_reqs] = [9, 9][:num_reqs]
    runner.num_accepted_tokens.gpu.fill_(7)
    runner.req_indices = _FakeCpuGpuBuffer(max_tokens, torch.int32)
    runner.num_scheduled_tokens = _FakeCpuGpuBuffer(max_reqs, torch.int32)
    runner.num_decode_draft_tokens = _FakeCpuGpuBuffer(max_reqs, torch.int32)
    runner.optimistic_seq_lens_cpu = torch.zeros(max_reqs, dtype=torch.int32)
    runner.num_computed_tokens = torch.zeros(max_reqs, dtype=torch.int32)
    runner.positions = torch.zeros(max_tokens, dtype=torch.int64)
    runner.seq_lens = torch.zeros(max_reqs, dtype=torch.int32)
    runner.valid_sampled_token_count_gpu = torch.ones(max_reqs, dtype=torch.int32)
    runner.num_accepted_tokens_event = SimpleNamespace(synchronize=MagicMock())

    token_ids_cpu = np.zeros((max_reqs, max_tokens), dtype=np.int32)
    num_computed_cpu = np.array([10] * max_reqs, dtype=np.int32)
    runner.input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        req_ids=list(req_ids),
        req_id_to_index={rid: idx for idx, rid in enumerate(req_ids)},
        prev_req_id_to_index=dict(prev_req_id_to_index),
        prev_sampled_token_ids=torch.zeros((max_reqs, 1), dtype=torch.int32),
        num_prompt_tokens=np.array([5] * max_reqs, dtype=np.int32),
        num_computed_tokens_cpu=num_computed_cpu,
        num_computed_tokens_cpu_tensor=torch.from_numpy(num_computed_cpu),
        num_accepted_tokens_cpu=np.ones(max_reqs, dtype=np.int32),
        token_ids_cpu=token_ids_cpu,
        token_ids_cpu_tensor=torch.from_numpy(token_ids_cpu),
        req_prompt_embeds={},
        block_table=SimpleNamespace(
            commit_block_table=lambda _n: None,
            compute_slot_mapping=lambda *_a: None,
        ),
    )
    runner.requests = {
        rid: SimpleNamespace(num_computed_tokens=10, num_tokens=10)
        for rid in req_ids
    }
    runner.mamba_state_idx = {rid: 0 for rid in req_ids}
    post_out = torch.tensor(postprocess_accepted_out, dtype=torch.int32)
    mamba_bufs = SimpleNamespace(
        postprocess_align=SimpleNamespace(
            is_initialized=True,
            num_accepted_tokens_out=post_out,
        ),
        preprocess=SimpleNamespace(mamba_spec=SimpleNamespace(block_size=128)),
    )
    runner._get_mamba_bufs = lambda: mamba_bufs

    def _compute_prev_positions(n: int) -> None:
        pmap = runner.input_batch.prev_req_id_to_index or {}
        for idx, rid in enumerate(runner.input_batch.req_ids[:n]):
            runner.prev_positions.np[idx] = pmap.get(rid, -1)

    def _get_cumsum_and_arange(counts: np.ndarray, arange_out: np.ndarray) -> np.ndarray:
        cu = np.cumsum(counts, dtype=np.int32)
        pos = 0
        for count in counts:
            cnt = int(count)
            arange_out[pos : pos + cnt] = np.arange(cnt, dtype=np.int32)
            pos += cnt
        return cu

    runner._compute_prev_positions = _compute_prev_positions
    runner._get_cumsum_and_arange = _get_cumsum_and_arange
    runner._prepare_input_ids = lambda *_a: None
    runner._calc_spec_decode_metadata = lambda _nd, cu: SimpleNamespace(
        logits_indices=torch.arange(int(cu[-1]), dtype=torch.int64)
    )

    sched = SimpleNamespace(
        total_num_scheduled_tokens=4 * num_reqs,
        num_scheduled_tokens={rid: 4 for rid in req_ids},
        scheduled_spec_decode_tokens={rid: [1, 2, 3] for rid in req_ids},
        scheduled_new_reqs=[],
        finished_req_ids=[],
        preempted_req_ids=[],
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=[]),
    )
    return runner, sched, np.array([4] * num_reqs, dtype=np.int32)


def _make_execute_model_runner(
    *,
    defer_enabled: bool = True,
    defer_mamba_align: bool = True,
    broadcast_pp_output: bool = False,
    kvpp_scheduler: object | None = None,
    forward_fn=None,
    deferred_corr_fn=None,
):
    events: list[str] = []
    runner = model_runner_v1.NPUModelRunner.__new__(model_runner_v1.NPUModelRunner)
    runner._async_mamba_defer_enabled = defer_enabled
    runner.vllm_config = MagicMock()
    runner.ascend_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(profiling_chunk_config=SimpleNamespace(enabled=False, need_timing=False))
    )
    runner.execute_model_state = None
    runner.speculative_config = None
    runner.use_async_scheduling = True
    runner.use_async_spec_decode = True
    runner.num_spec_tokens = 3
    runner._draft_token_ids = None
    runner.supports_mm_inputs = False
    runner.model_config = SimpleNamespace(
        is_encoder_decoder=False,
        use_mla=True,
        requires_raw_input_tokens=False,
        enforce_eager=False,
    )
    runner.cache_config = SimpleNamespace(mamba_cache_mode="align", kv_sharing_fast_prefill=False)
    runner.parallel_config = SimpleNamespace(
        distributed_executor_backend="mp",
        data_parallel_size=1,
        enable_dbo=False,
        num_ubatches=1,
    )
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.kv_cache_config = SimpleNamespace()
    runner.dcp_size = 1
    runner.use_compress = False
    runner.dynamic_eplb = False
    runner.cascade_attn_enabled = False
    runner.use_aux_hidden_state_outputs = False
    runner.broadcast_pp_output = broadcast_pp_output
    runner.is_pooling_model = False
    runner._has_sinks = False
    runner.kvpp = SimpleNamespace(
        scheduler=kvpp_scheduler,
        prepare_forward=lambda has_hist: events.append(f"kvpp_prep:{has_hist}"),
        complete_forward=lambda: None,
    )
    runner.mamba_state_idx = {"r0": 0, "done": 1}
    runner.requests = {"r0": SimpleNamespace(num_computed_tokens=10)}
    runner.input_batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["r0"],
        prev_req_id_to_index={"r0": 0},
        num_computed_tokens_cpu=np.array([10], dtype=np.int32),
        num_accepted_tokens_cpu=np.array([2], dtype=np.int32),
    )
    runner.num_accepted_tokens = SimpleNamespace(
        np=np.array([0, 9, 9, 9], dtype=np.int32),
        copy_to_gpu=lambda n=None: events.append(f"copy_acc_gpu:{n}"),
    )
    runner.num_accepted_tokens_event = SimpleNamespace(
        synchronize=lambda: events.append("event_sync"),
    )
    preprocess_bufs = SimpleNamespace(
        offset=5,
        _layer_copy_metadata={"stale": 1},
        _layer_copy_slices={"stale": 1},
        _layer_copy_staged=True,
        _layer_tensor_copy_pairs={"stale": 1},
        _tensor_copy_pairs=["stale"],
    )
    postprocess_align = SimpleNamespace(is_initialized=True, num_accepted_tokens_out=object())
    runner._get_mamba_bufs = lambda: SimpleNamespace(
        preprocess=preprocess_bufs,
        postprocess_align=postprocess_align,
    )
    runner._get_ascend_mamba_state_copy_funcs = lambda: {}
    runner.synchronize_input_prep = nullcontext
    corr_callback = deferred_corr_fn if deferred_corr_fn is not None else (lambda: events.append("deferred_corr"))
    runner._update_states = lambda _sched: (events.append("update_states") or corr_callback)
    runner._start_dump_data = lambda **_kw: None
    def _fake_prepare_inputs(_sched, _np):
        if defer_mamba_align:
            runner._deferred_mamba_align_in_flight = True
        return (
            torch.tensor([0]),
            None,
            4,
        )

    runner._prepare_inputs = _fake_prepare_inputs
    runner._determine_batch_execution_and_padding = lambda **_kw: (
        model_runner_v1.CUDAGraphMode.NONE,
        SimpleNamespace(num_tokens=4, num_reqs=1),
        False,
        None,
        None,
    )
    runner._build_attention_metadata = lambda **_kw: ({}, None)
    runner._sanitize_placeholder_input_ids_for_forward = lambda *_a: None
    runner._preprocess = lambda *_a: (
        torch.zeros(4, dtype=torch.long),
        None,
        torch.zeros(4, dtype=torch.long),
        None,
        {},
        None,
    )
    runner._prepare_device_metadata_for_forward = lambda _m: None
    runner._restore_c8_mxfp_loaded_v_scales = lambda _s: None
    runner.maybe_get_kv_connector_output = lambda *_a, **_kw: nullcontext(None)
    if forward_fn is None:
        runner._model_forward = lambda *_a, **_kw: (events.append("forward") or torch.zeros((4, 8)))
    else:
        runner._model_forward = forward_fn
    runner.model = SimpleNamespace(compute_logits=lambda h: h)
    runner._sync_num_accepted_tokens = lambda n, has_prev_mapping: events.append(
        f"sync_acc:{n}:{has_prev_mapping}"
    )
    sched = SimpleNamespace(
        total_num_scheduled_tokens=4,
        num_scheduled_tokens={"r0": 4},
        finished_req_ids=["done"],
        preempted_req_ids=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r0"], resumed_req_ids=[], new_token_ids=[]),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
    )
    return runner, sched, preprocess_bufs, events


def test_can_defer_mamba_align_gates():
    hw = SimpleNamespace(supports=lambda cap: True)
    with patch.object(model_runner_v1, "get_current_hardware_profile", return_value=hw):
        with patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(is_last_rank=True)):
            # Deferral can run with replay sync enabled, even with an active
            # KVPP scheduler and pipeline output broadcast on the last rank.
            runner_indep, sched_indep, prev_indep, _ = _make_runner(
                defer_enabled=True,
                broadcast_pp_output=True,
                kvpp_scheduler=object(),
            )
            with patch.object(
                model_runner_v1.ascend_envs, "VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC", False, create=True
            ), patch.object(model_runner_v1.logger, "warning_once") as warn_mock:
                assert runner_indep._can_defer_mamba_align(sched_indep, prev_indep) is True
                warn_mock.assert_not_called()

        # Non-last pipeline parallel rank must be rejected (even with broadcast_pp_output=True).
        runner_pp, sched_pp, prev_pp, _ = _make_runner(defer_enabled=True, broadcast_pp_output=True)
        with patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(is_last_rank=False)):
            assert runner_pp._can_defer_mamba_align(sched_pp, prev_pp) is False

        # Concrete consumer exclusions remain rejected.
        with patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(is_last_rank=True)):
            for kw in (
                {"use_compress": True},
                {"with_prefill": True},
                {"is_pooling_model": True},
                {"sparse_kv_offload_enabled": True},
                {"prev_state_idx": None},
                {"prev_state_idx": -1},
                {"prev_map": {"other": 0}},
                {"block_size": 16, "opt_computed": 14, "prev_drafts": 3, "num_sched": 4, "prev_state_idx": 0},
            ):
                runner_x, sched_x, prev_x, _ = _make_runner(defer_enabled=True, **kw)
                assert runner_x._can_defer_mamba_align(sched_x, prev_x) is False, kw


def test_shared_mamba_bookkeeping_helpers():
    sched = SimpleNamespace(
        finished_req_ids=["fin"],
        preempted_req_ids={"pre"},
        scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=["res"]),
    )
    assert list(iter_invalidated_mamba_req_ids(sched)) == ["fin", "pre", "res"]
    state_idx = {"fin": 0, "pre": 1, "res": 2, "keep": 3}
    with patch.object(
        patch_mamba_utils.mamba_utils,
        "cleanup_mamba_state_idx",
        wraps=patch_mamba_utils.mamba_utils.cleanup_mamba_state_idx,
    ) as cleanup_spy:
        invalidate_mamba_state_indices(sched, state_idx)
    cleanup_spy.assert_called_once_with(sched, state_idx)
    assert state_idx == {"keep": 3}

    assert calc_mamba_running_state_idx(10, 4, 128) == 0
    assert calc_mamba_running_state_idx(14, 4, 16) == 1

    bufs = SimpleNamespace(
        _layer_copy_metadata={"l": 1},
        _layer_copy_slices={"l": (0, 1)},
        _layer_copy_staged=True,
        _layer_tensor_copy_pairs={"l": []},
        _tensor_copy_pairs=["x"],
    )
    _reset_layerwise_copy_meta(bufs)
    assert bufs._layer_copy_metadata == {}
    assert bufs._layer_copy_slices == {}
    assert bufs._layer_copy_staged is False
    assert bufs._layer_tensor_copy_pairs == {}
    assert bufs._tensor_copy_pairs == []


def test_prepare_inputs_deferred_reordered_rows_gathers_exact_accepted_tokens():
    # Previous step had order ["r0", "r1"] with accepted counts [2, 4].
    # Current step reorders to ["r1", "r0"] -> device gather must yield [4, 2, 1, 1].
    runner, sched, num_sched_np = _make_prepare_inputs_runner(
        defer_enabled=True,
        req_ids=["r1", "r0"],
        prev_req_id_to_index={"r0": 0, "r1": 1},
        postprocess_accepted_out=[2, 4, 99, 99],
    )
    hw = SimpleNamespace(supports=lambda cap: True)
    with (
        patch.object(model_runner_v1, "get_current_hardware_profile", return_value=hw),
        patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(is_last_rank=True)),
        patch.object(model_runner_v1, "update_num_computed_tokens_for_batch_change"),
        patch.object(model_runner_v1, "lmhead_tp_enable", return_value=False),
    ):
        prep_out = runner._prepare_inputs(sched, num_sched_np)

    assert len(prep_out) == 3
    _logits_idx, _spec_meta, total_tokens = prep_out
    assert total_tokens == 8
    assert runner._deferred_mamba_align_in_flight is True
    runner.num_accepted_tokens_event.synchronize.assert_not_called()
    assert runner.prev_positions.gpu[:2].tolist() == [1, 0]
    assert runner.num_accepted_tokens.gpu.tolist() == [4, 2, 1, 1]


def test_disabled_off_path_zero_work_and_no_wait_event():
    # 1) _prepare_inputs with deferral disabled must never call _can_defer_mamba_align
    #    or os.getenv, must return the stock 3-tuple, must not write
    #    _deferred_mamba_align_in_flight, and must synchronize & upload via stock path.
    runner, sched, num_sched_np = _make_prepare_inputs_runner(
        defer_enabled=False,
        req_ids=["r0", "r1"],
        prev_req_id_to_index={"r0": 0, "r1": 1},
        postprocess_accepted_out=[2, 4, 99, 99],
    )
    runner._can_defer_mamba_align = MagicMock(side_effect=AssertionError("must not call _can_defer_mamba_align"))
    copy_spy = MagicMock(wraps=runner.num_accepted_tokens.copy_to_gpu)
    runner.num_accepted_tokens.copy_to_gpu = copy_spy
    with (
        patch("os.getenv", side_effect=AssertionError("OFF path must not call os.getenv")),
        patch.object(model_runner_v1, "update_num_computed_tokens_for_batch_change"),
        patch.object(model_runner_v1, "lmhead_tp_enable", return_value=False),
    ):
        prep_out = runner._prepare_inputs(sched, num_sched_np)

    assert len(prep_out) == 3
    assert "_deferred_mamba_align_in_flight" not in runner.__dict__
    runner._can_defer_mamba_align.assert_not_called()
    runner.num_accepted_tokens_event.synchronize.assert_called_once()
    copy_spy.assert_called_once_with()

    # 1b) _prepare_inputs with deferral disabled and uses_mrope=True must execute the
    #     exact stock path with zero clone, zero pin_memory, and zero Event allocation.
    mrope_runner, mrope_sched, mrope_num_sched_np = _make_prepare_inputs_runner(
        defer_enabled=False,
        req_ids=["r0", "r1"],
        prev_req_id_to_index={"r0": 0, "r1": 1},
        postprocess_accepted_out=[2, 4, 99, 99],
    )
    mrope_runner.uses_mrope = True
    mrope_runner._calc_mrope_positions = lambda _s: None
    mrope_runner.mrope_positions = SimpleNamespace(
        cpu=torch.zeros((3, 32), dtype=torch.int64),
        gpu=torch.zeros((3, 32), dtype=torch.int64),
    )
    mrope_runner._can_defer_mamba_align = MagicMock(
        side_effect=AssertionError("must not call _can_defer_mamba_align")
    )
    mrope_runner._copy_spec_decode_metadata_to_device = MagicMock(
        side_effect=AssertionError("OFF M-RoPE path must not copy/allocate Event")
    )
    fake_npu_no_event = SimpleNamespace(
        Event=MagicMock(side_effect=AssertionError("OFF M-RoPE path must not allocate torch.npu.Event"))
    )
    with (
        patch("os.getenv", side_effect=AssertionError("OFF path must not call os.getenv")),
        patch.object(torch, "npu", fake_npu_no_event, create=True),
        patch.object(torch.Tensor, "clone", side_effect=AssertionError("OFF M-RoPE path must not clone")),
        patch.object(
            torch.Tensor, "pin_memory", side_effect=AssertionError("OFF M-RoPE path must not pin_memory")
        ),
        patch.object(model_runner_v1, "update_num_computed_tokens_for_batch_change"),
        patch.object(model_runner_v1, "lmhead_tp_enable", return_value=False),
    ):
        mrope_out = mrope_runner._prepare_inputs(mrope_sched, mrope_num_sched_np)

    assert len(mrope_out) == 3
    assert "_deferred_mamba_align_in_flight" not in mrope_runner.__dict__
    mrope_runner._can_defer_mamba_align.assert_not_called()
    mrope_runner._copy_spec_decode_metadata_to_device.assert_not_called()
    mrope_runner.num_accepted_tokens_event.synchronize.assert_called_once()

    # 2) execute_model with deferral disabled must NOT enqueue wait_event, must NOT
    #    write _deferred_mamba_align_in_flight, must NOT double-fill padding, and
    #    must upload only active rows (num_reqs) after preprocess_mamba (no 310P expansion).
    ex_runner, ex_sched, _bufs, events = _make_execute_model_runner(
        defer_enabled=False,
        defer_mamba_align=False,
    )
    assert "_deferred_mamba_align_in_flight" not in ex_runner.__dict__
    wait_event_mock = MagicMock()
    fake_stream = SimpleNamespace(wait_event=wait_event_mock, synchronize=MagicMock())
    fake_npu = SimpleNamespace(current_stream=lambda: fake_stream)
    with (
        patch("os.getenv", side_effect=AssertionError("OFF path must not call os.getenv")),
        patch.object(torch, "npu", fake_npu, create=True),
        patch.object(model_runner_v1, "has_kv_transfer_group", return_value=False),
        patch.object(model_runner_v1, "has_ec_transfer", return_value=False),
        patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(world_size=1, is_last_rank=True)),
        patch.object(model_runner_v1, "record_function_or_nullcontext", return_value=nullcontext()),
        patch.object(model_runner_v1, "set_ascend_forward_context", return_value=nullcontext()),
        patch.object(model_runner_v1, "maybe_create_ubatch_slices", return_value=(None, None)),
        patch.object(model_runner_v1, "update_cos_sin"),
        patch.object(model_runner_v1, "enable_sp", return_value=False),
        patch.object(
            model_runner_v1.mamba_utils,
            "preprocess_mamba",
            side_effect=lambda *_a: events.append("preprocess_mamba"),
        ) as mock_pre,
        patch.object(model_runner_v1.mamba_utils, "do_mamba_copy_block"),
        patch.object(
            model_runner_v1.mamba_utils,
            "stage_postprocess_inputs_to_gpu",
            side_effect=lambda *_a: events.append("stage_post"),
        ),
    ):
        assert ex_runner.execute_model(ex_sched) is None

    assert "_deferred_mamba_align_in_flight" not in ex_runner.__dict__
    assert ex_runner.num_accepted_tokens.np.tolist() == [2, 9, 9, 9]
    assert "copy_acc_gpu:1" in events
    assert "copy_acc_gpu:None" not in events
    wait_event_mock.assert_not_called()
    mock_pre.assert_called_once()
    assert "deferred_corr" in events
    assert events.index("deferred_corr") < events.index("preprocess_mamba") < events.index("forward")


def test_on_request_state_removed_pops_mamba_state_idx_and_handles_stub():
    # 1) Deferred-enabled runner removes entry even when req_state is None.
    runner = model_runner_v1.NPUModelRunner.__new__(model_runner_v1.NPUModelRunner)
    runner._async_mamba_defer_enabled = True
    runner._offload_request_states = None
    runner.use_score_encoder_cache = False
    runner.cached = {}
    runner.mamba_state_idx = {"r0": 2, "r1": 0}
    runner._on_request_state_removed("r0", None)
    assert runner.mamba_state_idx == {"r1": 0}

    # 2) Disabled runner skips mamba_state_idx bookkeeping completely.
    off_runner = model_runner_v1.NPUModelRunner.__new__(model_runner_v1.NPUModelRunner)
    off_runner._offload_request_states = None
    off_runner.use_score_encoder_cache = False
    off_runner.cached = {}
    off_runner._on_request_state_removed("r0", None)


def test_execute_model_deferred_mamba_align_orders_wait_and_post_forward_sync():
    runner, sched, preprocess_bufs, events = _make_execute_model_runner(
        defer_enabled=True,
        defer_mamba_align=True,
        broadcast_pp_output=True,
        kvpp_scheduler=object(),
    )
    fake_stream = SimpleNamespace(
        wait_event=lambda ev: events.append(f"wait_event:{ev is runner.num_accepted_tokens_event}"),
        synchronize=lambda: events.append("stream_sync"),
    )
    fake_npu = SimpleNamespace(current_stream=lambda: fake_stream)
    pp_group = SimpleNamespace(
        world_size=2,
        ranks=[0, 1],
        is_last_rank=True,
        broadcast_tensor_dict=lambda data, src: data,
    )

    with (
        patch.object(torch, "npu", fake_npu, create=True),
        patch.object(model_runner_v1, "has_kv_transfer_group", return_value=False),
        patch.object(model_runner_v1, "has_ec_transfer", return_value=False),
        patch.object(model_runner_v1, "get_pp_group", return_value=pp_group),
        patch.object(model_runner_v1, "record_function_or_nullcontext", return_value=nullcontext()),
        patch.object(model_runner_v1, "set_ascend_forward_context", return_value=nullcontext()),
        patch.object(model_runner_v1, "maybe_create_ubatch_slices", return_value=(None, None)),
        patch.object(model_runner_v1, "update_cos_sin"),
        patch.object(model_runner_v1, "enable_sp", return_value=False),
        patch.object(
            model_runner_v1.mamba_utils, "preprocess_mamba", side_effect=AssertionError("must skip preprocess_mamba")
        ),
        patch.object(model_runner_v1.mamba_utils, "do_mamba_copy_block") as mock_copy,
        patch.object(
            model_runner_v1.mamba_utils,
            "stage_postprocess_inputs_to_gpu",
            side_effect=lambda *_a: events.append("stage_post"),
        ),
    ):
        assert runner.execute_model(sched) is None

    assert runner.mamba_state_idx == {"r0": 0}
    assert preprocess_bufs.offset == 0
    assert preprocess_bufs._layer_copy_metadata == {}
    assert preprocess_bufs._layer_copy_slices == {}
    assert preprocess_bufs._layer_copy_staged is False
    assert preprocess_bufs._layer_tensor_copy_pairs == {}
    assert preprocess_bufs._tensor_copy_pairs == []
    mock_copy.assert_called_once_with(preprocess_bufs)
    assert events == [
        "wait_event:True",
        "update_states",
        "kvpp_prep:True",
        "forward",
        "deferred_corr",
        "event_sync",
        "sync_acc:1:True",
        "stage_post",
    ]
    assert runner.execute_model_state is not None


def test_execute_model_forward_exception_runs_deferred_cleanup_once_and_preserves_error():
    # Case 1: _model_forward raises AND fallback stream.synchronize() also raises.
    # deferred_state_corrections_fn must run once, secondary sync error must not mask
    # the original forward exception, and execute_model_state must remain None.
    corr_calls = 0

    def _corr():
        nonlocal corr_calls
        corr_calls += 1

    def _boom_forward(*_a, **_kw):
        raise RuntimeError("boom-forward")

    runner, sched, _bufs, _events = _make_execute_model_runner(
        defer_enabled=True,
        defer_mamba_align=True,
        forward_fn=_boom_forward,
        deferred_corr_fn=_corr,
    )
    sync_mock = MagicMock(side_effect=RuntimeError("secondary-sync-error"))
    fake_stream = SimpleNamespace(wait_event=lambda _ev: None, synchronize=sync_mock)
    fake_npu = SimpleNamespace(current_stream=lambda: fake_stream)

    with (
        patch.object(torch, "npu", fake_npu, create=True),
        patch.object(model_runner_v1, "has_kv_transfer_group", return_value=False),
        patch.object(model_runner_v1, "has_ec_transfer", return_value=False),
        patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(world_size=1, is_last_rank=True)),
        patch.object(model_runner_v1, "record_function_or_nullcontext", return_value=nullcontext()),
        patch.object(model_runner_v1, "set_ascend_forward_context", return_value=nullcontext()),
        patch.object(model_runner_v1, "maybe_create_ubatch_slices", return_value=(None, None)),
        patch.object(model_runner_v1, "update_cos_sin"),
        patch.object(model_runner_v1, "enable_sp", return_value=False),
        patch.object(model_runner_v1.mamba_utils, "do_mamba_copy_block"),
        patch.object(model_runner_v1.logger, "exception") as log_exc_mock,
    ):
        try:
            runner.execute_model(sched)
            raise AssertionError("expected RuntimeError('boom-forward')")
        except RuntimeError as exc:
            assert str(exc) == "boom-forward"

    assert corr_calls == 1
    sync_mock.assert_called_once()
    log_exc_mock.assert_called_once()
    assert runner.execute_model_state is None

    # Case 2: deferred_state_corrections_fn itself raises in the deferred tail after forward.
    # It must NOT be called a second time in the except cleanup handler.
    tail_corr_calls = 0

    def _boom_corr():
        nonlocal tail_corr_calls
        tail_corr_calls += 1
        raise RuntimeError("boom-corr")

    runner2, sched2, _bufs2, _events2 = _make_execute_model_runner(
        defer_enabled=True,
        defer_mamba_align=True,
        deferred_corr_fn=_boom_corr,
    )
    sync_mock2 = MagicMock()
    fake_stream2 = SimpleNamespace(wait_event=lambda _ev: None, synchronize=sync_mock2)
    fake_npu2 = SimpleNamespace(current_stream=lambda: fake_stream2)

    with (
        patch.object(torch, "npu", fake_npu2, create=True),
        patch.object(model_runner_v1, "has_kv_transfer_group", return_value=False),
        patch.object(model_runner_v1, "has_ec_transfer", return_value=False),
        patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(world_size=1, is_last_rank=True)),
        patch.object(model_runner_v1, "record_function_or_nullcontext", return_value=nullcontext()),
        patch.object(model_runner_v1, "set_ascend_forward_context", return_value=nullcontext()),
        patch.object(model_runner_v1, "maybe_create_ubatch_slices", return_value=(None, None)),
        patch.object(model_runner_v1, "update_cos_sin"),
        patch.object(model_runner_v1, "enable_sp", return_value=False),
        patch.object(model_runner_v1.mamba_utils, "do_mamba_copy_block"),
    ):
        try:
            runner2.execute_model(sched2)
            raise AssertionError("expected RuntimeError('boom-corr')")
        except RuntimeError as exc:
            assert str(exc) == "boom-corr"

    assert tail_corr_calls == 1
    sync_mock2.assert_called_once()
    assert runner2.execute_model_state is None


def test_execute_model_prepare_inputs_post_gather_exception_drains_stream():
    # Inject an exception inside _prepare_inputs() AFTER the deferred accepted-token
    # gather is enqueued. execute_model() must run deferred_state_corrections_fn once,
    # drain the NPU stream once, clear _deferred_mamba_align_in_flight, preserve the
    # original exception, and never publish execute_model_state.
    prep_runner, prep_sched, _num_sched_np = _make_prepare_inputs_runner(
        defer_enabled=True,
        req_ids=["r1", "r0"],
        prev_req_id_to_index={"r0": 0, "r1": 1},
        postprocess_accepted_out=[2, 4, 99, 99],
    )
    corr_calls = 0

    def _corr():
        nonlocal corr_calls
        corr_calls += 1

    # Wire minimal execute_model() attributes onto prep_runner so execute_model()
    # invokes the real _prepare_inputs().
    prep_runner.vllm_config = MagicMock()
    prep_runner.ascend_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            profiling_chunk_config=SimpleNamespace(enabled=False, need_timing=False)
        )
    )
    prep_runner.execute_model_state = None
    prep_runner.speculative_config = SimpleNamespace(method="mtp", use_ngram_gpu=lambda: False)
    prep_runner.num_spec_tokens = 3
    prep_runner._draft_token_ids = None
    prep_runner.model_config = SimpleNamespace(
        is_encoder_decoder=False,
        use_mla=True,
        requires_raw_input_tokens=False,
        enforce_eager=False,
    )
    prep_runner.cache_config = SimpleNamespace(mamba_cache_mode="align", kv_sharing_fast_prefill=False)
    prep_runner.parallel_config = SimpleNamespace(
        distributed_executor_backend="mp",
        data_parallel_size=1,
        enable_dbo=False,
        num_ubatches=1,
    )
    prep_runner.synchronize_input_prep = nullcontext
    prep_runner._update_states = lambda _sched: _corr
    prep_runner._start_dump_data = lambda **_kw: None

    # Inject failure after the deferred gather (which runs before compute_slot_mapping).
    def _boom_after_gather(*_a, **_kw):
        assert prep_runner._deferred_mamba_align_in_flight is True
        raise RuntimeError("boom-after-gather")

    prep_runner.input_batch.block_table.compute_slot_mapping = _boom_after_gather
    prep_sched.scheduled_cached_reqs = SimpleNamespace(
        req_ids=["r1", "r0"], resumed_req_ids=[], new_token_ids=[]
    )
    prep_sched.scheduled_encoder_inputs = {}

    sync_mock = MagicMock()
    fake_stream = SimpleNamespace(wait_event=lambda _ev: None, synchronize=sync_mock)
    fake_npu = SimpleNamespace(current_stream=lambda: fake_stream)
    hw = SimpleNamespace(supports=lambda cap: True)

    with (
        patch.object(torch, "npu", fake_npu, create=True),
        patch.object(model_runner_v1, "get_current_hardware_profile", return_value=hw),
        patch.object(model_runner_v1, "get_pp_group", return_value=SimpleNamespace(world_size=1, is_last_rank=True)),
        patch.object(model_runner_v1, "has_kv_transfer_group", return_value=False),
        patch.object(model_runner_v1, "has_ec_transfer", return_value=False),
        patch.object(model_runner_v1, "record_function_or_nullcontext", return_value=nullcontext()),
        patch.object(model_runner_v1, "update_num_computed_tokens_for_batch_change"),
        patch.object(model_runner_v1, "lmhead_tp_enable", return_value=False),
    ):
        try:
            prep_runner.execute_model(prep_sched)
            raise AssertionError("expected RuntimeError('boom-after-gather')")
        except RuntimeError as exc:
            assert str(exc) == "boom-after-gather"

    assert corr_calls == 1
    sync_mock.assert_called_once()
    assert prep_runner._deferred_mamba_align_in_flight is False
    assert prep_runner.execute_model_state is None


def test_model_runner_v1_has_no_top_level_patch_mamba_utils_import():
    mr_path = Path(model_runner_v1.__file__)
    tree = ast.parse(mr_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            if node.module:
                assert "patch_mamba_utils" not in node.module, (
                    f"model_runner_v1 must not top-level import {node.module}"
                )
            for alias in node.names:
                assert "patch_mamba_utils" not in alias.name, (
                    f"model_runner_v1 must not top-level import {alias.name}"
                )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "patch_mamba_utils" not in alias.name, (
                    f"model_runner_v1 must not top-level import {alias.name}"
                )
