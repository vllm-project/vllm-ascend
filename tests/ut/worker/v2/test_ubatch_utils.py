#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
"""Unit tests for V2 --enable-dbo NPU adaptation (NPUUBatchRunner).

A-class tests: pure CPU / mock, no NPU device required.
B-class tests: require real NPU device, gated by @npu_test decorator.
"""

import threading
import unittest
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.ubatch_utils import UBatchSlice

from tests.ut.base import TestBase


def _npu_device_ready() -> bool:
    """True only on a real NPU.

    In CPU-UT sessions tests/ut/conftest.py replaces torch.npu with mocks,
    and some import chains rebind it to a bare MagicMock whose
    ``is_available()`` returns a truthy mock. Require an int device count > 0.
    """
    try:
        if not torch.npu.is_available():
            return False
        count = torch.npu.device_count()
        return isinstance(count, int) and count > 0
    except Exception:
        return False


def npu_test(num_npus: int = 1):
    """Skip test when no real NPU device is available; otherwise run as-is."""

    def decorator(func):
        def wrapper(*args, **kwargs):
            if not _npu_device_ready():
                pytest.skip(f"{func.__name__} requires NPU device (num_npus={num_npus})")
            return func(*args, **kwargs)

        return wrapper

    return decorator


def _make_vllm_config(*, num_ubatches: int = 2, dp_size: int = 2, dcp_size: int = 1):
    vllm_config = MagicMock()
    vllm_config.parallel_config.num_ubatches = num_ubatches
    vllm_config.parallel_config.data_parallel_size = dp_size
    vllm_config.parallel_config.decode_context_parallel_size = dcp_size
    vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
    vllm_config.parallel_config.enable_dbo = True
    vllm_config.parallel_config.dbo_schedule = "dispatch-combine-overlap"
    vllm_config.compilation_config.fast_moe_cold_start = False
    vllm_config.compilation_config.static_forward_context = {}
    return vllm_config


def _build_runner(*, num_ubatches: int = 2, dp_size: int = 2):
    """Construct an NPUUBatchRunner without a real NPU device."""
    from vllm_ascend.worker.v2.ubatch_utils import NPUUBatchRunner

    vllm_config = _make_vllm_config(num_ubatches=num_ubatches, dp_size=dp_size)
    with (
        patch("torch.npu.Stream"),
        patch("vllm_ascend.worker.v2.ubatch_utils.create_sm_control_context", return_value=nullcontext()),
    ):
        runner = NPUUBatchRunner(
            vllm_config=vllm_config,
            device=torch.device("cpu"),
            model_state=MagicMock(),
            attn_groups=[],
            kv_cache_config=MagicMock(),
            max_num_reqs=8,
        )
    return runner


# ---------------------------------------------------------------------------
# _slice_model_inputs
# ---------------------------------------------------------------------------


class TestSliceModelInputs(TestBase):
    """Test _slice_model_inputs with various input shapes and optional fields."""

    def test_slice_1d_positions(self):
        from vllm_ascend.worker.v2.ubatch_utils import _slice_model_inputs

        model_inputs = {
            "input_ids": torch.arange(10),
            "positions": torch.arange(10),
            "inputs_embeds": None,
            "intermediate_tensors": None,
        }
        sliced = _slice_model_inputs(model_inputs, slice(0, 5))

        assert torch.equal(sliced["input_ids"], torch.arange(5))
        assert torch.equal(sliced["positions"], torch.arange(5))
        assert sliced["inputs_embeds"] is None
        assert sliced["intermediate_tensors"] is None

    def test_slice_2d_positions(self):
        from vllm_ascend.worker.v2.ubatch_utils import _slice_model_inputs

        model_inputs = {
            "input_ids": torch.arange(10),
            "positions": torch.arange(20).reshape(2, 10),
        }
        sliced = _slice_model_inputs(model_inputs, slice(2, 7))

        assert sliced["input_ids"].shape == (5,)
        assert sliced["positions"].shape == (2, 5)
        assert torch.equal(sliced["positions"], model_inputs["positions"][:, 2:7])

    def test_slice_none_positions_and_inputs_embeds(self):
        from vllm_ascend.worker.v2.ubatch_utils import _slice_model_inputs

        model_inputs = {
            "input_ids": None,
            "positions": None,
            "inputs_embeds": torch.arange(24).reshape(6, 4),
            "intermediate_tensors": None,
        }
        sliced = _slice_model_inputs(model_inputs, slice(1, 4))

        assert sliced["input_ids"] is None
        assert sliced["positions"] is None
        assert sliced["inputs_embeds"].shape == (3, 4)
        assert sliced["intermediate_tensors"] is None

    def test_slice_empty_range(self):
        from vllm_ascend.worker.v2.ubatch_utils import _slice_model_inputs

        model_inputs = {
            "input_ids": torch.arange(10),
            "positions": torch.arange(10),
        }
        sliced = _slice_model_inputs(model_inputs, slice(3, 3))

        assert sliced["input_ids"].numel() == 0
        assert sliced["positions"].numel() == 0


# ---------------------------------------------------------------------------
# NPUUBatchContext & _make_npu_ubatch_contexts
# ---------------------------------------------------------------------------


class TestNPUUBatchContext(unittest.TestCase):
    """Test NPUUBatchContext stream/event operations."""

    def test_update_stream(self):
        # Capture calls directly instead of @patch("torch.npu.set_stream"):
        # CPU-UT sessions may rebind torch.npu between patch time and call
        # time, which silently detaches the mock.
        from vllm_ascend.worker.v2.ubatch_utils import NPUUBatchContext

        ctx = NPUUBatchContext.__new__(NPUUBatchContext)
        mock_stream = MagicMock()
        set_stream_calls: list = []
        original_set_stream = torch.npu.set_stream
        torch.npu.set_stream = set_stream_calls.append
        try:
            ctx.update_stream(mock_stream)
        finally:
            torch.npu.set_stream = original_set_stream

        assert ctx.current_stream is mock_stream
        assert set_stream_calls == [mock_stream]

    def test_signal_comm_done(self):
        from vllm_ascend.worker.v2.ubatch_utils import NPUUBatchContext

        ctx = NPUUBatchContext.__new__(NPUUBatchContext)
        ctx.comm_stream = MagicMock()
        ctx.gpu_comm_done_event = MagicMock()

        ctx._signal_comm_done()

        ctx.gpu_comm_done_event.record.assert_called_once_with(ctx.comm_stream)

    def test_signal_compute_done(self):
        from vllm_ascend.worker.v2.ubatch_utils import NPUUBatchContext

        ctx = NPUUBatchContext.__new__(NPUUBatchContext)
        ctx.compute_stream = MagicMock()
        ctx.gpu_compute_done_event = MagicMock()

        ctx._signal_compute_done()

        ctx.gpu_compute_done_event.record.assert_called_once_with(ctx.compute_stream)

    def test_wait_compute_done(self):
        from vllm_ascend.worker.v2.ubatch_utils import NPUUBatchContext

        ctx = NPUUBatchContext.__new__(NPUUBatchContext)
        ctx.comm_stream = MagicMock()
        ctx.gpu_compute_done_event = MagicMock()

        ctx._wait_compute_done()

        ctx.comm_stream.wait_event.assert_called_once_with(ctx.gpu_compute_done_event)

    def test_wait_comm_done(self):
        from vllm_ascend.worker.v2.ubatch_utils import NPUUBatchContext

        ctx = NPUUBatchContext.__new__(NPUUBatchContext)
        ctx.compute_stream = MagicMock()
        ctx.gpu_comm_done_event = MagicMock()

        ctx._wait_comm_done()

        ctx.compute_stream.wait_event.assert_called_once_with(ctx.gpu_comm_done_event)


class TestMakeNPUUBatchContexts(TestBase):
    """Test _make_npu_ubatch_contexts."""

    def test_assert_single_batch_fails(self):
        from vllm_ascend.worker.v2.ubatch_utils import _make_npu_ubatch_contexts

        with pytest.raises(AssertionError, match="num_micro_batches must be"):
            _make_npu_ubatch_contexts(
                num_micro_batches=1,
                comm_stream=MagicMock(),
                compute_stream=MagicMock(),
                forward_contexts=[MagicMock()],
                ready_barrier=MagicMock(),
            )

    @patch("torch.npu.Event")
    def test_creates_ring_with_offsets_and_schedule(self, mock_event_cls):
        from vllm_ascend.worker.v2.ubatch_utils import _make_npu_ubatch_contexts

        num = 3
        barrier = threading.Barrier(num + 1)
        ctxs = _make_npu_ubatch_contexts(
            num_micro_batches=num,
            comm_stream=MagicMock(),
            compute_stream=MagicMock(),
            forward_contexts=[MagicMock()] * num,
            ready_barrier=barrier,
            schedule="dispatch-combine-overlap",
            token_offsets=[0, 4, 8],
        )

        assert len(ctxs) == num
        for i in range(num):
            j = (i + 1) % num
            assert ctxs[i].id == i
            assert ctxs[i].cpu_signal_event is ctxs[j].cpu_wait_event
            assert ctxs[i].schedule == "dispatch-combine-overlap"
            assert ctxs[i].token_offset == i * 4


# ---------------------------------------------------------------------------
# _slice_ascend_input_batch
# ---------------------------------------------------------------------------


@dataclass
class _FakeAscendBatch:
    num_reqs: int
    num_scheduled_tokens: np.ndarray
    query_start_loc_np: np.ndarray
    seq_lens_np: np.ndarray | None = None
    attn_state: object = None
    is_dummy: bool = False


class TestSliceAscendInputBatch(TestBase):
    """Test Ascend-specific field slicing in _slice_ascend_input_batch."""

    def test_slices_and_truncates_straddling_seq_lens_np(self):
        from vllm_ascend.worker.v2.ubatch_utils import _slice_ascend_input_batch

        # Two requests: req 0 has 4 tokens (seq_len=10), req 1 has 4 tokens (seq_len=12).
        # Microbatch 0 takes tokens [0:6] (requests [0:2]), truncating 2 tokens off req 1.
        full_batch = _FakeAscendBatch(
            num_reqs=2,
            num_scheduled_tokens=np.array([4, 4], dtype=np.int32),
            query_start_loc_np=np.array([0, 4, 8], dtype=np.int32),
            seq_lens_np=np.array([10, 12], dtype=np.int32),
            attn_state="initial",
            is_dummy=False,
        )
        base_sliced = _FakeAscendBatch(
            num_reqs=2,
            num_scheduled_tokens=np.array([4, 2], dtype=np.int32),
            query_start_loc_np=np.array([0, 4, 6], dtype=np.int32),
            seq_lens_np=full_batch.seq_lens_np,
            attn_state="initial",
            is_dummy=False,
        )
        ubatch_slice = UBatchSlice(request_slice=slice(0, 2), token_slice=slice(0, 6))

        with (
            patch("vllm_ascend.worker.v2.ubatch_utils._slice_input_batch", return_value=base_sliced),
            patch("vllm_ascend.worker.v2.ubatch_utils.build_attn_state", return_value="recomputed") as mock_state,
        ):
            result = _slice_ascend_input_batch(
                full_batch,  # type: ignore[arg-type]
                ubatch_slice,
                torch.zeros(3, dtype=torch.int32),
                torch.zeros(2, dtype=torch.int32),
                vllm_config=MagicMock(),
                kv_cache_config=MagicMock(),
            )

        assert np.array_equal(result.seq_lens_np, np.array([10, 10], dtype=np.int32))
        # Original full batch seq_lens_np must not be mutated.
        assert np.array_equal(full_batch.seq_lens_np, np.array([10, 12], dtype=np.int32))
        assert result.attn_state == "recomputed"
        mock_state.assert_called_once()

    def test_plain_input_batch_without_seq_lens_np_passes_through(self):
        from vllm_ascend.worker.v2.ubatch_utils import _slice_ascend_input_batch

        plain = _FakeAscendBatch(
            num_reqs=1,
            num_scheduled_tokens=np.array([2], dtype=np.int32),
            query_start_loc_np=np.array([0, 2], dtype=np.int32),
            seq_lens_np=None,
            attn_state=None,
        )
        ubatch_slice = UBatchSlice(request_slice=slice(0, 1), token_slice=slice(0, 2))
        with patch("vllm_ascend.worker.v2.ubatch_utils._slice_input_batch", return_value=plain):
            result = _slice_ascend_input_batch(
                plain,  # type: ignore[arg-type]
                ubatch_slice,
                torch.zeros(2, dtype=torch.int32),
                torch.zeros(1, dtype=torch.int32),
            )
        assert result is plain


# ---------------------------------------------------------------------------
# NPUUBatchRunner — V2 additional_kwargs, prepare, run, capture
# ---------------------------------------------------------------------------


class TestNPUUBatchRunner(TestBase):
    """Test NPUUBatchRunner V2 forward-context propagation and execution."""

    def test_make_forward_contexts_populates_additional_kwargs_and_clones_mc2_mask(self):
        from vllm.forward_context import override_forward_context

        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        runner = _build_runner(num_ubatches=2, dp_size=2)
        ubatch_slices = [
            UBatchSlice(request_slice=slice(0, 1), token_slice=slice(0, 4)),
            UBatchSlice(request_slice=slice(1, 2), token_slice=slice(4, 6)),
        ]
        shared_mc2_mask = torch.zeros(4, dtype=torch.bool)
        call_idx = 0

        def fake_set_additional(**kwargs):
            nonlocal call_idx
            idx = call_idx
            call_idx += 1
            num_tokens = kwargs["num_tokens"]
            shared_mc2_mask.zero_()
            shared_mc2_mask[:num_tokens] = True
            return {
                "moe_comm_type": f"comm_{idx}",
                "num_tokens": num_tokens,
                "mc2_mask": shared_mc2_mask[:num_tokens],
            }

        with (
            patch(
                "vllm_ascend.worker.v2.ubatch_utils.current_platform.set_additional_forward_context",
                side_effect=fake_set_additional,
            ) as mock_set_extra,
            patch(
                "vllm_ascend.worker.v2.ubatch_utils.DPMetadata.make",
                side_effect=lambda _pc, n, _t: SimpleNamespace(num_tokens=n),
            ),
        ):
            fcs = runner._make_forward_contexts(
                ubatch_slices=ubatch_slices,
                attn_metadata=[{"layer0": "meta0"}, {"layer0": "meta1"}],
                slot_mappings_by_layer=[{"layer0": torch.zeros(4)}, {"layer0": torch.zeros(2)}],
                is_padding=[None, None],
            )

        assert mock_set_extra.call_count == 2
        assert len(fcs) == 2
        # Verify _EXTRA_CTX reads child additional_kwargs in V2.
        with override_forward_context(fcs[0]):
            assert _EXTRA_CTX.moe_comm_type == "comm_0"
            assert _EXTRA_CTX.num_tokens == 4
            assert torch.equal(_EXTRA_CTX.mc2_mask, torch.tensor([True, True, True, True]))
        with override_forward_context(fcs[1]):
            assert _EXTRA_CTX.moe_comm_type == "comm_1"
            assert _EXTRA_CTX.num_tokens == 2
            assert torch.equal(_EXTRA_CTX.mc2_mask, torch.tensor([True, True]))

    def test_prepare_calls_model_state_with_each_ubatch_idx(self):
        runner = _build_runner(num_ubatches=2, dp_size=1)
        ubatch_slices = [
            UBatchSlice(request_slice=slice(0, 1), token_slice=slice(0, 2)),
            UBatchSlice(request_slice=slice(1, 2), token_slice=slice(2, 4)),
        ]
        sliced_batches = [SimpleNamespace(is_padding=None), SimpleNamespace(is_padding=None)]
        runner.model_state.prepare_attn.side_effect = [{"l": "m0"}, {"l": "m1"}]
        batch_desc = SimpleNamespace(cg_mode=CUDAGraphMode.NONE, uniform_token_count=None)

        with (
            patch("vllm_ascend.worker.v2.ubatch_utils.create_ubatch_slices", return_value=ubatch_slices),
            patch("vllm_ascend.worker.v2.ubatch_utils._slice_ascend_input_batch", side_effect=sliced_batches),
            patch("vllm_ascend.worker.v2.ubatch_utils.build_slot_mappings_by_layer", return_value={}),
            patch(
                "vllm_ascend.worker.v2.ubatch_utils.current_platform.set_additional_forward_context",
                return_value={"num_tokens": 2},
            ),
        ):
            state = runner.prepare(
                input_batch=MagicMock(),
                block_tables=(torch.zeros((2, 4), dtype=torch.int32),),
                slot_mappings=torch.zeros((1, 4), dtype=torch.int64),
                batch_desc=batch_desc,  # type: ignore[arg-type]
            )

        assert len(state.slices) == 2
        assert len(state.forward_contexts) == 2
        assert runner.model_state.prepare_attn.call_count == 2
        assert runner.model_state.prepare_attn.call_args_list[0].kwargs["ubatch_idx"] == 0
        assert runner.model_state.prepare_attn.call_args_list[1].kwargs["ubatch_idx"] == 1
        assert state.forward_contexts[0].additional_kwargs["num_tokens"] == 2
        assert state.forward_contexts[1].additional_kwargs["num_tokens"] == 2

    def test_begin_capturable_run_executes_threads_without_cublas_and_merges(self):
        from vllm.forward_context import create_forward_context
        from vllm.v1.worker.gpu.ubatch_utils import UBatchState

        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        runner = _build_runner(num_ubatches=2, dp_size=2)
        ubatch_slices = [
            UBatchSlice(request_slice=slice(0, 1), token_slice=slice(0, 3)),
            UBatchSlice(request_slice=slice(1, 2), token_slice=slice(3, 6)),
        ]
        fcs = [
            create_forward_context(None, runner.vllm_config, additional_kwargs={"num_tokens": 3, "moe_comm_type": "a"}),
            create_forward_context(None, runner.vllm_config, additional_kwargs={"num_tokens": 3, "moe_comm_type": "b"}),
        ]
        ubatch_state = UBatchState(slices=ubatch_slices, forward_contexts=fcs)
        seen_comm_types: list[str] = []

        def fake_model(input_ids, positions, **kwargs):
            seen_comm_types.append(_EXTRA_CTX.moe_comm_type)
            return input_ids.float().unsqueeze(-1) * 2.0

        model_inputs = {
            "input_ids": torch.arange(6),
            "positions": torch.arange(6),
        }

        original_set_stream = torch.npu.set_stream
        torch.npu.set_stream = lambda _s: None
        try:
            with (
                patch("torch.npu.Event"),
                patch("torch.npu.current_stream", return_value=MagicMock()),
            ):
                finish = runner.begin_capturable_run(fake_model, model_inputs, ubatch_state, for_capture=True)
                merged = finish()
        finally:
            torch.npu.set_stream = original_set_stream

        assert seen_comm_types == ["a", "b"]
        assert torch.equal(merged, torch.arange(6).float().unsqueeze(-1) * 2.0)

    def test_begin_capturable_run_propagates_thread_error(self):
        from vllm.forward_context import create_forward_context
        from vllm.v1.worker.gpu.ubatch_utils import UBatchState

        runner = _build_runner(num_ubatches=2, dp_size=2)
        ubatch_slices = [
            UBatchSlice(request_slice=slice(0, 1), token_slice=slice(0, 2)),
            UBatchSlice(request_slice=slice(1, 2), token_slice=slice(2, 4)),
        ]
        fcs = [
            create_forward_context(None, runner.vllm_config),
            create_forward_context(None, runner.vllm_config),
        ]
        ubatch_state = UBatchState(slices=ubatch_slices, forward_contexts=fcs)

        def failing_model(input_ids, positions, **kwargs):
            if int(input_ids[0].item()) == 0:
                raise ValueError("boom")
            return input_ids.float()

        original_set_stream = torch.npu.set_stream
        torch.npu.set_stream = lambda _s: None
        try:
            with (
                patch("torch.npu.Event"),
                patch("torch.npu.current_stream", return_value=MagicMock()),
            ):
                finish = runner.begin_capturable_run(
                    failing_model,
                    {"input_ids": torch.arange(4), "positions": torch.arange(4)},
                    ubatch_state,
                )
                with pytest.raises(RuntimeError, match="Microbatch 0 of 2 failed"):
                    finish()
        finally:
            torch.npu.set_stream = original_set_stream


# ---------------------------------------------------------------------------
# Integration touchpoints: model_runner wrapper, platform, worker, attn_utils
# ---------------------------------------------------------------------------


class TestV2DBOIntegration(TestBase):
    """Test V2 wiring in model_runner, platform, worker, and attn_utils."""

    def test_ubatch_runner_wrapper_substitutes_and_restores(self):
        import vllm.v1.worker.gpu.ubatch_utils as vllm_ubatch_utils

        from vllm_ascend.worker.v2.model_runner import ubatch_runner_wrapper
        from vllm_ascend.worker.v2.ubatch_utils import NPUUBatchRunner

        original = vllm_ubatch_utils.UBatchRunner
        with ubatch_runner_wrapper():
            assert vllm_ubatch_utils.UBatchRunner is NPUUBatchRunner
        assert vllm_ubatch_utils.UBatchRunner is original

    def test_platform_preserves_enable_dbo(self):
        from vllm_ascend.platform import _fix_incompatible_config

        vllm_config = MagicMock()
        vllm_config.model_config = None
        vllm_config.cache_config = None
        vllm_config.scheduler_config = None
        vllm_config.lora_config = None
        vllm_config.speculative_config = None
        vllm_config.observability_config = None
        vllm_config.compilation_config = None
        vllm_config.parallel_config = SimpleNamespace(
            enable_dbo=True,
            ubatch_size=0,
            numa_bind_nodes=None,
            numa_bind_cpus=None,
            enable_expert_parallel=False,
        )

        _fix_incompatible_config(vllm_config)

        assert vllm_config.parallel_config.enable_dbo is True

    def test_worker_workspace_num_ubatches_respects_enable_dbo(self):
        from vllm.v1.worker.gpu_worker import Worker as GPUWorker

        from vllm_ascend.worker.worker import NPUWorker

        assert NPUWorker._init_workspace_and_model_runner is GPUWorker._init_workspace_and_model_runner
        for parallel_config, expected in [
            (SimpleNamespace(enable_dbo=True, dbo_schedule="dispatch-combine-overlap"), 2),
            (SimpleNamespace(enable_dbo=True, dbo_schedule="all-reduce-overlap"), 1),
            (SimpleNamespace(enable_dbo=False, dbo_schedule="dispatch-combine-overlap"), 1),
        ]:
            worker = NPUWorker.__new__(NPUWorker)
            worker.device = torch.device("cpu")
            worker.rank = 1
            worker.vllm_config = SimpleNamespace(parallel_config=parallel_config, speculative_config=None)
            with (
                patch("vllm.v1.worker.gpu_worker.init_workspace_manager") as mock_init_ws,
                patch.object(worker, "_maybe_get_memory_pool_context", return_value=nullcontext()),
                patch.object(worker, "_make_model_runner", return_value=MagicMock()),
            ):
                worker._init_workspace_and_model_runner()
            assert mock_init_ws.call_count == 1
            assert mock_init_ws.call_args.args[:2] == (worker.device, expected)

    def test_build_attn_metadata_routes_ubatch_idx(self):
        from vllm_ascend.worker.v2.attn_utils import build_attn_metadata

        builder_0 = SimpleNamespace()
        builder_1 = SimpleNamespace()
        attn_group = MagicMock()
        attn_group.layer_names = ["layer.0"]
        attn_group.backend = None
        attn_group.get_metadata_builder.side_effect = lambda idx=0: [builder_0, builder_1][idx]
        attn_group.build_metadata.return_value = "meta_ubatch_1"

        kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=MagicMock())])
        with patch("vllm_ascend.worker.v2.attn_utils.uses_turboquant_groups", return_value=False):
            result = build_attn_metadata(
                attn_groups=[[attn_group]],
                num_reqs=1,
                num_tokens=2,
                query_start_loc_gpu=torch.tensor([0, 2], dtype=torch.int32),
                query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
                max_query_len=2,
                seq_lens=torch.tensor([4], dtype=torch.int32),
                max_seq_len=16,
                block_tables=(torch.zeros((1, 2), dtype=torch.int32),),
                slot_mappings=torch.zeros((1, 2), dtype=torch.int64),
                kv_cache_config=kv_cache_config,  # type: ignore[arg-type]
                seq_lens_np=np.array([4], dtype=np.int32),
                ubatch_idx=1,
            )

        attn_group.get_metadata_builder.assert_called_with(1)
        assert attn_group.build_metadata.call_args.kwargs["ubatch_idx"] == 1
        assert result == {"layer.0": "meta_ubatch_1"}


# ---------------------------------------------------------------------------
# B-class tests: require real NPU device
# ---------------------------------------------------------------------------


class TestNPUUBatchRunnerNPU(unittest.TestCase):
    """B-class tests: NPUUBatchRunner and NPUUBatchContext on real NPU device."""

    @npu_test(num_npus=1)
    def test_runner_creates_real_npu_streams(self):
        from vllm_ascend.worker.v2.ubatch_utils import NPUUBatchRunner

        device = torch.device("npu:0")
        vllm_config = _make_vllm_config(num_ubatches=2, dp_size=1)
        with patch("vllm_ascend.worker.v2.ubatch_utils.create_sm_control_context", return_value=nullcontext()):
            runner = NPUUBatchRunner(
                vllm_config=vllm_config,
                device=device,
                model_state=MagicMock(),
                attn_groups=[],
                kv_cache_config=MagicMock(),
                max_num_reqs=8,
            )

        assert isinstance(runner.comm_stream, torch.npu.Stream)
        assert isinstance(runner.capture_stream, torch.npu.Stream)
        assert runner.device == device

    @npu_test(num_npus=1)
    def test_make_npu_ubatch_contexts_real_npu(self):
        from vllm_ascend.worker.v2.ubatch_utils import _make_npu_ubatch_contexts

        device = torch.device("npu:0")
        compute_stream = torch.npu.current_stream(device)
        comm_stream = torch.npu.Stream(device=device)

        num = 2
        barrier = threading.Barrier(num + 1)
        ctxs = _make_npu_ubatch_contexts(
            num_micro_batches=num,
            compute_stream=compute_stream,
            comm_stream=comm_stream,
            forward_contexts=[MagicMock(), MagicMock()],
            ready_barrier=barrier,
        )

        assert len(ctxs) == num
        for ctx in ctxs:
            assert isinstance(ctx.gpu_comm_done_event, torch.npu.Event)
            assert isinstance(ctx.gpu_compute_done_event, torch.npu.Event)
        assert ctxs[0].cpu_signal_event is ctxs[1].cpu_wait_event
        assert ctxs[1].cpu_signal_event is ctxs[0].cpu_wait_event

    @npu_test(num_npus=1)
    def test_context_update_stream_on_npu(self):
        from vllm_ascend.worker.v2.ubatch_utils import NPUUBatchContext

        device = torch.device("npu:0")
        ctx = NPUUBatchContext.__new__(NPUUBatchContext)
        new_stream = torch.npu.Stream(device=device)
        ctx.update_stream(new_stream)

        assert ctx.current_stream is new_stream
