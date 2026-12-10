#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config.attention import AttentionConfig
from vllm.utils.mem_constants import GiB_bytes
from vllm.utils.mem_utils import MemorySnapshot

from tests.ut.base import TestBase


class TestDetermineAvailableMemoryMultiInstance(TestBase):
    """Tests for determine_available_memory() focusing on the multi-instance
    OOM regression (PR #7427)."""

    def setUp(self):
        self.ascend_config_patcher = patch("vllm_ascend.worker.worker.get_ascend_config")
        mock_ascend_config = self.ascend_config_patcher.start()
        mock_ascend_config.return_value.sparse_kv_offload_config.enabled = False
        self.addCleanup(self.ascend_config_patcher.stop)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _make_worker(
        self,
        requested_memory: int,
        init_free_memory: int,
        init_total_memory: int,
        model_memory_usage: int | None = None,
    ):
        """Return a minimally-configured NPUWorker mock with memory state set."""
        from vllm_ascend.worker.worker import NPUWorker

        if model_memory_usage is None:
            model_memory_usage = int(0.5 * GiB_bytes)  # Qwen3-0.6B ~0.5 GiB

        with patch.object(NPUWorker, "__init__", lambda x, **kwargs: None):
            worker = NPUWorker()

        worker.vllm_config = SimpleNamespace(
            attention_config=AttentionConfig(), kv_transfer_config=None, additional_config={}
        )
        worker._kvpp_cache_allocation_plan = None
        worker.model_runner = MagicMock()
        worker.model_runner.model_memory_usage = model_memory_usage
        worker.model_runner.get_kv_cache_layer_configs.return_value = {}

        mock_cache_config = MagicMock()
        mock_cache_config.kv_cache_memory_bytes = None
        mock_cache_config.gpu_memory_utilization = requested_memory / init_total_memory
        worker.cache_config = mock_cache_config

        worker.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3"), supports_kv_cache_grouping=False
        )
        worker.vllm_config.model_config = worker.model_config

        mock_snapshot = MagicMock()
        mock_snapshot.free_memory = init_free_memory
        mock_snapshot.total_memory = init_total_memory
        worker.init_snapshot = mock_snapshot

        worker.requested_memory = requested_memory
        worker.device = "npu:0"
        return worker

    @staticmethod
    def _make_profile_result(free_memory_after: int, non_kv_cache_memory: int):
        """Return a mock profile_result compatible with memory_profiling output.

        The worker code recomputes non_kv_cache_memory as:
            non_torch_increase + torch_peak_increase + weights_memory
        We set non_torch_increase=0, before_profile.torch_peak=0 (so
        torch_peak_increase = peak - 0 = 0 since memory_stats is mocked to
        return peak=0), and weights_memory=non_kv_cache_memory, ensuring the
        recomputed value equals the requested non_kv_cache_memory.
        """
        profile_result = MagicMock()
        profile_result.after_profile.free_memory = free_memory_after
        profile_result.non_kv_cache_memory = non_kv_cache_memory
        profile_result.non_torch_increase = 0
        profile_result.before_profile.torch_peak = 0
        profile_result.weights_memory = non_kv_cache_memory
        return profile_result

    @staticmethod
    def _patch_memory_profiling(profile_result):
        """Return a context manager mocking `memory_profiling` and `torch.npu.memory_stats`."""
        from contextlib import contextmanager

        mock_ctx = MagicMock()
        mock_ctx.__enter__ = MagicMock(return_value=profile_result)
        mock_ctx.__exit__ = MagicMock(return_value=False)
        mock_profiling = MagicMock(return_value=mock_ctx)

        @contextmanager
        def combined():
            with (
                patch("vllm_ascend.worker.worker.memory_profiling", mock_profiling),
                patch(
                    "vllm_ascend.worker.worker.torch.npu.memory_stats",
                    return_value={"allocated_bytes.all.peak": 0},
                ),
            ):
                yield

        return combined()

    # ------------------------------------------------------------------ #
    # Tests
    # ------------------------------------------------------------------ #

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.logger")
    def test_single_instance_positive_kv_cache(self, mock_logger, mock_get_ascend_config):
        """Baseline: single instance on an empty card yields positive KV cache."""
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False
        total = int(64 * GiB_bytes)
        gpu_util = 0.9
        requested_memory = int(total * gpu_util)  # 57.6 GiB
        init_free = int(62 * GiB_bytes)  # almost all free
        non_kv_cache = int(0.5 * GiB_bytes)  # Qwen3-0.6B weights

        worker = self._make_worker(requested_memory, init_free, total)
        profile_result = self._make_profile_result(
            free_memory_after=init_free - non_kv_cache,
            non_kv_cache_memory=non_kv_cache,
        )

        with self._patch_memory_profiling(profile_result):
            result = worker.determine_available_memory()

        expected = requested_memory - non_kv_cache
        self.assertEqual(result, expected)
        self.assertGreater(result, 0)

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.logger")
    def test_determine_available_memory_does_not_profile_npugraph_memory(self, mock_logger, mock_get_ascend_config):
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False
        total = int(64 * GiB_bytes)
        requested_memory = int(total * 0.9)
        init_free = int(60 * GiB_bytes)
        non_kv_cache = int(1 * GiB_bytes)

        worker = self._make_worker(requested_memory, init_free, total)
        worker.model_runner.profile_cudagraph_memory = MagicMock()
        profile_result = self._make_profile_result(
            free_memory_after=init_free - non_kv_cache,
            non_kv_cache_memory=non_kv_cache,
        )

        with self._patch_memory_profiling(profile_result):
            result = worker.determine_available_memory()

        worker.model_runner.profile_run.assert_called_once()
        worker.model_runner.profile_cudagraph_memory.assert_not_called()
        self.assertFalse(hasattr(worker, "npugraph_memory_estimate"))
        self.assertEqual(result, requested_memory - non_kv_cache)

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.logger")
    def test_second_instance_on_same_card_positive_kv_cache(self, mock_logger, mock_get_ascend_config):
        """
        Regression test for PR #7427.

        Scenario (64 GiB Ascend 910B card, two Qwen3-0.6B instances,
        gpu_memory_utilization=0.4):

          ┌───────────────────────────────────────────────────────────────┐
          │ Card total:  64 GiB                                           │
          │ Instance 1:  requested_memory = 64 * 0.4 = 25.6 GiB (in use) │
          │ Instance 2 start: init_snapshot.free_memory ≈ 38.4 GiB       │
          │ Instance 2: requested_memory = 25.6 GiB                      │
          │ Profiling (fixed):  non_kv_cache_memory = 0.5 GiB (weights)  │
          │ available = 25.6 - 0.5 = 25.1 GiB  → must be > 0  ✓         │
          └───────────────────────────────────────────────────────────────┘

        Before the fix, non_kv_cache_memory was inflated to include first
        instance memory (~25.6 GiB), yielding available ≈ -1.32 GiB (OOM).
        """
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False
        total = int(64 * GiB_bytes)
        gpu_util = 0.4
        requested_memory = int(total * gpu_util)  # 25.6 GiB

        # First instance already occupies its full requested_memory slice
        first_instance_used = requested_memory  # 25.6 GiB
        init_free = total - first_instance_used  # ~38.4 GiB

        # After the fix: profiling correctly reports only the second
        # instance's own model weights, not the first instance's memory.
        non_kv_cache = int(0.5 * GiB_bytes)  # Qwen3-0.6B weights

        worker = self._make_worker(requested_memory, init_free, total)
        profile_result = self._make_profile_result(
            free_memory_after=init_free - non_kv_cache,
            non_kv_cache_memory=non_kv_cache,
        )

        with self._patch_memory_profiling(profile_result):
            result = worker.determine_available_memory()

        self.assertGreater(
            result,
            0,
            "Second instance must have positive KV cache memory. "
            "A non-positive value means the multi-instance OOM bug "
            "(PR #7427) has regressed.",
        )
        expected = requested_memory - non_kv_cache
        self.assertEqual(result, expected)
        # Verify model_runner.profile_run() was called during profiling
        worker.model_runner.profile_run.assert_called_once()

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.logger")
    def test_second_instance_buggy_non_kv_cache_gives_negative(self, mock_logger, mock_get_ascend_config):
        """
        Documents the *pre-fix* buggy behaviour that PR #7427 addresses.

        When non_kv_cache_memory is erroneously inflated to include memory
        already held by the first instance (~25.6 GiB extra), the formula
            available = requested_memory - non_kv_cache_memory
        yields a negative value, confirming why the fix was necessary.

        This test is intentionally asserting the *negative* outcome to
        document the regressed state; it is NOT testing the fix itself.
        """
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False
        total = int(64 * GiB_bytes)
        gpu_util = 0.4
        requested_memory = int(total * gpu_util)  # 25.6 GiB

        first_instance_used = requested_memory  # 25.6 GiB
        init_free = total - first_instance_used  # ~38.4 GiB

        # Buggy: non_kv_cache_memory = first-instance memory + second-instance weights
        buggy_non_kv_cache = int((25.6 + 0.5) * GiB_bytes)  # ~26.1 GiB

        worker = self._make_worker(requested_memory, init_free, total)
        profile_result = self._make_profile_result(
            # free_memory decreased only by the actual new allocation (weights)
            free_memory_after=init_free - int(0.5 * GiB_bytes),
            non_kv_cache_memory=buggy_non_kv_cache,
        )

        with self._patch_memory_profiling(profile_result):
            result = worker.determine_available_memory()

        # Pre-fix: 25.6 GiB - 26.1 GiB = -0.5 GiB  (negative → OOM)
        self.assertLess(
            result,
            0,
            "With the pre-fix (buggy) non_kv_cache_memory the result must be "
            "negative; this documents the OOM regression that PR #7427 fixed.",
        )

    @patch("vllm_ascend.worker.worker.logger")
    def test_raises_when_free_memory_increases_after_profile(self, mock_logger):
        total = int(64 * GiB_bytes)
        requested_memory = int(total * 0.9)
        init_free = int(60 * GiB_bytes)

        worker = self._make_worker(requested_memory, init_free, total)
        # Abnormal: free memory increased after profiling
        profile_result = self._make_profile_result(
            free_memory_after=init_free + int(1 * GiB_bytes),  # went UP
            non_kv_cache_memory=int(0.5 * GiB_bytes),
        )

        with (
            self._patch_memory_profiling(profile_result),
            self.assertRaisesRegex(ValueError, "Free NPU memory increased"),
        ):
            worker.determine_available_memory()

    def test_equal_free_memory_requires_consistent_allocator_accounting(self):
        total_memory = 32 * GiB_bytes
        requested_memory = 20 * GiB_bytes
        weights_memory = 2 * GiB_bytes
        initial_allocated = 3 * GiB_bytes
        initial_reserved = 6 * GiB_bytes
        # Device free and total, allocator reserved, allocated and peak increase, and expected budget, in GiB.
        scenarios = (
            ("weights fit in existing reserve", 24, 32, 6, 5, 1, 17),
            ("reserved memory grew", 24, 32, 10, 5, 1, None),
            ("weights missing from allocator", 24, 32, 6, 3, 1, None),
            ("total memory changed", 24, 30, 6, 5, 1, None),
            ("device omitted existing reserve", 32, 32, 6, 5, 1, None),
            ("budget omitted live allocations", 24, 32, 6, 6, 0, None),
        )
        for name, free, total, reserved, allocated, activations, expected_budget in scenarios:
            with self.subTest(name=name):
                initial_free_memory = free * GiB_bytes
                worker = self._make_worker(requested_memory, initial_free_memory, total_memory, weights_memory)
                profiled_total = total * GiB_bytes
                profiled_reserved = reserved * GiB_bytes
                profiled_allocated = allocated * GiB_bytes
                profile_peak = (allocated + activations) * GiB_bytes
                allocator_stats = (
                    {"allocated_bytes.all.current": initial_allocated, "allocated_bytes.all.peak": initial_allocated},
                    {"allocated_bytes.all.current": profiled_allocated, "allocated_bytes.all.peak": profiled_allocated},
                    {"allocated_bytes.all.current": profiled_allocated, "allocated_bytes.all.peak": profile_peak},
                )
                with (
                    patch("vllm.utils.mem_utils.current_platform.is_integrated_gpu", return_value=False),
                    patch.object(torch.accelerator, "memory_stats", side_effect=allocator_stats),
                    patch.object(
                        torch.accelerator,
                        "memory_reserved",
                        side_effect=(initial_reserved, profiled_reserved, profiled_reserved),
                    ),
                    patch.object(
                        torch.accelerator,
                        "get_memory_info",
                        side_effect=(
                            (initial_free_memory, total_memory),
                            (initial_free_memory, profiled_total),
                            (initial_free_memory, profiled_total),
                        ),
                    ),
                    patch.object(torch.accelerator, "empty_cache"),
                    patch.object(torch.accelerator, "reset_peak_memory_stats"),
                    patch.object(torch.npu, "memory_stats", return_value={"allocated_bytes.all.peak": profile_peak}),
                ):
                    worker.init_snapshot = MemorySnapshot(device=torch.device("npu:0"))
                    if expected_budget is None:
                        with self.assertRaisesRegex(ValueError, "Free NPU memory stayed.*--kv-cache-memory-bytes"):
                            worker.determine_available_memory()
                    else:
                        self.assertEqual(worker.determine_available_memory(), expected_budget * GiB_bytes)

    def test_hisparse_rejects_flat_free_memory_with_retained_allocations(self):
        initial_free = 24 * GiB_bytes
        total = 32 * GiB_bytes
        retained = 2 * GiB_bytes
        transient = 3 * GiB_bytes
        worker = self._make_worker(20 * GiB_bytes, initial_free, total, retained)
        worker.vllm_config.attention_config = SimpleNamespace(hisparse_config={})
        worker.vllm_config.compilation_config = SimpleNamespace(static_forward_context={})
        worker.init_snapshot.torch_allocated = 3 * GiB_bytes
        worker.init_snapshot.torch_memory = 6 * GiB_bytes

        # Core measures zero device free-memory loss, so its non-KV total contains only the transient peak.
        profile = self._make_profile_result(initial_free, non_kv_cache_memory=transient)
        profile.weights_memory = retained
        profile.after_profile.total_memory = total
        profile.after_profile.torch_allocated = worker.init_snapshot.torch_allocated + retained
        profile.after_profile.torch_memory = worker.init_snapshot.torch_memory
        with (
            patch.dict(
                "sys.modules",
                {"vllm_ascend.hisparse.backend": SimpleNamespace(prepare_hisparse_workspaces=MagicMock())},
            ),
            self._patch_memory_profiling(profile),
            self.assertRaisesRegex(ValueError, "HiSparse.*--kv-cache-memory-bytes"),
        ):
            worker.determine_available_memory()
        self.assertFalse(hasattr(worker, "_hisparse_profiled_non_kv_memory"))

    @patch("vllm_ascend.worker.worker.get_ascend_config")
    @patch("vllm_ascend.worker.worker.logger")
    def test_second_instance_tight_memory_still_positive(self, mock_logger, mock_get_ascend_config):
        """
        Edge case: card is almost full when second instance starts.

        Even with very little free memory left, as long as requested_memory >
        non_kv_cache_memory (i.e. there is room for at least some KV blocks),
        the result must be positive.
        """
        mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False
        total = int(32 * GiB_bytes)  # smaller card (e.g. 910B1)
        gpu_util = 0.3
        requested_memory = int(total * gpu_util)  # 9.6 GiB

        # First instance has consumed most of its requested slice
        first_instance_used = requested_memory  # 9.6 GiB
        init_free = total - first_instance_used  # 22.4 GiB

        non_kv_cache = int(0.5 * GiB_bytes)  # Qwen3-0.6B

        worker = self._make_worker(requested_memory, init_free, total)
        profile_result = self._make_profile_result(
            free_memory_after=init_free - non_kv_cache,
            non_kv_cache_memory=non_kv_cache,
        )

        with self._patch_memory_profiling(profile_result):
            result = worker.determine_available_memory()

        self.assertGreater(result, 0)
        self.assertEqual(result, requested_memory - non_kv_cache)
