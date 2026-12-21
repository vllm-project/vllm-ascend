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

from vllm.config.attention import AttentionConfig
from vllm.utils.mem_constants import GiB_bytes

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
        profile_result.torch_peak_increase = 0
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
    def test_positive_kv_cache_scenarios(self, mock_logger, mock_get_ascend_config):
        """Baseline and multi-instance scenarios all yield positive KV cache.

        The second-instance cases are the regression tests for PR #7427: the
        profiled non_kv_cache_memory must cover only this instance's own
        weights, not memory already held by the first instance.
        """
        cases = (
            # (name, total_gib, gpu_util, init_free_gib, non_kv_gib)
            ("single_instance", 64, 0.9, 62, 0.5),
            ("second_instance_same_card", 64, 0.4, 38.4, 0.5),
            ("second_instance_tight_card", 32, 0.3, 22.4, 0.5),
        )
        for name, total_gib, gpu_util, init_free_gib, non_kv_gib in cases:
            with self.subTest(case=name):
                mock_get_ascend_config.return_value.sparse_kv_offload_config.enabled = False
                total = int(total_gib * GiB_bytes)
                requested_memory = int(total * gpu_util)
                init_free = int(init_free_gib * GiB_bytes)
                non_kv_cache = int(non_kv_gib * GiB_bytes)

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
                worker.model_runner.profile_run.assert_called_once()

    @patch("vllm_ascend.worker.worker.logger")
    def test_assert_raises_when_free_memory_increases_after_profile(self, mock_logger):
        """
        determine_available_memory() must raise AssertionError when free memory
        after profiling is greater than before (external process released memory
        during profiling, invalidating the measurement).
        """
        total = int(64 * GiB_bytes)
        requested_memory = int(total * 0.9)
        init_free = int(60 * GiB_bytes)

        worker = self._make_worker(requested_memory, init_free, total)
        # Abnormal: free memory increased after profiling
        profile_result = self._make_profile_result(
            free_memory_after=init_free + int(1 * GiB_bytes),  # went UP
            non_kv_cache_memory=int(0.5 * GiB_bytes),
        )

        with self._patch_memory_profiling(profile_result), self.assertRaises(AssertionError) as ctx:
            worker.determine_available_memory()

        self.assertIn("Error in memory profiling", str(ctx.exception))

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
