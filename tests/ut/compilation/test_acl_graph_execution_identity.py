# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
from vllm.compilation.cuda_graph import CUDAGraphOptions
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import BatchDescriptor

from tests.ut.base import TestBase
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper


class TestACLGraphExecutionIdentity(TestBase):
    def setUp(self):
        super().setUp()
        self.get_ascend_config_patcher = patch("vllm_ascend.compilation.acl_graph.get_ascend_config")
        self.mock_get_ascend_config = self.get_ascend_config_patcher.start()
        self.addCleanup(self.get_ascend_config_patcher.stop)
        self.mock_get_ascend_config.return_value.ascend_compilation_config.enable_super_kernel = False

        self.exit_stack = contextlib.ExitStack()
        self.addCleanup(self.exit_stack.close)
        self.mock_updatable_graph = self.exit_stack.enter_context(
            patch("vllm_ascend.compilation.acl_graph.UpdatableGraph")
        )
        self.exit_stack.enter_context(
            patch("vllm_ascend.compilation.acl_graph.is_forward_context_available", return_value=True)
        )

        self.mock_vllm_config = MagicMock(spec=VllmConfig)
        self.mock_vllm_config.compilation_config = MagicMock()
        self.mock_runnable = MagicMock(return_value="test_output")
        self.mock_graph_pool = MagicMock()
        self.mock_cudagraph_options = MagicMock(spec=CUDAGraphOptions)
        self.mock_cudagraph_options.debug_log_enable = False
        self.mock_cudagraph_options.gc_disable = False
        self.mock_cudagraph_options.weak_ref_output = False
        self.batch_descriptor = BatchDescriptor(num_tokens=30, uniform=False)

    def _make_wrapper(self, execution_identity_fn=None):
        with (
            patch("vllm_ascend.compilation.acl_graph.envs") as mock_envs,
            patch("vllm_ascend.compilation.acl_graph.current_platform") as mock_platform,
        ):
            mock_envs.VLLM_LOGGING_LEVEL = "INFO"
            mock_platform.get_global_graph_pool.return_value = self.mock_graph_pool
            return ACLGraphWrapper(
                runnable=self.mock_runnable,
                vllm_config=self.mock_vllm_config,
                runtime_mode=CUDAGraphMode.FULL,
                cudagraph_options=self.mock_cudagraph_options,
                execution_identity_fn=execution_identity_fn,
            )

    def _mock_capture(self, mock_torch, mock_super_kernel_scope, graphs):
        mock_torch.Tensor = torch.Tensor
        mock_torch.npu.current_stream.return_value = MagicMock()
        graph_context = MagicMock()
        graph_context.__enter__ = Mock(return_value=None)
        graph_context.__exit__ = Mock(return_value=None)
        mock_torch.npu.graph.return_value = graph_context
        mock_super_kernel_scope.return_value = contextlib.nullcontext()
        self.mock_updatable_graph.side_effect = graphs

    @patch("vllm_ascend.compilation.acl_graph.torch")
    @patch("vllm_ascend.compilation.acl_graph.weak_ref_tensors", return_value="weak_ref_output")
    @patch("vllm_ascend.compilation.acl_graph.compilation_counter")
    @patch("vllm_ascend.compilation.acl_graph.get_forward_context")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("vllm_ascend.compilation.acl_graph.super_kernel_scope")
    def test_banks_with_same_geometry_capture_separate_graphs(
        self,
        mock_super_kernel_scope,
        mock_ascend_get_forward_context,
        mock_get_forward_context,
        mock_compilation_counter,
        _mock_weak_ref_tensors,
        mock_torch,
    ):
        bank0_graph = MagicMock(tasks=[])
        bank1_graph = MagicMock(tasks=[])
        self._mock_capture(mock_torch, mock_super_kernel_scope, [bank0_graph, bank1_graph])
        mock_compilation_counter.num_cudagraph_captured = 0

        forward_context = SimpleNamespace(
            batch_descriptor=self.batch_descriptor,
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
            additional_kwargs={},
            bank_id=0,
        )
        mock_get_forward_context.return_value = forward_context
        mock_ascend_get_forward_context.return_value = forward_context

        wrapper = self._make_wrapper(execution_identity_fn=lambda ctx: ctx.bank_id)
        tensor = torch.tensor([1, 2, 3])

        wrapper(tensor)
        forward_context.bank_id = 1
        wrapper(tensor)

        # Same token geometry, different bank identity: one graph per bank.
        self.assertEqual(self.mock_updatable_graph.call_count, 2)
        self.assertEqual(
            set(wrapper.concrete_aclgraph_entries),
            {(self.batch_descriptor, 0), (self.batch_descriptor, 1)},
        )

        # Each bank replays its own graph without triggering a new capture.
        self.mock_runnable.reset_mock()
        forward_context.bank_id = 0
        wrapper(tensor)
        bank0_graph.replay.assert_called_once()
        bank1_graph.replay.assert_not_called()

        forward_context.bank_id = 1
        wrapper(tensor)
        bank1_graph.replay.assert_called_once()
        self.mock_runnable.assert_not_called()

    @patch("vllm_ascend.compilation.acl_graph.torch")
    @patch("vllm_ascend.compilation.acl_graph.weak_ref_tensors", return_value="weak_ref_output")
    @patch("vllm_ascend.compilation.acl_graph.compilation_counter")
    @patch("vllm_ascend.compilation.acl_graph.get_forward_context")
    @patch("vllm_ascend.ascend_forward_context.get_forward_context")
    @patch("vllm_ascend.compilation.acl_graph.super_kernel_scope")
    def test_default_key_remains_batch_descriptor(
        self,
        mock_super_kernel_scope,
        mock_ascend_get_forward_context,
        mock_get_forward_context,
        mock_compilation_counter,
        _mock_weak_ref_tensors,
        mock_torch,
    ):
        graph = MagicMock(tasks=[])
        self._mock_capture(mock_torch, mock_super_kernel_scope, [graph])
        mock_compilation_counter.num_cudagraph_captured = 0

        forward_context = SimpleNamespace(
            batch_descriptor=self.batch_descriptor,
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
            additional_kwargs={},
        )
        mock_get_forward_context.return_value = forward_context
        mock_ascend_get_forward_context.return_value = forward_context

        wrapper = self._make_wrapper()
        tensor = torch.tensor([1, 2, 3])

        wrapper(tensor)
        self.assertIn(self.batch_descriptor, wrapper.concrete_aclgraph_entries)
        self.assertEqual(self.mock_updatable_graph.call_count, 1)

        wrapper(tensor)
        graph.replay.assert_called_once()
        self.mock_runnable.assert_called_once()
