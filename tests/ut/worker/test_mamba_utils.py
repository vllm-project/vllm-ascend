# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext

from vllm_ascend.worker import mamba_utils
from vllm_ascend.worker.mamba_utils import AscendMambaSpecDecodeGPUContext


def _context(num_states: int = 3, max_num_reqs: int = 4) -> AscendMambaSpecDecodeGPUContext:
    ctx = AscendMambaSpecDecodeGPUContext.__new__(AscendMambaSpecDecodeGPUContext)
    ctx.is_initialized = True
    ctx.num_states = num_states
    ctx.num_accepted_tokens_snapshot = torch.zeros(max_num_reqs, dtype=torch.int32)
    ctx.replayssm = None
    ctx.block_size = 16
    ctx.block_table_ptrs = torch.zeros(1, dtype=torch.int64)
    ctx.block_table_stride_req = 64
    ctx.state_base_addrs = torch.zeros(num_states, dtype=torch.int64)
    ctx.state_block_strides = torch.zeros(num_states, dtype=torch.int64)
    ctx.state_elem_sizes = torch.zeros(num_states, dtype=torch.int32)
    ctx.state_inner_sizes = torch.zeros(num_states, dtype=torch.int64)
    ctx.state_conv_widths = torch.zeros(num_states, dtype=torch.int32)
    ctx.state_group_indices = torch.zeros(num_states, dtype=torch.int32)
    ctx.state_dim_row_count = torch.zeros(num_states, dtype=torch.int32)
    ctx.state_dim_row_stride = torch.zeros(num_states, dtype=torch.int64)
    return ctx


class TestAscendMambaSpecDecodeGPUContext(unittest.TestCase):
    def test_aligned_state_indices_dispatch_by_device(self):
        ctx = _context()
        npu_seq_lens = SimpleNamespace(device=SimpleNamespace(type="npu"))
        sentinel = torch.zeros(1, 2, 3, dtype=torch.int32)
        with patch.object(mamba_utils, "compute_aligned_state_indices", return_value=sentinel) as npu_op:
            self.assertIs(ctx.compute_aligned_state_indices(npu_seq_lens, 2), sentinel)
        npu_op.assert_called_once_with(ctx, npu_seq_lens, 2)

        cpu_seq_lens = torch.zeros(2, dtype=torch.int32)
        called = []

        def fake_super(self, seq_lens, num_reqs):
            called.append((self, seq_lens, num_reqs))
            return sentinel

        with patch.object(MambaSpecDecodeGPUContext, "compute_aligned_state_indices", fake_super):
            self.assertIs(ctx.compute_aligned_state_indices(cpu_seq_lens, 1), sentinel)
        self.assertEqual(called, [(ctx, cpu_seq_lens, 1)])

    def test_run_fused_precopy_launches_untiled_ascend_kernel(self):
        ctx = _context()
        state_idx = torch.zeros(2, dtype=torch.int32)
        src_col = torch.zeros(2, dtype=torch.int32)
        token_bias = torch.ones(2, dtype=torch.int32)
        idx_mapping = torch.arange(2, dtype=torch.int32)
        kernel = MagicMock()
        with patch.object(mamba_utils, "precopy_mamba_align_fused_kernel", kernel):
            ctx.run_fused_precopy(2, state_idx, src_col, token_bias, idx_mapping)

        kernel.__getitem__.assert_called_once_with((2, 3, 1))
        launch = kernel.__getitem__.return_value
        launch.assert_called_once()
        args, kwargs = launch.call_args
        self.assertIs(args[0], state_idx)
        self.assertIs(args[1], src_col)
        self.assertIs(args[2], token_bias)
        self.assertIs(args[13], idx_mapping)
        self.assertEqual(args[14], 2)
        self.assertEqual(kwargs["COPY_BLOCK_SIZE"], 1024)
        self.assertEqual(kwargs["TEMPORAL_TILES"], 1)
        self.assertIs(kwargs["HAS_IDX_MAPPING"], True)
        self.assertIs(kwargs["ZERO_TEMPORAL_TOKEN_BIAS"], False)

    def test_run_fused_precopy_skips_empty_and_uninitialized(self):
        kernel = MagicMock()
        with patch.object(mamba_utils, "precopy_mamba_align_fused_kernel", kernel):
            ctx = _context()
            ctx.run_fused_precopy(0, None, None, None, None)
            kernel.__getitem__.assert_not_called()

            ctx.is_initialized = False
            ctx.run_fused_precopy(1, None, None, None, None)
            kernel.__getitem__.assert_not_called()

    def test_run_fused_postprocess_align_snapshots_and_launches_untiled(self):
        ctx = _context()
        ctx.replayssm = object()
        accepted = torch.tensor([1, 2, 0, 0], dtype=torch.int32)
        state_idx = torch.zeros(2, dtype=torch.int32)
        new_computed = torch.tensor([15, 22], dtype=torch.int32)
        idx_mapping = torch.arange(2, dtype=torch.int32)
        kernel = MagicMock()
        with patch.object(mamba_utils, "postprocess_mamba_fused_kernel", kernel):
            ctx.run_fused_postprocess_align(2, accepted, state_idx, new_computed, idx_mapping)

        self.assertIsNot(ctx.num_accepted_tokens_snapshot, accepted)
        self.assertEqual(ctx.num_accepted_tokens_snapshot[:2].tolist(), [1, 2])
        kernel.__getitem__.assert_called_once_with((2, 3, 1))
        launch = kernel.__getitem__.return_value
        launch.assert_called_once()
        args, kwargs = launch.call_args
        self.assertIs(args[0], ctx.num_accepted_tokens_snapshot)
        self.assertIs(args[1], state_idx)
        self.assertIs(args[3], new_computed)
        self.assertIs(args[15], accepted)
        self.assertIs(args[16], idx_mapping)
        self.assertEqual(args[17], 2)
        self.assertEqual(kwargs["block_size"], 16)
        self.assertEqual(kwargs["COPY_BLOCK_SIZE"], 1024)
        self.assertEqual(kwargs["TEMPORAL_TILES"], 1)
        self.assertIs(kwargs["HAS_IDX_MAPPING"], True)
        self.assertIs(kwargs["PRECOMPUTED_NEW_COMPUTED"], True)
        self.assertIs(kwargs["SKIP_TEMPORAL_STATE_COPY"], True)

        kernel.reset_mock()
        with patch.object(mamba_utils, "postprocess_mamba_fused_kernel", kernel):
            ctx.run_fused_postprocess_align(0, accepted, state_idx, new_computed, idx_mapping)
        kernel.__getitem__.assert_not_called()
