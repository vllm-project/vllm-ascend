# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Ascend Mamba state-copy context for Model Runner V2."""

from __future__ import annotations

import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext

from vllm_ascend.ops.triton.mamba.aligned_indices import compute_aligned_state_indices
from vllm_ascend.ops.triton.mamba.postprocess import postprocess_mamba_fused_kernel
from vllm_ascend.ops.triton.mamba.precopy import precopy_mamba_align_fused_kernel

# The upstream copy kernels default to 16 temporal tiles to saturate H100/GB200.
# Triton-Ascend flattens grid dimensions into one coreDim that cannot exceed
# 65535, so keep the untiled launch shape used on Ascend.
_COPY_BLOCK_SIZE = 1024
_TEMPORAL_TILES = 1


class AscendMambaSpecDecodeGPUContext(MambaSpecDecodeGPUContext):
    """Mamba state-copy context backed by Ascend kernels."""

    def compute_aligned_state_indices(self, seq_lens: torch.Tensor, num_reqs: int) -> torch.Tensor:
        if seq_lens.device.type != "npu":
            return super().compute_aligned_state_indices(seq_lens, num_reqs)
        return compute_aligned_state_indices(self, seq_lens, num_reqs)

    def run_fused_precopy(
        self,
        num_reqs: int,
        state_idx_gpu: torch.Tensor,
        src_col_gpu: torch.Tensor,
        token_bias_gpu: torch.Tensor,
        idx_mapping: torch.Tensor | None,
    ) -> None:
        if num_reqs == 0 or not self.is_initialized:
            return
        grid = (num_reqs, self.num_states, _TEMPORAL_TILES)
        precopy_mamba_align_fused_kernel[grid](
            state_idx_gpu,
            src_col_gpu,
            token_bias_gpu,
            self.block_table_ptrs,
            self.block_table_stride_req,
            self.state_base_addrs,
            self.state_block_strides,
            self.state_elem_sizes,
            self.state_inner_sizes,
            self.state_conv_widths,
            self.state_group_indices,
            self.state_dim_row_count,
            self.state_dim_row_stride,
            idx_mapping,
            num_reqs,
            COPY_BLOCK_SIZE=_COPY_BLOCK_SIZE,
            CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),
            HAS_IDX_MAPPING=idx_mapping is not None,
            ZERO_TEMPORAL_TOKEN_BIAS=self.replayssm is not None,
            TEMPORAL_TILES=_TEMPORAL_TILES,
        )

    def run_fused_postprocess_align(
        self,
        num_reqs: int,
        num_accepted_tokens_gpu: torch.Tensor,
        state_idx_gpu: torch.Tensor,
        new_num_computed_tokens_gpu: torch.Tensor,
        idx_mapping: torch.Tensor,
    ) -> None:
        if num_reqs == 0 or not self.is_initialized:
            return

        # Snapshot the whole buffer: V2 reads non-contiguous idx_mapping slots.
        accepted_snapshot = self.num_accepted_tokens_snapshot
        accepted_snapshot.copy_(num_accepted_tokens_gpu)
        grid = (num_reqs, self.num_states, _TEMPORAL_TILES)
        postprocess_mamba_fused_kernel[grid](
            accepted_snapshot,
            state_idx_gpu,
            None,
            new_num_computed_tokens_gpu,
            None,
            self.block_table_ptrs,
            self.block_table_stride_req,
            self.state_base_addrs,
            self.state_block_strides,
            self.state_elem_sizes,
            self.state_inner_sizes,
            self.state_conv_widths,
            self.state_group_indices,
            self.state_dim_row_count,
            self.state_dim_row_stride,
            num_accepted_tokens_gpu,
            idx_mapping,
            num_reqs,
            block_size=self.block_size,
            COPY_BLOCK_SIZE=_COPY_BLOCK_SIZE,
            CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),
            HAS_IDX_MAPPING=True,
            PRECOMPUTED_NEW_COMPUTED=True,
            SKIP_TEMPORAL_STATE_COPY=self.replayssm is not None,
            TEMPORAL_TILES=_TEMPORAL_TILES,
        )
