# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    triton_scalar_specialization_rep,
)
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)

_DEFAULT_GRAMMAR_BITMASK_BLOCK_SIZE = 8192


@triton.jit(do_not_specialize=["total_tasks"])
def _apply_grammar_bitmask_kernel_impl(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    total_tasks,
    NUM_VOCAB_BLOCKS: tl.constexpr,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    tasks_per_program = total_tasks // num_programs
    remainder = total_tasks % num_programs
    task_start = pid * tasks_per_program + tl.minimum(pid, remainder)
    task_end = task_start + tasks_per_program + tl.where(pid < remainder, 1, 0)

    bit_mask = tl.full((32,), 1, tl.int32) << tl.arange(0, 32)

    for task_id in tl.range(task_start, task_end):
        bitmask_idx = task_id // NUM_VOCAB_BLOCKS
        block_id = task_id - bitmask_idx * NUM_VOCAB_BLOCKS

        # Each mapping entry packs (req_idx, position) as
        # req_idx * MASK_STRIDE + position; the absolute logit row is
        # resolved on device from cu_num_logits (adaptive verification
        # finalizes per-request logit offsets there).
        mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
        req_idx = mapping_idx // MASK_STRIDE
        position_idx = mapping_idx % MASK_STRIDE
        logits_idx = tl.load(cu_num_logits_ptr + req_idx)
        num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
        logits_idx += position_idx
        position_is_active = position_idx < num_req_logits

        bitmask_offset = block_id * (BLOCK_SIZE // 32) + tl.arange(0, BLOCK_SIZE // 32)
        packed_bitmask = tl.load(
            bitmask_ptr + bitmask_idx * bitmask_stride + bitmask_offset,
            mask=bitmask_offset < bitmask_stride,
            other=0,
        )
        blocked = (packed_bitmask[:, None] & bit_mask[None, :]) == 0
        blocked = blocked.reshape(BLOCK_SIZE)

        block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        ptrs = logits_ptr + logits_idx * logits_stride + block_offset
        valid = position_is_active & (block_offset < vocab_size)
        values = tl.load(ptrs, mask=valid, other=0)
        negative_inf = tl.full((BLOCK_SIZE,), -float("inf"), values.dtype)
        tl.store(ptrs, tl.where(blocked, negative_inf, values), mask=valid)


class ApplyGrammarBitmaskKernel(AscendTritonJitKernel["ApplyGrammarBitmaskKernel.CompileKey"]):
    kernel = _apply_grammar_bitmask_kernel_impl
    # Bind explicitly to avoid signature inspection on the eager hot path.
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        logits_dtype: torch.dtype
        logits_stride_rep: int
        bitmask_stride_rep: int
        vocab_size_rep: int
        num_vocab_blocks: int
        mask_stride: int
        block_size: int

    def dispatch(
        self,
        *,
        logits_dtype: torch.dtype,
        logits_stride: int,
        bitmask_stride: int,
        vocab_size: int,
        mask_stride: int,
        block_size: int,
    ) -> CompileKey:
        return self.CompileKey(
            logits_dtype=logits_dtype,
            logits_stride_rep=triton_scalar_specialization_rep(logits_stride),
            bitmask_stride_rep=triton_scalar_specialization_rep(bitmask_stride),
            vocab_size_rep=triton_scalar_specialization_rep(vocab_size),
            num_vocab_blocks=triton.cdiv(vocab_size, block_size),
            mask_stride=mask_stride,
            block_size=block_size,
        )

    def get_warmup_keys(
        self,
        *,
        logits_dtype: torch.dtype,
        logits_stride: int,
        bitmask_stride: int,
        vocab_size: int,
        mask_stride: int,
        block_size: int = _DEFAULT_GRAMMAR_BITMASK_BLOCK_SIZE,
    ) -> list[CompileKey]:
        if vocab_size <= 0 or logits_stride <= 0 or bitmask_stride <= 0 or mask_stride <= 0 or block_size <= 0:
            return []
        return self._trace_dispatch(self.dispatch)(
            logits_dtype=logits_dtype,
            logits_stride=logits_stride,
            bitmask_stride=bitmask_stride,
            vocab_size=vocab_size,
            mask_stride=mask_stride,
            block_size=block_size,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        # Compile-only metadata tensors (passed only to kernel.warmup, never launched).
        # Upstream StructuredOutputsWorker allocates logits_indices, cu_num_logits, and
        # grammar_bitmask as int32 tensors.
        return dict(
            logits_ptr=TritonWarmupTensor(
                compile_key.logits_dtype,
                aligned=True,
                shape=(1, compile_key.vocab_size_rep),
                strides=(compile_key.logits_stride_rep, 1),
            ),
            logits_stride=compile_key.logits_stride_rep,
            logits_indices_ptr=TritonWarmupTensor(torch.int32, aligned=True, shape=(1,)),
            cu_num_logits_ptr=TritonWarmupTensor(torch.int32, aligned=True, shape=(2,)),
            bitmask_ptr=TritonWarmupTensor(
                torch.int32,
                aligned=True,
                shape=(1, compile_key.bitmask_stride_rep),
                strides=(compile_key.bitmask_stride_rep, 1),
            ),
            bitmask_stride=compile_key.bitmask_stride_rep,
            vocab_size=compile_key.vocab_size_rep,
            # Compile-only placeholder values for kernel.warmup() (never launched on
            # NPU): grid is not part of Triton's specialization key and total_tasks is
            # in do_not_specialize, so the compiled binary is reused for all runtime
            # grid sizes and num_programs / tasks_per_program divisions.
            total_tasks=1,
            NUM_VOCAB_BLOCKS=compile_key.num_vocab_blocks,
            MASK_STRIDE=compile_key.mask_stride,
            BLOCK_SIZE=compile_key.block_size,
            grid=(1,),
        )

    @kernel_launcher
    def __call__(
        self,
        logits_ptr: torch.Tensor,
        logits_stride: int,
        logits_indices_ptr: torch.Tensor,
        cu_num_logits_ptr: torch.Tensor,
        bitmask_ptr: torch.Tensor,
        bitmask_stride: int,
        vocab_size: int,
        total_tasks: int,
        NUM_VOCAB_BLOCKS: int,
        MASK_STRIDE: int,
        BLOCK_SIZE: int,
        grid: tuple[int, ...],
    ) -> LaunchSpec:
        # Disable MULTIBUFFER to better utilize the UB buffer, which gives
        # a significant performance improvement on A2/A3. It can be enabled
        # again on A5.
        return grid, dict(
            logits_ptr=logits_ptr,
            logits_stride=logits_stride,
            logits_indices_ptr=logits_indices_ptr,
            cu_num_logits_ptr=cu_num_logits_ptr,
            bitmask_ptr=bitmask_ptr,
            bitmask_stride=bitmask_stride,
            vocab_size=vocab_size,
            total_tasks=total_tasks,
            NUM_VOCAB_BLOCKS=NUM_VOCAB_BLOCKS,
            MASK_STRIDE=MASK_STRIDE,
            BLOCK_SIZE=BLOCK_SIZE,
            multibuffer=False,
        )


_APPLY_GRAMMAR_BITMASK_KERNEL = ApplyGrammarBitmaskKernel()


def register_apply_grammar_bitmask_warmup(
    *,
    logits_dtype: torch.dtype,
    logits_stride: int,
    bitmask_stride: int,
    vocab_size: int,
    mask_stride: int,
    block_size: int = _DEFAULT_GRAMMAR_BITMASK_BLOCK_SIZE,
) -> None:
    """Register the structured-output grammar bitmask kernel for startup JIT warmup.

    No-op outside an active ``JitWarmupRegistry`` window or when any dimension is non-positive.
    """
    _APPLY_GRAMMAR_BITMASK_KERNEL.register_warmup(
        logits_dtype=logits_dtype,
        logits_stride=logits_stride,
        bitmask_stride=bitmask_stride,
        vocab_size=vocab_size,
        mask_stride=mask_stride,
        block_size=block_size,
    )


def apply_grammar_bitmask_npu(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    MASK_STRIDE,
    BLOCK_SIZE=_DEFAULT_GRAMMAR_BITMASK_BLOCK_SIZE,
):
    """Plain-callable launch adapter for the kernel dispatcher.

    The dispatcher's KernelOverride drops the launch grid, so the
    VectorCore grid remap that used to live in the retired launcher's
    __getitem__ is derived here from the launch arguments -- the same
    expressions the upstream caller uses for its logical grid. The default
    matches the upstream Triton heuristic when the caller omits the block size.
    """
    num_masks = bitmask_ptr.shape[0]
    # An empty bitmask would launch a coreDim=0 grid, which NPU rejects.
    # The upstream caller returns before any launch when there are no
    # grammar requests, so this guard is defensive only.
    if num_masks == 0:
        return None

    num_vocab_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)
    total_tasks = num_masks * num_vocab_blocks
    if total_tasks == 0:
        return None

    init_device_properties_triton()
    num_programs = min(get_vectorcore_num(), total_tasks)

    return _APPLY_GRAMMAR_BITMASK_KERNEL(
        logits_ptr=logits_ptr,
        logits_stride=logits_stride,
        logits_indices_ptr=logits_indices_ptr,
        cu_num_logits_ptr=cu_num_logits_ptr,
        bitmask_ptr=bitmask_ptr,
        bitmask_stride=bitmask_stride,
        vocab_size=vocab_size,
        total_tasks=total_tasks,
        NUM_VOCAB_BLOCKS=num_vocab_blocks,
        MASK_STRIDE=MASK_STRIDE,
        BLOCK_SIZE=BLOCK_SIZE,
        grid=(num_programs,),
    )
