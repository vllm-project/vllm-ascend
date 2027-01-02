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

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import (
    get_ub_size_bytes,
    get_vectorcore_num,
    init_device_properties_triton,
)

_DEFAULT_BLOCK_SIZE = 8192
_BLOCKS_PER_GROUP = 4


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

    num_words = (vocab_size + 31) // 32
    bit_mask = tl.full((32,), 1, tl.int32) << tl.arange(0, 32)

    for task_id in tl.range(task_start, task_end):
        bitmask_idx = task_id // NUM_VOCAB_BLOCKS
        block_id = task_id - bitmask_idx * NUM_VOCAB_BLOCKS

        # The mask row is known before resolving the target logits row.
        # Use the logical word count for the tail, as the stride may include padding.
        bitmask_offset = block_id * (BLOCK_SIZE // 32) + tl.arange(0, BLOCK_SIZE // 32)
        packed_bitmask = tl.load(
            bitmask_ptr + bitmask_idx * bitmask_stride + bitmask_offset,
            mask=bitmask_offset < num_words,
            other=0,
        )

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

        block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        ptrs = logits_ptr + logits_idx * logits_stride + block_offset
        valid = position_is_active & (block_offset < vocab_size)
        values = tl.load(ptrs, mask=valid, other=0)

        # Load logits before unpacking so the transfer can overlap with the vector work.
        blocked = ((packed_bitmask[:, None] & bit_mask[None, :]) == 0).reshape(BLOCK_SIZE)
        negative_inf = tl.full((BLOCK_SIZE,), -float("inf"), values.dtype)
        tl.store(ptrs, tl.where(blocked, negative_inf, values), mask=valid)


@triton.jit(do_not_specialize=["total_tasks"])
def _apply_grouped_grammar_bitmask_kernel(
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
    BLOCKS_PER_SHARD: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    shards_per_row = tl.cdiv(NUM_VOCAB_BLOCKS, BLOCKS_PER_SHARD)
    grouped_tasks = (total_tasks // NUM_VOCAB_BLOCKS) * shards_per_row
    tasks_per_program = grouped_tasks // num_programs
    remainder = grouped_tasks % num_programs
    task_start = pid * tasks_per_program + tl.minimum(pid, remainder)
    task_end = task_start + tasks_per_program + tl.where(pid < remainder, 1, 0)
    num_words = (vocab_size + 31) // 32
    bit_mask = tl.full((32,), 1, tl.int32) << tl.arange(0, 32)

    for task_id in tl.range(task_start, task_end):
        bitmask_idx = task_id // shards_per_row
        first_block = (task_id % shards_per_row) * BLOCKS_PER_SHARD
        mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
        req_idx = mapping_idx // MASK_STRIDE
        position_idx = mapping_idx % MASK_STRIDE
        logits_idx = tl.load(cu_num_logits_ptr + req_idx)
        num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
        logits_idx += position_idx

        if position_idx < num_req_logits:
            for i in tl.static_range(BLOCKS_PER_SHARD):
                block_id = first_block + i
                if block_id < NUM_VOCAB_BLOCKS:
                    bitmask_offset = block_id * (BLOCK_SIZE // 32) + tl.arange(0, BLOCK_SIZE // 32)
                    packed_bitmask = tl.load(
                        bitmask_ptr + bitmask_idx * bitmask_stride + bitmask_offset,
                        mask=bitmask_offset < num_words,
                        other=0,
                    )
                    block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                    ptrs = logits_ptr + logits_idx * logits_stride + block_offset
                    valid = block_offset < vocab_size
                    values = tl.load(ptrs, mask=valid, other=0)
                    blocked = ((packed_bitmask[:, None] & bit_mask[None, :]) == 0).reshape(BLOCK_SIZE)
                    negative_inf = tl.full((BLOCK_SIZE,), -float("inf"), values.dtype)
                    tl.store(ptrs, tl.where(blocked, negative_inf, values), mask=valid)


def _select_block_size(num_masks: int, vocab_size: int, dtype: torch.dtype) -> int:
    # Budget input and output logits, plus an int32 slot each for the
    # broadcast bit mask, the AND result and the comparison predicate.
    bytes_per_token = 2 * dtype.itemsize + 3 * torch.int32.itemsize
    # Align full tiles to 32 bytes of packed mask (one bit per token).
    mask_block_tokens = 32 * 8
    capacity = get_ub_size_bytes() // bytes_per_token
    tile = capacity - capacity % mask_block_tokens
    if tile <= _DEFAULT_BLOCK_SIZE:
        return _DEFAULT_BLOCK_SIZE

    cores = get_vectorcore_num()
    tasks = num_masks * cdiv(vocab_size, _DEFAULT_BLOCK_SIZE)
    wide_tasks = num_masks * cdiv(vocab_size, tile)
    # Widen only when the busiest program runs fewer iterations.
    if cdiv(wide_tasks, cores) < cdiv(tasks, cores):
        return tile
    return _DEFAULT_BLOCK_SIZE


class _GrammarBitmaskKernel(AscendTritonJitKernel["_GrammarBitmaskKernel.CompileKey"]):
    kernel = _apply_grammar_bitmask_kernel_impl
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        dtype: torch.dtype
        vocab_size: int
        mask_stride: int
        block_size: int

    def get_warmup_keys(self, vllm_config, mask_stride):
        init_device_properties_triton()
        dtype = vllm_config.model_config.head_dtype
        vocab_size = vllm_config.model_config.get_vocab_size()
        # The selected width can switch back as the batch grows. Check all
        # reachable request counts but compile only once per distinct width.
        widths = {
            _select_block_size(n * mask_stride, vocab_size, dtype)
            for n in range(1, vllm_config.scheduler_config.max_num_seqs + 1)
        }
        return [self.CompileKey(dtype, vocab_size, mask_stride, width) for width in sorted(widths)]

    def warmup_inputs(self, key):
        # One row suffices because the grid and total_tasks are runtime values.
        index = TritonWarmupTensor(torch.int32)
        return dict(
            logits=TritonWarmupTensor(key.dtype),
            logits_stride=key.vocab_size,
            indices=index,
            cu_num_logits=index,
            bitmask=index,
            bitmask_stride=cdiv(key.vocab_size, 32),
            vocab_size=key.vocab_size,
            mask_stride=key.mask_stride,
            block_size=key.block_size,
        )

    @kernel_launcher
    def __call__(
        self,
        logits,
        logits_stride,
        indices,
        cu_num_logits,
        bitmask,
        bitmask_stride,
        vocab_size,
        mask_stride,
        block_size,
    ):
        blocks = cdiv(vocab_size, block_size)
        tasks = bitmask.shape[0] * blocks
        grid = (min(get_vectorcore_num(), tasks),)
        return grid, (
            logits,
            logits_stride,
            indices,
            cu_num_logits,
            bitmask,
            bitmask_stride,
            vocab_size,
            tasks,
            blocks,
            mask_stride,
            block_size,
        )

    def launch(self, launch_spec, inputs):
        # Bind names only during compile-only warmup. Keep the decode path positional.
        grid, args = launch_spec
        if self._warming:
            kwargs = dict(zip(self.kernel.arg_names, args, strict=True), multibuffer=False)
            return super().launch((grid, kwargs), inputs)
        return self.kernel[grid](*args, multibuffer=False)


_GRAMMAR_BITMASK_KERNEL = _GrammarBitmaskKernel()


class _GroupedGrammarBitmaskKernel(_GrammarBitmaskKernel):
    kernel = _apply_grouped_grammar_bitmask_kernel

    def get_warmup_keys(self, vllm_config, mask_stride):
        if vllm_config.scheduler_config.max_num_seqs * mask_stride < 512:
            return []
        return [
            key
            for key in super().get_warmup_keys(vllm_config, mask_stride)
            if key.dtype in (torch.bfloat16, torch.float32)
            and cdiv(key.vocab_size, key.block_size) >= _BLOCKS_PER_GROUP
        ]

    def launch(self, launch_spec, inputs):
        grid, args = launch_spec
        return super().launch((grid, (*args, _BLOCKS_PER_GROUP)), inputs)


_GROUPED_GRAMMAR_BITMASK_KERNEL = _GroupedGrammarBitmaskKernel()


def register_grammar_bitmask_warmup(runner) -> None:
    worker = getattr(runner, "structured_outputs_worker", None)
    if worker is None or get_current_hardware_profile().device_adaptor_family is DeviceAdaptorFamily.COMPATIBILITY:
        return
    _GRAMMAR_BITMASK_KERNEL.register_warmup(runner.vllm_config, worker.mask_stride)
    if get_ascend_device_type() == AscendDeviceType.A2:
        _GROUPED_GRAMMAR_BITMASK_KERNEL.register_warmup(runner.vllm_config, worker.mask_stride)


def apply_grammar_bitmask_npu(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    MASK_STRIDE,
    BLOCK_SIZE=_DEFAULT_BLOCK_SIZE,
):
    """Plain-callable launch adapter for the kernel dispatcher.

    The dispatcher's KernelOverride drops the launch grid, so the
    VectorCore grid remap that used to live in the retired launcher's
    __getitem__ is derived here from the launch arguments -- the same
    expressions the upstream caller uses for its logical grid. The default
    vocabulary tile may be widened to reduce the number of tasks per core.
    """
    num_masks = bitmask_ptr.shape[0]
    # NPU rejects an empty grid.
    if num_masks == 0 or vocab_size == 0:
        return None

    init_device_properties_triton()
    if BLOCK_SIZE == _DEFAULT_BLOCK_SIZE:
        BLOCK_SIZE = _select_block_size(num_masks, vocab_size, logits_ptr.dtype)
    kernel = _GRAMMAR_BITMASK_KERNEL
    # Adaptive verification can reserve more mask positions than there are logits.
    if (
        num_masks >= 512
        and cdiv(vocab_size, BLOCK_SIZE) >= _BLOCKS_PER_GROUP
        and num_masks * 3 >= logits_ptr.shape[0] * 4
        and logits_ptr.dtype in (torch.bfloat16, torch.float32)
        and get_ascend_device_type() == AscendDeviceType.A2
    ):
        kernel = _GROUPED_GRAMMAR_BITMASK_KERNEL
    return kernel(
        logits_ptr,
        logits_stride,
        logits_indices_ptr,
        cu_num_logits_ptr,
        bitmask_ptr,
        bitmask_stride,
        vocab_size,
        MASK_STRIDE,
        BLOCK_SIZE,
    )
