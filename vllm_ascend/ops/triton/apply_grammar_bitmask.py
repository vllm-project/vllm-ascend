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

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)

_BLOCKS_PER_GROUP = 4


@triton.jit
def _apply_grammar_bitmask_kernel_impl(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    total_tasks,
    NUM_PROGRAMS: tl.constexpr,
    NUM_VOCAB_BLOCKS: tl.constexpr,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    tasks_per_program = total_tasks // NUM_PROGRAMS
    remainder = total_tasks % NUM_PROGRAMS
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


@triton.jit
def _apply_grouped_grammar_bitmask_kernel(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    total_tasks,
    NUM_PROGRAMS: tl.constexpr,
    NUM_VOCAB_BLOCKS: tl.constexpr,
    BLOCKS_PER_SHARD: tl.constexpr,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)

    tasks_per_program = total_tasks // NUM_PROGRAMS
    remainder = total_tasks % NUM_PROGRAMS
    task_start = pid * tasks_per_program + tl.minimum(pid, remainder)
    task_end = task_start + tasks_per_program + tl.where(pid < remainder, 1, 0)

    bit_mask = tl.full((32,), 1, tl.int32) << tl.arange(0, 32)

    shards_per_row = tl.cdiv(NUM_VOCAB_BLOCKS, BLOCKS_PER_SHARD)
    for task_id in tl.range(task_start, task_end):
        bitmask_idx = task_id // shards_per_row
        first_block = (task_id % shards_per_row) * BLOCKS_PER_SHARD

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

        if position_is_active:
            for block_id in tl.range(
                first_block,
                tl.minimum(first_block + BLOCKS_PER_SHARD, NUM_VOCAB_BLOCKS),
            ):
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
                valid = block_offset < vocab_size
                values = tl.load(ptrs, mask=valid, other=0)
                negative_inf = tl.full((BLOCK_SIZE,), -float("inf"), values.dtype)
                tl.store(ptrs, tl.where(blocked, negative_inf, values), mask=valid)


def apply_grammar_bitmask_npu(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    MASK_STRIDE,
    BLOCK_SIZE=8192,
):
    """Plain-callable launch adapter for the kernel dispatcher.

    The dispatcher's KernelOverride drops the launch grid, so the
    VectorCore grid remap that used to live in the retired launcher's
    __getitem__ is derived here from the launch arguments -- the same
    expressions the upstream caller uses for its logical grid. The default
    matches the upstream Triton heuristic when the caller omits the block size.
    """
    num_masks = bitmask_ptr.shape[0]
    num_vocab_blocks = triton.cdiv(vocab_size, BLOCK_SIZE)
    total_tasks = num_masks * num_vocab_blocks

    init_device_properties_triton()
    vector_cores = get_vectorcore_num()
    num_programs = min(vector_cores, total_tasks)

    # An empty bitmask would launch a coreDim=0 grid, which NPU rejects.
    # The upstream caller returns before any launch when there are no
    # grammar requests, so this guard is defensive only.
    if num_masks == 0:
        return None

    # Adaptive verification may reserve more grammar positions than there are
    # logits. The excess gives a lower bound on inactive masks, even when
    # some requests are unconstrained.
    if (
        num_masks >= 512
        and num_vocab_blocks >= _BLOCKS_PER_GROUP
        and num_masks * 3 >= logits_ptr.shape[0] * 4
        and logits_ptr.dtype in (torch.bfloat16, torch.float32)
        and get_ascend_device_type() == AscendDeviceType.A2
    ):
        grouped_tasks = num_masks * triton.cdiv(num_vocab_blocks, _BLOCKS_PER_GROUP)
        grouped_programs = min(vector_cores, grouped_tasks)
        return _apply_grouped_grammar_bitmask_kernel[(grouped_programs,)](
            logits_ptr,
            logits_stride,
            logits_indices_ptr,
            cu_num_logits_ptr,
            bitmask_ptr,
            bitmask_stride,
            vocab_size,
            grouped_tasks,
            NUM_PROGRAMS=grouped_programs,
            NUM_VOCAB_BLOCKS=num_vocab_blocks,
            BLOCKS_PER_SHARD=_BLOCKS_PER_GROUP,
            MASK_STRIDE=MASK_STRIDE,
            BLOCK_SIZE=BLOCK_SIZE,
            multibuffer=False,
        )

    # Disable MULTIBUFFER to better utilize the UB buffer, which gives
    # a significant performance improvement on A2/A3. It can be enabled
    # again on A5.
    return _apply_grammar_bitmask_kernel_impl[(num_programs,)](
        logits_ptr,
        logits_stride,
        logits_indices_ptr,
        cu_num_logits_ptr,
        bitmask_ptr,
        bitmask_stride,
        vocab_size,
        total_tasks,
        NUM_PROGRAMS=num_programs,
        NUM_VOCAB_BLOCKS=num_vocab_blocks,
        MASK_STRIDE=MASK_STRIDE,
        BLOCK_SIZE=BLOCK_SIZE,
        multibuffer=False,
    )
