# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile-only registration and runtime launch for the two PCP C2 phases."""

from dataclasses import dataclass

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor

from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.compressor.compressor_triton import _pool_kernel

C2_RATIO = 2


class ProjectedC2PoolKernel(AscendTritonJitKernel["ProjectedC2PoolKernel.CompileKey"]):
    kernel = _pool_kernel

    @dataclass(frozen=True)
    class CompileKey:
        width: int
        phase: int

    def dispatch(self, *, HEAD_DIM: int, POOL_PHASE: int) -> "ProjectedC2PoolKernel.CompileKey":
        return self.CompileKey(width=HEAD_DIM, phase=POOL_PHASE)

    def get_warmup_keys(self, width: int) -> list["ProjectedC2PoolKernel.CompileKey"]:
        if width < 1 or width & (width - 1):
            raise ValueError("C2 width must be a positive power of two")
        return [self.CompileKey(width, phase) for phase in (1, 2)]

    def warmup_inputs(self, compile_key: "ProjectedC2PoolKernel.CompileKey") -> dict:
        width = compile_key.width
        out = TritonWarmupTensor(torch.bfloat16, shape=(C2_RATIO, width), strides=(width, 1))
        projections = TritonWarmupTensor(torch.float32, shape=(C2_RATIO, width), strides=(width, 1))
        return dict(
            out_ptr=out,
            kv_ptr=projections,
            score_ptr=projections,
            cache_ptr=TritonWarmupTensor(
                torch.float32,
                shape=(2, STATE_RING_ROWS, C2_RATIO * width),
                strides=(STATE_RING_ROWS * C2_RATIO * width, C2_RATIO * width, 1),
            ),
            prev_rows_ptr=TritonWarmupTensor(torch.float32, shape=(1, C2_RATIO * width), strides=(C2_RATIO * width, 1)),
            prev_row_indices_ptr=TritonWarmupTensor(torch.int64, shape=(1,), strides=(1,)),
            norm_w_ptr=out,
            meta_ptr=TritonWarmupTensor(torch.int32, shape=(5, 1), strides=(1, 1)),
            block_table_ptr=TritonWarmupTensor(torch.int32, shape=(1,), strides=(1,)),
            total_group_slots=1,
            group_slots_per_batch=1,
            num_batch=1,
            num_cache_blocks=2,
            HEAD_DIM=width,
            POOL_PHASE=compile_key.phase,
            num_cores=1,
        )

    @kernel_launcher
    def __call__(
        self,
        out_ptr,
        kv_ptr,
        score_ptr,
        cache_ptr,
        prev_rows_ptr,
        prev_row_indices_ptr,
        norm_w_ptr,
        meta_ptr,
        block_table_ptr,
        total_group_slots,
        group_slots_per_batch,
        num_batch,
        num_cache_blocks,
        HEAD_DIM,
        POOL_PHASE,
        num_cores,
    ) -> LaunchSpec:
        return (min(num_cores, total_group_slots),), dict(
            CACHE_SIZE=STATE_RING_ROWS,
            RATIO=C2_RATIO,
            RATIO_PAD=C2_RATIO,
            CHUNK_ROWS=C2_RATIO,
            EPS=0.0,
            SINGLE_BLOCK=True,
            NO_PAD=True,
            HAS_PREV_ROWS=True,
            TOKEN_ALIGNED=True,
        )


_PROJECTED_C2_POOL_KERNEL = ProjectedC2PoolKernel()


def register_projected_c2_pool_warmup(width: int) -> None:
    """Call during model construction in the runner's active registry window."""
    _PROJECTED_C2_POOL_KERNEL.register_warmup(width)
