# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Output projection for the Qwen3.5 sequence-parallel decoder."""

import os

import torch
from vllm.config import VllmConfig

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.linear_op import KimiOProjMMReduceScatterOp

_MIN_PREFILL_ROWS = 2048


class _StageOutputProjection(KimiOProjMMReduceScatterOp):
    """Use the existing BF16 AI CPU collective, retaining full rows on short steps."""

    supports_pp_sequence_parallel = True

    def apply_impl(self, input_: torch.Tensor) -> tuple[torch.Tensor, None]:
        # The decoder owns the collective when there are fewer rows than ranks.
        if input_.shape[0] < self.world_size:
            assert self.quant_method is not None
            return self.quant_method.apply(self.layer, input_, None), None
        return super().apply_impl(input_)

    def _can_fuse(self, input_parallel: torch.Tensor, weight: torch.Tensor) -> bool:
        # The base fallback still returns an SP shard for small and mixed batches.
        return input_parallel.shape[0] >= _MIN_PREFILL_ROWS and super()._can_fuse(input_parallel, weight)


def install_pp_mmrs(projection, config: VllmConfig) -> bool:
    """Transfer ReduceScatter ownership only for a supported stage-local projection."""
    parallel = config.parallel_config
    if (
        parallel.tensor_parallel_size != 2
        or parallel.pipeline_parallel_size != 4
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or not config.model_config.enforce_eager
        or config.lora_config is not None
        or not is_950()
        or "sole{" in os.getenv("HCCL_ALGO", "")
        or getattr(projection, "pcp_group", None) is not None
        or not hasattr(projection, "custom_op")
        or not projection.input_is_parallel
        or projection.reduce_results
        or projection.disable_tp
        or getattr(projection, "out_dtype", None) is not None
        or getattr(projection, "weight", None) is None
        or projection.weight.shape != (4096, 4096)
        or _StageOutputProjection.unsupported_reason(projection) is not None
    ):
        return False
    projection.custom_op = _StageOutputProjection(projection)
    return True
