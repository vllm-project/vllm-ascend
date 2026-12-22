# SPDX-License-Identifier: Apache-2.0
"""CANN DynamicMxQuantV3 for Qwen C4 queries and routed expert activations."""

import torch
import torch_npu

from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

_MX_BLOCK_SIZE = 32
_FP4_VALUES_PER_BYTE = 2
_SCALES_PER_PAIR = 2
# The Qwen C4 recipe clips to 7/8 of the next power of two.
_QWEN_FP4_MAX = 7.0


def quantize_qwen_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack E2M1 values and paired E8M0 scales along the last dimension."""
    if not x.numel():
        # Empty expert batches and empty queries must retain their leading dimensions.
        width = x.shape[-1]
        packed = x.new_empty((*x.shape[:-1], width // _FP4_VALUES_PER_BYTE), dtype=torch.uint8)
        pairs = width // (_MX_BLOCK_SIZE * _SCALES_PER_PAIR)
        scales = x.new_empty((*x.shape[:-1], pairs, _SCALES_PER_PAIR), dtype=torch.uint8)
        return packed, scales
    return torch_npu.npu_dynamic_mx_quant(
        x.contiguous(),
        dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=_MX_BLOCK_SIZE,
        scale_alg=DynamicMXQuantScaleAlg.FP4_CEIL,
        dst_type_max=_QWEN_FP4_MAX,
        round_mode="round",
    )
