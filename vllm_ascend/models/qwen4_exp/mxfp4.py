# SPDX-License-Identifier: Apache-2.0
"""CANN DynamicMxQuantV3 for Qwen C4 queries and routed expert activations."""

import torch
import torch_npu

from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import MX_GROUP_SIZE, MX_SCALE_PACK_SIZE, MXFP4_VALUES_PER_BYTE
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

# Qwen C4 clips at 7/8 of the next power of two. CANN uses this threshold
# to choose the shared exponent. The largest representable E2M1 value is 6.
_QWEN_MXFP4_SCALE_THRESHOLD = 7.0


def quantize_qwen_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack E2M1 values and paired E8M0 scales along the last dimension."""
    if not x.numel():
        # Empty expert batches and empty queries must retain their leading dimensions.
        width = x.shape[-1]
        packed = x.new_empty((*x.shape[:-1], width // MXFP4_VALUES_PER_BYTE), dtype=torch.uint8)
        pairs = width // (MX_GROUP_SIZE * MX_SCALE_PACK_SIZE)
        scales = x.new_empty((*x.shape[:-1], pairs, MX_SCALE_PACK_SIZE), dtype=torch.uint8)
        return packed, scales
    return torch_npu.npu_dynamic_mx_quant(
        x.contiguous(),
        dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=MX_GROUP_SIZE,
        scale_alg=DynamicMXQuantScaleAlg.FP4_CEIL,
        dst_type_max=_QWEN_MXFP4_SCALE_THRESHOLD,
        round_mode="round",
    )
