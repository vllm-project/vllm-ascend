# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM

from vllm_ascend.models.quarot_utils import align_draft_weights
from vllm_ascend.utils import get_rotation_path


def _supports_quarot_fc(fc: torch.nn.Module | None) -> bool:
    """QuaRot rotates the input columns of a dense [output, input] projection."""
    weight = getattr(fc, "weight", None)
    # FP8 is floating point too. MXFP8 can already be transposed or packed
    # at this point, and rotating its values would invalidate the scales.
    if (
        not isinstance(weight, torch.Tensor)
        or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        or weight.layout != torch.strided
        or not weight.is_contiguous()
        or getattr(fc, "weight_scale", None) is not None
    ):
        return False

    method = getattr(fc, "quant_method", None)
    if isinstance(fc, torch.nn.Linear):
        return method is None and weight.shape == (fc.out_features, fc.in_features)
    # A vLLM ReplicatedLinear can be excluded from model-level quantization.
    return isinstance(method, UnquantizedLinearMethod) and weight.shape == (
        getattr(fc, "output_size", None),
        getattr(fc, "input_size", None),
    )


class AscendDFlashQwen3ForCausalLM(DFlashQwen3ForCausalLM):
    def post_process(self, vllm_config: VllmConfig) -> None:
        """Align the auxiliary projection and rebuild any shared vocabulary layers."""
        fc = getattr(self.model, "fc", None)
        if fc is None or not _supports_quarot_fc(fc):
            return
        if getattr(fc, "_quarot_aligned", False) or get_rotation_path(vllm_config) is None:
            return

        align_draft_weights(self, fc, vllm_config)
        fc._quarot_aligned = True
