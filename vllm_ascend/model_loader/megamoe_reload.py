# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-place direct reload for unquantized CANN MegaMoE expert lists."""

import torch
from vllm.config import get_current_vllm_config
from vllm.model_executor.utils import retire_parameter

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import use_cann_megamoe
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


def process_megamoe_weights(layer: torch.nn.Module) -> None:
    """Keep the loader's ND parameters and the kernel's transposed views on the same storage."""
    if (
        not use_cann_megamoe(get_current_vllm_config())
        or get_ascend_config().megamoe_shared_expert_fusion
        or get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE_MXFP)
    ):
        raise ValueError(
            "Direct reload of fused experts requires BF16-capable MegaMoE (enable_fused_mc2=2). "
            "For fused MC2, set VLLM_RELOAD_MODE=layerwise."
        )

    for name in ("w13_weight", "w2_weight"):
        weight = getattr(layer, name).data
        if weight.ndim != 3 or not weight.is_contiguous():
            raise ValueError(f"MegaMoE direct reload requires a contiguous 3D {name}")
        count, rows, cols = weight.shape
        experts = getattr(layer, name + "_list", None)
        if experts is None:
            # Keep the checkpoint shape on the registered parameter so vLLM can load it directly.
            experts = list(weight.view(count, cols, rows).unbind(0))
            setattr(layer, name + "_list", experts)
            retire_parameter(layer, name)
        elif experts and experts[0].data_ptr() != weight.data_ptr():
            raise RuntimeError(f"MegaMoE direct reload lost the captured storage for {name}")

        for target, source in zip(experts, weight.unbind(0), strict=True):
            # Source and target overlap. Even a singleton dimension must get an independent copy.
            target.copy_(source.T.clone(memory_format=torch.contiguous_format))
