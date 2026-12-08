"""AscendC Sigmoid for floating NPU tensors with torch fallback."""

import torch

from vllm_ascend.utils import enable_custom_op


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    if (
        x.device.type == "npu"
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.dim() <= 8
        and enable_custom_op()
        and hasattr(torch.ops._C_ascend, "custom_sigmoid")
    ):
        # Qwen attention gates can be strided views of the packed QKV tensor.
        # Materialize logical input order only when required by the ACLNN kernel.
        return torch.ops._C_ascend.custom_sigmoid(x.contiguous())
    return torch.sigmoid(x)
