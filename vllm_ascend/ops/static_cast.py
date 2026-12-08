"""Use the installed AscendC Cast variants at explicit model call sites."""

import torch

from vllm_ascend.utils import enable_custom_op


def static_cast(x, dtype):
    if x.dtype == dtype:
        return x
    supported = (
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.float32, torch.float16),
        (torch.bfloat16, torch.float16),
    )
    if (
        x.device.type == "npu"
        and (x.dtype, dtype) in supported
        and x.numel() > 0
        and enable_custom_op()
        and hasattr(torch.ops._C_ascend, "npu_static_cast")
    ):
        return torch.ops._C_ascend.npu_static_cast(
            x.contiguous(), str(x.dtype).split(".")[-1], str(dtype).split(".")[-1]
        )
    return x.to(dtype)
