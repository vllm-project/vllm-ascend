# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch

from vllm_ascend._310p.ops.layernorm import AscendRMSNorm310
from vllm_ascend.ops.transformers_rms_norm import AscendTPAwareRMSNorm


class AscendTPAwareRMSNorm310(AscendTPAwareRMSNorm, AscendRMSNorm310):
    """Keep upstream TP handling around the 310P RMSNorm implementation."""

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if (
            x.dtype not in (torch.float16, torch.float32)
            or x.dtype != self.weight.dtype
            or x.shape[-1] != self.weight.numel()
            or (residual is not None and residual.dtype != x.dtype)
        ):
            return self.forward_native(x, residual)

        # Without a residual, npu_rms_norm also requires 32 bytes on the last axis.
        if residual is None and x.shape[-1] * x.element_size() < 32:
            return self.forward_native(x)
        return super().forward_oot(x, residual)
