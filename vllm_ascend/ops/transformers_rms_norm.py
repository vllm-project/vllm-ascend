# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from vllm.model_executor.models.transformers.fusers.rms_norm import TPAwareRMSNorm

from vllm_ascend.ops.layernorm import AscendRMSNorm


class AscendTPAwareRMSNorm(TPAwareRMSNorm, AscendRMSNorm):
    """Keep upstream TP handling around Ascend RMSNorm initialization and dispatch."""

    def forward_native(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        result = super().forward_native(x, residual)
        if self.bias is None or not self.bias_loaded:
            return result
        if isinstance(result, tuple):
            output, updated_residual = result
            return output.add_(self.bias), updated_residual
        return result.add_(self.bias)

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # The Ascend kernel requires a full-width weight and computes the
        # statistic over that width. vLLM's RMSNorm.forward_native handles
        # custom variance widths and the fuser's empty weights (hidden_size=0).
        if self.weight.numel() == 0 or self.variance_size_override is not None:
            return self.forward_native(x, residual)
        # The TP wrapper defines forward(). The next forward_oot() in Python's
        # method resolution order belongs to AscendRMSNorm (AscendRMSNorm310 on 310P).
        return super().forward_oot(x, residual)
