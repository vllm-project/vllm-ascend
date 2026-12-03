# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from vllm.model_executor.models.transformers.fusers.rms_norm import TPAwareRMSNorm

from vllm_ascend.ops.layernorm import AscendRMSNorm


class AscendTPAwareRMSNorm(TPAwareRMSNorm, AscendRMSNorm):
    """Keep upstream TP handling around Ascend RMSNorm initialization and dispatch."""

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # The fuser uses hidden_size=0 for weightless norms. Ascend's kernel
        # needs a full-width weight and does not support a variance override.
        if self.weight.numel() == 0 or self.variance_size_override is not None:
            return self.forward_native(x, residual)
        return super().forward_oot(x, residual)
