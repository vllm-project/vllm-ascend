# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Load FLA and register its Ascend subclass only at the point of use.

Import this module after the worker selects its NPU, or when explicitly
requesting the FLA class. Module import locking serializes registration and
the module cache preserves class identity across repeated requests.
"""

# Keep the FLA base class out of layernorm discovery: importing its package
# can initialize an unwanted NPU context through capability queries.
# TODO: Move this class back to layernorm.py and restore eager registration
# once supported vLLM FLA or Triton Ascend versions fix that import side effect.
import torch
from vllm.model_executor.custom_op import CustomOp
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

from vllm_ascend.ops.triton.kda.kda import rms_norm_gated


@CustomOp.register_oot(name="FusedRMSNormGated")
class AscendFusedRMSNormGated(FusedRMSNormGated):
    """Use Ascend's fused kernel at the upstream FLA CustomOp boundary."""

    supports_token_indices: bool = False

    def dispatch_forward(self, compile_native: bool):
        # CustomOp selects its implementation once during initialization. Record
        # the indexed-output contract through that hook, without inspecting its
        # private dispatch storage. Native and other backends cannot select rows.
        forward = super().dispatch_forward(compile_native=compile_native)
        self.supports_token_indices = forward == self.forward_oot
        return forward

    def forward_oot(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
        out: torch.Tensor | None = None,
        *,
        token_indices: torch.Tensor | None = None,
    ):
        """Keep FLA's positional arguments; indexed output is an Ascend extension.

        Callers must check supports_token_indices
        before passing it through CustomOp's backend dispatch.
        """
        return rms_norm_gated(
            x,
            g,
            self.weight,
            self.bias,
            self.activation,
            residual=residual,
            eps=self.eps,
            prenorm=prenorm,
            residual_in_fp32=residual_in_fp32,
            out=out,
            token_indices=token_indices,
        )
