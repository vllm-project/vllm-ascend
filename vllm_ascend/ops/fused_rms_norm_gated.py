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
from vllm.model_executor.custom_op import CustomOp
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

from vllm_ascend.ops.triton.kda.kda import rms_norm_gated


@CustomOp.register_oot(name="FusedRMSNormGated")
class AscendFusedRMSNormGated(FusedRMSNormGated):
    """Use Ascend's fused kernel at the upstream FLA CustomOp boundary."""

    supports_token_indices: bool = False
    supports_out: bool = False

    def dispatch_forward(self, compile_native: bool):
        # CustomOp selects its implementation once during initialization. Record
        # the indexed- and direct-output contracts through that hook, without
        # inspecting its private dispatch storage.
        forward = super().dispatch_forward(compile_native=compile_native)
        use_oot = forward == self.forward_oot and type(self).forward is AscendFusedRMSNormGated.forward
        self.supports_token_indices = forward == self.forward_oot
        self.supports_out = use_oot
        return forward

    def forward_oot(self, x, g, residual=None, prenorm=False, residual_in_fp32=False, out=None, *, token_indices=None):
        """Keep FLA's positional arguments and add direct/indexed output.

        Callers must check supports_out or supports_token_indices before passing
        out or token_indices.
        """
        # TODO(https://github.com/vllm-project/vllm/issues/75821): Once the
        # minimum supported vLLM version provides indexed output for both
        # native and OOT dispatch, adopt its API and remove this class's
        # dispatch_forward override and the supports_token_indices check in KDA.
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
