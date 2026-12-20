# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native HY4 attention adapters over the shared implementation."""

from vllm.model_executor.utils import replace_parameter

from vllm_ascend.models.hy_v4_flash.attention import AscendHYV4FlashAttention as TargetAttention
from vllm_ascend.models.hy_v4_flash.attention_backend import FlashAttentionBackend as FlashAttentionBackend
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockLinearMethod, resolve_block_scales
from vllm_ascend.utils import maybe_trans_nz


class _DenseQueryProjection(AscendFp8BlockLinearMethod):
    def __init__(self, method):
        self.__dict__.update(vars(method))

    def process_weights_after_loading(self, layer):
        # Preserve HY4 layer 1's BF16 query projection without changing the
        # shared block-FP8 backend's MXFP8 conversion policy for other models.
        weight = resolve_block_scales(
            layer.weight.data, layer.weight_scale_inv.data, self.block_n, self.block_k, self.model_dtype
        )
        del layer.weight_scale_inv
        self.use_mxfp8 = False
        replace_parameter(layer, "weight", weight)
        layer.weight.data = maybe_trans_nz(layer.weight.data)


class AscendHYV4FlashAttention(TargetAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        method = self.q_b_proj.quant_method
        if getattr(self.q_b_proj, "keep_block_fp8_weight_dense", False) and isinstance(method, AscendLinearMethod):
            scheme = method.quant_method
            if isinstance(scheme, AscendFp8BlockLinearMethod):
                method.quant_method = _DenseQueryProjection(scheme)
