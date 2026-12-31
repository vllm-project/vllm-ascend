# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from vllm.model_executor.layers.attention.attention import Attention

from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackend
from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
from vllm_ascend.quantization.methods.kv_cache.mxfp_c8 import AscendC8MXFPKVCacheAttentionMethod


def make_mxfp_layer(num_kv_heads: int = 2, v_dim: int = 64) -> torch.nn.Module:
    """Use upstream page binding without initializing the full model."""
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.num_kv_heads = num_kv_heads
    layer.head_size_v = v_dim
    layer.attn_backend = AscendC8MXFPAttentionBackend
    layer.impl = object.__new__(AscendAttentionBackendImpl)
    AscendC8MXFPKVCacheAttentionMethod({}, "attn").create_weights(layer)
    layer.v_cache_scale.copy_(torch.arange(num_kv_heads * v_dim, dtype=torch.int32).remainder(251))
    return layer
