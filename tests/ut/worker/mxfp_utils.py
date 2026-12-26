# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch

from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
from vllm_ascend.quantization.methods.kv_cache.mxfp_c8 import AscendC8MXFPKVCacheAttentionMethod


def make_mxfp_layer(num_kv_heads: int = 2, v_dim: int = 64) -> torch.nn.Module:
    """Install the real dense cache binding on a minimal attention layer."""
    layer = torch.nn.Module()
    layer.num_kv_heads = num_kv_heads
    layer.head_size_v = v_dim
    layer.impl = object.__new__(AscendAttentionBackendImpl)
    AscendC8MXFPKVCacheAttentionMethod({}, "attn").create_weights(layer)
    layer.v_cache_scale.copy_(torch.arange(num_kv_heads * v_dim, dtype=torch.int32).remainder(251))
    return layer
