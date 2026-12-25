# SPDX-License-Identifier: Apache-2.0
"""ModelSlim MXFP4 GQA dispatch, independent of QSA and C8."""

import torch
from vllm.config import get_current_vllm_config

from vllm_ascend.attention.mxfp4_windows import build_hadamard

from .mxfp_c8 import AscendC8MXFPKVCacheAttentionMethod


class AscendC4Method(AscendC8MXFPKVCacheAttentionMethod):
    def __init__(self, description, prefix, mode, static_v):
        super().__init__(description, prefix)
        self.mode = mode
        self.static_v = static_v

    def create_weights(self, layer: torch.nn.Module) -> None:
        from vllm_ascend.attention.attention_c4_mxfp import AscendC4Backend, AscendC4WindowBackend

        if (layer.num_heads, layer.num_kv_heads, layer.head_size, layer.head_size_v) != (16, 2, 256, 256):
            raise ValueError("C4 GQA requires 16 Q heads, 2 KV heads and head dimension 256")
        if self.static_v:
            super().create_weights(layer)
            # Mode 14 consumes the calibrated scale directly, not a replicated page.
            del layer.kv_cache_adapter
            layer.static_kv_cache_components = ()
        layer.kv_cache_torch_dtype = torch.uint8
        layer.attn_backend = AscendC4WindowBackend if self.mode == "hadamard_windows" else AscendC4Backend
        layer.impl.__class__ = layer.attn_backend.get_impl_cls()
        layer.impl.windows = layer.attn_backend.windows
        layer.impl.static_v = self.static_v
        layer.impl.hadamard = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.static_v:
            super().process_weights_after_loading(layer)
        if self.mode != "plain":
            device = get_current_vllm_config().device_config.device
            layer.impl.hadamard = build_hadamard(device, torch.bfloat16)
