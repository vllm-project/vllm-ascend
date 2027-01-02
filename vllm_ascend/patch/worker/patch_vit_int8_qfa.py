#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Worker patch: enable ViT INT8 C8 QFA mode=12 for Qwen3-VL vision encoder.

This patch monkey-patches Qwen2_5_VisionAttention (the ViT attention module
shared by Qwen2.5-VL and Qwen3-VL) to:

1. Replace the default MMEncoderAttention with MMEncoderAttentionInt8QFA,
   which dispatches to quant_flash_attn INT8 mode=12 when enabled.
2. Register fa_v.scale and fa_v.offset as parameters on the attention module
   so vLLM's AutoWeightsLoader picks them up from the C8 checkpoint.
3. After weight loading, call enable_int8_qfa() to arm the QFA path.

The patch is inert unless the VLLM_ASCEND_VIT_INT8_QFA environment variable is set
to "1" (or "true"): __init__ then returns right after the upstream construction, so
the parameter set and the behaviour are exactly upstream's.

Enabling it requires a msmodelslim W8A8C8 checkpoint whose visual encoder carries
fa_v.scale / fa_v.offset (fa3_quant applied to ViT attention). The scales are registered
as parameters, so a checkpoint without them fails the loader's "every parameter was
loaded" check instead of silently falling back to BF16.
"""

import os
from collections.abc import Callable

import torch
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import logger

_VIT_INT8_QFA_ENABLED = (
    os.getenv("VLLM_ASCEND_VIT_INT8_QFA", "0").strip().lower() in ("1", "true")
)

# Set by apply_patch() before _patched_vision_attention_init can run.
_original_vision_attention_init: Callable[..., None] | None = None

# Guard against wrapping the same class twice, which would recurse.
_applied = False


def _fa_v_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor, *args, **kwargs):
    """Weight loader for fa_v.scale / fa_v.offset on ViT attention.

    ViT attention uses num_kv_heads == num_heads (no GQA), so under TP each
    rank owns num_heads // tp_size heads. The checkpoint stores the full
    per-head scale; shard it by TP rank.
    """
    if param.numel() == 1 and loaded_weight.numel() == 1:
        param.data.fill_(loaded_weight.item())
        return

    if loaded_weight.dim() > 1:
        loaded_weight = loaded_weight.squeeze(-1)
    if param.dim() > 1:
        param = param.squeeze(-1)

    # If param already matches the full loaded weight size, copy directly.
    # This happens with --mm-encoder-tp-mode data (ViT data parallel),
    # where each rank holds all heads without TP sharding.
    if param.shape[0] == loaded_weight.shape[0]:
        param.data.copy_(loaded_weight)
        return

    tp_rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()

    if tp_size == 1:
        param.data.copy_(loaded_weight)
        return

    # Per-head sharding: loaded_weight is (num_heads_total, 1)
    shard_size = loaded_weight.shape[0] // tp_size
    loaded_weight = loaded_weight.narrow(0, shard_size * tp_rank, shard_size)

    assert param.shape[0] == shard_size, (
        f"[vllm-ascend/ViT-INT8-QFA] fa_v weight shape mismatch: "
        f"param={param.shape}, loaded={loaded_weight.shape}, "
        f"tp_size={tp_size}, tp_rank={tp_rank}"
    )
    param.data.copy_(loaded_weight)


def _patched_vision_attention_init(self, *args, **kwargs):
    """Patched __init__ for Qwen2_5_VisionAttention.

    When VLLM_ASCEND_VIT_INT8_QFA is set, replaces self.attn with
    MMEncoderAttentionInt8QFA and registers the fa_v submodule that carries
    fa_v.scale / fa_v.offset from the checkpoint. When it is unset the upstream
    instance is left untouched and no parameter is added.
    """
    # Call the original __init__ — this creates self.attn as MMEncoderAttention
    assert _original_vision_attention_init is not None, "apply_patch() has not run"
    _original_vision_attention_init(self, *args, **kwargs)

    # Everything below only exists when the INT8 path is requested. Registering
    # fa_v unconditionally adds two parameters to every BF16 VL model, and
    # DefaultModelLoader's strict tracking rejects never-loaded parameters
    # before process_weights_after_loading can run, so an unquantized model
    # would fail at startup with the feature off.
    if not _VIT_INT8_QFA_ENABLED:
        return

    from vllm_ascend.attention.attention_vit_int8_qfa import (
        MMEncoderAttentionInt8QFA,
    )

    old_attn = self.attn
    new_attn = MMEncoderAttentionInt8QFA(
        num_heads=old_attn.num_heads,
        head_size=old_attn.head_size,
        scale=old_attn.scale,
        num_kv_heads=old_attn.num_kv_heads,
        prefix=old_attn.layer_name,
    )
    new_attn.dtype = old_attn.dtype
    new_attn.attn_backend = old_attn.attn_backend
    new_attn.is_flash_attn_backend = old_attn.is_flash_attn_backend
    new_attn._fa_version = old_attn._fa_version
    self.attn = new_attn
    logger.debug(
        "ViT INT8 QFA: patched Qwen2_5_VisionAttention "
        "(num_heads=%d, head_size=%d, prefix=%s)",
        old_attn.num_heads,
        old_attn.head_size,
        old_attn.layer_name,
    )

    # fa_v.scale / fa_v.offset come from the C8 checkpoint. Initialise with
    # zeros, never `torch.empty`; the `_loaded` record lets the arming gate
    # tell a loaded scale from the placeholder.
    num_kv_heads = self.attn.num_kv_heads
    fa_v = torch.nn.Module()
    fa_v_scale = torch.zeros(num_kv_heads, 1, dtype=torch.float32)
    fa_v_offset = torch.zeros(num_kv_heads, 1, dtype=torch.int8)
    scale_param = torch.nn.Parameter(fa_v_scale, requires_grad=False)
    offset_param = torch.nn.Parameter(fa_v_offset, requires_grad=False)
    loaded = {"scale": False, "offset": False}

    def _make_loader(role: str):
        def _loader(param, loaded_weight, *args, **kwargs):
            _fa_v_weight_loader(param, loaded_weight, *args, **kwargs)
            loaded[role] = True

        return _loader

    scale_param.weight_loader = _make_loader("scale")
    offset_param.weight_loader = _make_loader("offset")
    fa_v.register_parameter("scale", scale_param)
    fa_v.register_parameter("offset", offset_param)
    fa_v._fa_v_loaded = loaded
    self.fa_v = fa_v


def _patched_process_weights_after_loading(self):
    """Patched process_weights_after_loading for Qwen2_5_VisionAttention.

    After all weights are loaded, enable INT8 QFA on the attention module
    using the loaded fa_v.scale.
    """
    if not _VIT_INT8_QFA_ENABLED:
        return

    if not hasattr(self, "fa_v"):
        return

    # A zero-filled scale buffer is indistinguishable from a real one by shape,
    # so gate on the loader having actually run for this module.
    loaded = getattr(self.fa_v, "_fa_v_loaded", None)
    if not loaded or not loaded.get("scale"):
        logger.warning(
            "ViT INT8 QFA: fa_v.scale was not loaded for %s, skipping QFA enable.",
            getattr(self.attn, "layer_name", "unknown"),
        )
        return

    fa_v_scale = self.fa_v.scale

    # Enable QFA mode=12 on the attention module
    self.attn.enable_int8_qfa(fa_v_scale, p_scale=127.0)
    logger.info(
        "ViT INT8 QFA: enabled for %s (v_descale shape=%s)",
        getattr(self.attn, "layer_name", "unknown"),
        tuple(fa_v_scale.shape),
    )


def apply_patch():
    """Apply the ViT INT8 QFA patch to Qwen2_5_VisionAttention."""
    global _applied, _original_vision_attention_init

    from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VisionAttention

    # Re-importing this module must not wrap __init__ twice: the original
    # would then point at the patched function and construction would recurse.
    if _applied:
        return

    if not _VIT_INT8_QFA_ENABLED:
        logger.info(
            "ViT fa_v weight loader registered (QFA disabled, set VLLM_ASCEND_VIT_INT8_QFA=1 to enable)."
        )

    # Save original __init__
    _original_vision_attention_init = Qwen2_5_VisionAttention.__init__

    # Patch __init__
    Qwen2_5_VisionAttention.__init__ = _patched_vision_attention_init

    # Patch process_weights_after_loading
    Qwen2_5_VisionAttention.process_weights_after_loading = (
        _patched_process_weights_after_loading
    )
    _applied = True

    logger.info(
        "ViT INT8 QFA patch applied to Qwen2_5_VisionAttention "
        "(QFA mode=12, INT8 GQA prefill)."
    )


# Apply at import time
apply_patch()
