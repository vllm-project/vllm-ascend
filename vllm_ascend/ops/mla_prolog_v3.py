# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional MLA Prolog V3 dispatch for eager prefill."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod

if TYPE_CHECKING:
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadata


@cache
def _load_glm_prefill_prolog() -> Callable | None:
    try:
        from flashinfer.glm import mla_prolog_v3
        from flashinfer.runtime import current_hardware
        from flashinfer.runtime.runner import selected_runner

        kernel_id = f"ascendc/glm/mla_prolog_v3/native/{current_hardware().soc_model}"
        selected_runner(kernel_id, prepare=True)
        return partial(mla_prolog_v3, kernel_id=kernel_id)
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError, KeyError) as exc:
        logger.info_once("FlashInfer GLM MLA Prolog V3 unavailable, using torch_npu: %s", exc)
        return None


@dataclass(frozen=True)
class MlaPrologV3Prefill:
    """Select a kernel before launch. Retrying after a partial KV write is unsafe."""

    native: Callable
    prefill: Callable
    token_threshold: int

    @classmethod
    def for_layer(cls, layer: AscendSFAImpl) -> MlaPrologV3Prefill | None:
        """Check the static W8A8C8 contract before loading FlashInfer in the worker."""
        if (
            layer._quant_type is not AscendW8A8DynamicLinearMethod
            or not layer.enable_sparse_sfa_c8
            or layer.qk_rope_head_dim != 64
            or layer.kv_lora_rank != 512
            or layer.q_lora_rank not in (1536, 2048)
            or layer.c8_cache_dtype != torch.int8
            or get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.STANDARD
        ):
            return None

        # Supported GLM projection shapes and BF16 normalization weights.
        if (
            layer.vllm_config.model_config.hf_text_config.model_type not in ("glm_moe_dsa", "glm5_next_text")
            or layer.qk_nope_head_dim not in (128, 192)
            or not 1 <= layer.local_num_heads <= 128
            or layer.weight_dq.shape[0] not in (1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 8192)
            or layer.q_a_layernorm is None
            or layer.kv_a_layernorm is None
        ):
            return None
        weights = (layer.W_UK_T, layer.q_a_layernorm.weight, layer.kv_a_layernorm.weight)
        if any(w.dtype != torch.bfloat16 for w in weights):
            return None

        prefill = _load_glm_prefill_prolog()
        if prefill is None:
            return None
        # Prefill2D starts above one local token tile.
        return cls(layer._prolog_v3_op, prefill, 64 if layer.qk_nope_head_dim == 192 else 128)

    def select(
        self,
        token_x: torch.Tensor,
        metadata: AscendSFAMetadata | None,
        kv_cache: torch.Tensor,
        cache_index: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> Callable:
        if (
            token_x.shape[0] <= self.token_threshold
            or metadata is None
            or not (metadata.num_prefills > 0 or metadata.pcp_has_global_prefill)
        ):
            return self.native

        # Packed C8 pages may have padding between blocks, but not between tokens.
        if (
            kv_cache.dtype != torch.int8
            or kv_cache.shape[2:] != (1, 656)
            or kv_cache.shape[1] not in range(16, 1025, 16)
            or kv_cache.stride()[1:] != (656, 656, 1)
            or kv_cache.stride(0) < kv_cache.shape[1] * 656
            or not cache_index.is_contiguous()
            or any(t is None or t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (cos, sin))
            or torch_npu.npu.is_current_stream_capturing()
        ):
            return self.native
        return self.prefill
