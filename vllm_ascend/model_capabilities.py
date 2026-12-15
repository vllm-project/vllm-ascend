# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model capabilities available before attention layers are constructed."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCapabilities:
    uses_packed_sfa_pages: bool = False
    supports_dspark_device_length_flash_attn: bool = False
    get_kv_transfer_kernel_block_size: Callable[[str, int], int | None] | None = None


_DEFAULT_CAPABILITIES = ModelCapabilities()


def capabilities_for_model_type(model_type: str | None) -> ModelCapabilities:
    if model_type == "kimi_k31":
        from vllm_ascend.models.kimi_k3.capabilities import KIMI_K31_CAPABILITIES

        return KIMI_K31_CAPABILITIES
    return _DEFAULT_CAPABILITIES


def get_runtime_capabilities(hf_config: object) -> ModelCapabilities:
    # Speculative decoding can override model_type on the instance. Only the
    # registered config class can opt into backend and transfer fast paths.
    return capabilities_for_model_type(getattr(type(hf_config), "model_type", None))
