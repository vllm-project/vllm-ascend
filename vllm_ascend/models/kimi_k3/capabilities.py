# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi capabilities needed before the attention layers are built."""


def _is_kimi_k31(hf_config: object) -> bool:
    # Speculative decoding can override model_type on the instance. Use the
    # registered config class so checkpoint fields cannot enable these paths.
    return getattr(type(hf_config), "model_type", None) == "kimi_k31"


def supports_dspark_device_length_flash_attn(hf_config: object) -> bool:
    return _is_kimi_k31(hf_config)


def get_kv_transfer_kernel_block_size(hf_config: object, cache_dtype: str, block_size: int) -> int | None:
    """FP8 SFA transfers use kernel blocks even when KDA needs larger manager blocks."""
    if cache_dtype != "fp8" or not _is_kimi_k31(hf_config):
        return None

    from vllm.v1.worker.utils import select_common_block_size

    from vllm_ascend.attention.sfa_v1 import AscendSFABackend

    return select_common_block_size(block_size, [AscendSFABackend])
