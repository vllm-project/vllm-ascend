# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi capabilities needed before the attention layers are built."""

from vllm_ascend.model_capabilities import ModelCapabilities


def _get_kv_transfer_kernel_block_size(cache_dtype: str, block_size: int) -> int | None:
    """FP8 SFA transfers use kernel blocks even when KDA needs larger manager blocks."""
    if cache_dtype != "fp8":
        return None

    from vllm.v1.worker.utils import select_common_block_size

    from vllm_ascend.attention.sfa_v1 import AscendSFABackend

    return select_common_block_size(block_size, [AscendSFABackend])


KIMI_K31_CAPABILITIES = ModelCapabilities(
    uses_packed_sfa_pages=True,
    supports_dspark_device_length_flash_attn=True,
    get_kv_transfer_kernel_block_size=_get_kv_transfer_kernel_block_size,
)
