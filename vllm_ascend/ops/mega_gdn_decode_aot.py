# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve the optional FlashInfer MegaGDN decode operator for eligible layers."""

import json
from functools import cache

from vllm.logger import logger

_MEGA_GDN_KERNEL_ID = "ascendc/qwen/mega_gdn_decode/catlass/op_package/Ascend910C"


@cache
def _get_decode_op():
    try:
        from flashinfer._resources import data_root
        from flashinfer.qwen import mega_gdn_decode

        packages = data_root() / "op_packages"
    except (ImportError, OSError) as exc:
        logger.warning("FlashInfer MegaGDN decode unavailable (%s). Falling back to native GDN.", exc)
        return None

    # A wheel can expose the Python API without the decode package. Only check
    # availability here. FlashInfer publishes vendors on import and binds on use.
    for path in packages.glob("*/op-package.json"):
        try:
            kernel_id = json.loads(path.read_text(encoding="utf-8"))["recipe"]["kernel_id"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Skipping invalid FlashInfer manifest %s: %s", path, exc)
            continue
        if kernel_id == _MEGA_GDN_KERNEL_ID:
            return mega_gdn_decode
    logger.warning("No compatible FlashInfer MegaGDN decode package found in %s. Falling back to native GDN.", packages)
    return None


def get_mega_gdn_decode(config):
    from vllm_ascend.models.qwen_gdn_recoverssm import _uses_gdn_recoverssm

    # Skip binding on prefill workers so profiling never packs decode weights there.
    transfer = config.kv_transfer_config
    if transfer is not None and transfer.is_kv_producer and not transfer.is_kv_consumer:
        return None

    if (
        config.lora_config is not None
        or config.parallel_config.tensor_parallel_size != 1
        or config.cache_config.mamba_ssm_cache_dtype != "float32"
        or not _uses_gdn_recoverssm(config)
    ):
        return None

    hf = config.model_config.hf_text_config
    fields = (
        "hidden_size",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
    )
    if tuple(getattr(hf, name, None) for name in fields) != (2048, 16, 32, 128, 128, 4):
        return None
    return _get_decode_op()
