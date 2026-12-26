# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preload the optional FlashInfer MegaGDN decode vendor after device selection."""

import json

_KERNEL_ID = "ascendc/qwen/mega_gdn_decode/catlass/op_package/Ascend910C"
_decode_kernel = None


def _eligible(config) -> bool:
    from vllm_ascend.models.qwen_gdn_recoverssm import _uses_gdn_recoverssm

    if (
        config.lora_config is not None
        or config.parallel_config.tensor_parallel_size != 1
        or config.cache_config.mamba_ssm_cache_dtype != "float32"
        or not _uses_gdn_recoverssm(config)
    ):
        return False

    hf = config.model_config.hf_text_config
    return (
        getattr(hf, "hidden_size", None),
        getattr(hf, "linear_num_key_heads", None),
        getattr(hf, "linear_num_value_heads", None),
        getattr(hf, "linear_key_head_dim", None),
        getattr(hf, "linear_value_head_dim", None),
        getattr(hf, "linear_conv_kernel_dim", None),
    ) == (2048, 16, 32, 128, 128, 4)


def get_mega_gdn_decode(config):
    # Vendor registration is process-wide. Recheck eligibility for each model.
    return _decode_kernel if _decode_kernel is not None and _eligible(config) else None


def preload_mega_gdn_decode_package(config) -> bool:
    global _decode_kernel
    if not _eligible(config):
        return False
    if _decode_kernel is not None:
        return True
    try:
        from flashinfer._resources import data_root
        from flashinfer.jit.op_package import load_op_packages
        from flashinfer.qwen import mega_gdn_decode
    except ImportError:
        return False

    manifests = sorted((data_root() / "op_packages").glob("*/op-package.json"))
    packages = {json.loads(path.read_text())["recipe"]["kernel_id"]: path.parent for path in manifests}
    if _KERNEL_ID not in packages:
        return False

    # CANN resolves all same-SoC vendor packages together.
    load_op_packages([path for key, path in packages.items() if key.endswith("/Ascend910C")], target_soc="Ascend910C")
    _decode_kernel = mega_gdn_decode
    return True
