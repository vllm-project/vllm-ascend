# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preload the optional FlashInfer MegaGDN decode vendor after device selection."""

import json

_MEGA_GDN_KERNEL_ID = "ascendc/qwen/mega_gdn_decode/catlass/op_package/Ascend910C"
_mega_gdn_decode = None


def get_mega_gdn_decode(config, *, preload: bool = False):
    """Only the worker may preload vendors. Layers may reuse a compatible kernel."""
    global _mega_gdn_decode
    if not preload and _mega_gdn_decode is None:
        return None

    from vllm_ascend.models.qwen_gdn_recoverssm import _uses_gdn_recoverssm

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
    if _mega_gdn_decode is not None:
        return _mega_gdn_decode

    try:
        from flashinfer._resources import data_root
        from flashinfer.jit.op_package import load_op_packages
        from flashinfer.qwen import mega_gdn_decode
    except ImportError:
        return None

    manifests = sorted((data_root() / "op_packages").glob("*/op-package.json"))
    packages = {json.loads(path.read_text())["recipe"]["kernel_id"]: path.parent for path in manifests}
    if _MEGA_GDN_KERNEL_ID not in packages:
        return None

    # CANN resolves all same-SoC vendor packages together.
    load_op_packages([path for key, path in packages.items() if key.endswith("/Ascend910C")], target_soc="Ascend910C")
    _mega_gdn_decode = mega_gdn_decode
    return mega_gdn_decode
