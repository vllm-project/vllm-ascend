# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load the FlashInfer Mega GDN prefill package before the first custom call."""

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_PREFILL_KERNEL_ID = "ascendc/qwen/mega_gdn_prefill/catlass/Ascend910C"


def preload_mega_gdn_prefill_package(config: "VllmConfig") -> bool:
    from vllm_ascend.models.qwen_gdn_recoverssm import _uses_gdn_recoverssm

    if (
        not _uses_gdn_recoverssm(config)
        or config.parallel_config.tensor_parallel_size != 1
        or config.cache_config.mamba_ssm_cache_dtype != "float32"
    ):
        return False
    hf = config.model_config.hf_text_config
    if (
        hf.hidden_size,
        hf.linear_num_key_heads,
        hf.linear_num_value_heads,
        hf.linear_key_head_dim,
        hf.linear_value_head_dim,
        hf.linear_conv_kernel_dim,
    ) != (2048, 16, 32, 128, 128, 4):
        return False

    try:
        from flashinfer import qwen
        from flashinfer._resources import data_root
        from flashinfer.jit.op_package import load_op_packages
    except ImportError:
        return False
    if not hasattr(qwen, "mega_gdn_prefill") or not hasattr(qwen, "validate_mega_gdn_prefill_metadata"):
        return False

    manifests = sorted((data_root() / "op_packages").glob("*/op-package.json"))
    packages = {
        json.loads(manifest.read_text())["recipe"]["kernel_id"]: manifest.parent
        for manifest in manifests
    }
    if _PREFILL_KERNEL_ID not in packages:
        return False

    # FlashInfer resolves same-SOC AOT peers as one process-scoped vendor set.
    load_op_packages(
        [path for kernel_id, path in packages.items() if kernel_id.endswith("/Ascend910C")],
        target_soc="Ascend910C",
    )
    return True
